from pathlib import Path
import argparse
import hashlib
import json
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


class HOCAClassifier:
    def __init__(self, bundle, device='cuda'):
        from scgpt.model import TransformerModel
        from scgpt.tokenizer import GeneVocab
        self.bundle = Path(bundle)
        self.device = device
        self.manifest = json.loads((self.bundle / 'MODEL_MANIFEST.json').read_text())
        for name, expected in self.manifest['sha256'].items():
            assert hashlib.sha256((self.bundle / name).read_bytes()).hexdigest() == expected, name
        torch.set_num_threads(4)
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        settings = json.loads((self.bundle / 'scgpt_args.json').read_text())
        self.vocab = GeneVocab.from_file(self.bundle / 'scgpt_vocab.json')
        for token in ['<pad>', '<cls>', '<eoc>']:
            if token not in self.vocab:
                self.vocab.append_token(token)
        self.vocab.set_default_index(self.vocab['<pad>'])
        self.classes = np.asarray(json.loads((self.bundle / 'scgpt_label_map.json').read_text())['classes'])
        self.hierarchy = pd.read_csv(self.bundle / 'current_label_hierarchy.tsv', sep='\t').set_index('celltype_level4')
        self.excluded = pd.read_csv(self.bundle / 'non_tumor_scope.tsv', sep='\t').current_level4.to_numpy()
        self.gene_order = np.load(self.bundle / 'encoder_gene_order.npy', allow_pickle=False)
        self.scgpt = TransformerModel(
            ntoken=len(self.vocab), d_model=settings['embsize'], nhead=settings['nheads'],
            d_hid=settings['d_hid'], nlayers=settings['nlayers'], nlayers_cls=settings['n_layers_cls'],
            n_cls=len(self.classes), vocab=self.vocab, dropout=settings['dropout'],
            pad_token=settings['pad_token'], pad_value=settings['pad_value'],
            do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
            explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
        )
        self.scgpt.load_state_dict(torch.load(self.bundle / 'scgpt_best_model.pt', map_location='cpu', weights_only=False), strict=True)
        self.scgpt.to(device).eval()
        self.calibration = {}
        for mode in ['tumor', 'non_tumor']:
            for level in range(1, 5):
                self.calibration[(mode, level)] = json.loads(
                    (self.bundle / f'calibration/{mode}/level{level}.json').read_text()
                )

    def encode_logits(self, counts, gene_names):
        from scgpt.data_collator import DataCollator
        from scgpt.preprocess import binning
        counts = sp.csr_matrix(counts, dtype=np.float32)
        counts.sum_duplicates()
        counts.sort_indices()
        gene_names = np.asarray(gene_names, dtype=str)
        assert counts.shape[1] == len(gene_names) and pd.Index(gene_names).is_unique
        assert np.isfinite(counts.data).all() and (counts.data >= 0).all()
        assert np.equal(counts.data, np.floor(counts.data)).all(), 'Raw non-negative integer counts are required.'
        assert (np.asarray(counts.sum(axis=1)).ravel() > 0).all()
        positions = pd.Index(gene_names).get_indexer(self.gene_order)
        known = np.asarray([gene in self.vocab for gene in self.gene_order])
        keep = (positions >= 0) & known
        gene_ids = np.asarray([self.vocab[gene] for gene in self.gene_order[keep]], dtype=np.int64)
        pad = self.vocab['<pad>']
        collator = DataCollator(do_padding=True, pad_token_id=pad, pad_value=-2,
                                do_mlm=False, do_binning=True, max_length=1200,
                                sampling=True, keep_first_n_tokens=1)
        embeddings = []
        logits_parts = []
        for offset in range(0, counts.shape[0], 5000):
            random.seed(100)
            np.random.seed(100)
            torch.manual_seed(100)
            block = counts[offset:offset + 5000, positions[keep]].tocsr()
            block.sort_indices()
            genes = []
            values = []
            lengths = []
            for row in range(block.shape[0]):
                low, high = block.indptr[row:row + 2]
                raw = block.data[low:high]
                indices = block.indices[low:high]
                positive = raw > 0
                raw = raw[positive]
                indices = indices[positive]
                binned = binning(raw, n_bins=51) if len(raw) else np.empty(0, dtype=np.float32)
                gene = torch.from_numpy(np.concatenate([[self.vocab['<cls>']], gene_ids[indices]]))
                value = torch.from_numpy(np.concatenate([[-2], binned]).astype(np.float32))
                lengths.append(min(len(gene), 1200))
                gene, value = collator._sample_or_truncate_plus_pad(gene, value, 1200)
                genes.append(gene)
                values.append(value)
            with torch.no_grad():
                for start in range(0, len(genes), 16):
                    maximum = max(lengths[start:start + 16])
                    gene = torch.stack(genes[start:start + 16])[:, :maximum].to(self.device)
                    value = torch.stack(values[start:start + 16])[:, :maximum].to(self.device)
                    with torch.autocast('cuda', dtype=torch.float16, enabled=self.device == 'cuda'):
                        raw_cls = self.scgpt._encode(gene, value, src_key_padding_mask=gene.eq(pad))[:, 0]
                    cls_features = torch.nn.functional.normalize(raw_cls.float(), dim=1)
                    logits = self.scgpt.cls_decoder(cls_features)
                    embeddings.append(cls_features.cpu().numpy())
                    logits_parts.append(logits.float().cpu().numpy())
        return np.concatenate(embeddings), np.concatenate(logits_parts)

    def classify_logits(self, logits, embedding, mode='non_tumor'):
        assert mode in ['tumor', 'non_tumor']
        keep = np.ones(len(self.classes), dtype=bool) if mode == 'tumor' else ~np.isin(self.classes, self.excluded)
        classes = self.classes[keep]
        selected = np.asarray(logits, dtype=np.float32)[:, keep]
        probability = np.exp(selected - selected.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        labels4 = classes[probability.argmax(axis=1)]
        output = {'celltype_level4': labels4}
        probabilities = {'celltype_level4': probability}
        level_classes = {4: classes}
        for level in [1, 2, 3]:
            column = f'celltype_level{level}'
            parents = self.hierarchy.loc[classes, column]
            names = np.asarray(sorted(parents.unique()))
            aggregation = np.column_stack([parents.eq(name).to_numpy(dtype=np.float32) for name in names])
            probabilities[column] = probability @ aggregation
            level_classes[level] = names
            output[column] = self.hierarchy.loc[labels4, column].to_numpy()
        for level in [1, 2, 3, 4]:
            column = f'celltype_level{level}'
            values = probabilities[column]
            assigned = pd.Index(level_classes[level]).get_indexer(output[column])
            confidence = np.clip(values[np.arange(len(values)), assigned], 0.0, 1.0)
            entropy = -(np.clip(values, 1e-12, 1.0) * np.log(np.clip(values, 1e-12, 1.0))).sum(axis=1)
            top = np.sort(values, axis=1)[:, -2:]
            margin = top[:, 1] - top[:, 0]
            calibration = self.calibration[(mode, level)]
            score = 1.0 - confidence
            assert np.isfinite(score).all()
            alternative = values.copy()
            alternative[np.arange(len(values)), assigned] = -1
            output[column + '_assigned_probability'] = confidence
            output[f'oral_scgpt_pred_level{level}'] = output[column]
            output[f'oral_scgpt_confidence_level{level}'] = confidence
            output[f'oral_scgpt_uncertainty_score_level{level}'] = score
            output[f'oral_scgpt_uncertainty_flag_level{level}'] = score >= calibration['unknown_threshold_global']
            output[f'oral_scgpt_top2_level{level}'] = level_classes[level][alternative.argmax(axis=1)]
            output[f'oral_scgpt_margin_level{level}'] = margin
            output[f'oral_scgpt_entropy_level{level}'] = entropy
        result = pd.DataFrame(output)
        result['celltype_level4_with_unknown'] = np.where(result.oral_scgpt_uncertainty_flag_level4, 'Unknown', result.celltype_level4)
        return result, probabilities

    def predict(self, counts, gene_names, mode='non_tumor'):
        embeddings, logits = self.encode_logits(counts, gene_names)
        return self.classify_logits(logits, embeddings, mode=mode)


if __name__ == '__main__':
    import anndata as ad
    parser = argparse.ArgumentParser(description='ORACLE query annotation and uncertainty score')
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--input-h5ad', required=True)
    parser.add_argument('--output-tsv', required=True)
    parser.add_argument('--mode', choices=['tumor', 'non_tumor'], default='non_tumor')
    parser.add_argument('--count-layer', default='counts')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    arguments = parser.parse_args()
    predictor = HOCAClassifier(arguments.bundle, device=arguments.device)
    query = ad.read_h5ad(arguments.input_h5ad, backed='r')
    blocks = []
    for offset in range(0, query.n_obs, 5000):
        subset = query[offset:offset + 5000]
        matrix = subset.X if arguments.count_layer == 'X' else subset.layers[arguments.count_layer]
        prediction, _ = predictor.predict(matrix, query.var_names.to_numpy(), mode=arguments.mode)
        prediction.index = subset.obs_names
        blocks.append(prediction)
    pd.concat(blocks).to_csv(arguments.output_tsv, sep='\t', index_label='cell_id')
    query.file.close()
