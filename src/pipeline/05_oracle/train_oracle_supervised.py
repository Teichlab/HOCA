"""Supervised fine-tuning of scGPT on oral reference labels."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset

from oracle.features import matrix_path_from_layer
from oracle.filtering import balanced_sample_indices, filter_reference_obs
from oracle.h5ad_io import list_group_keys, read_csr_rows, read_obs_columns, read_var_names
from oracle.schema import get_schema
from oracle.scgpt_backend import map_genes_to_vocab
from oracle.train import _classification_metrics, _split_indices

class SparseLabeledCellDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        x: sparse.csr_matrix,
        y: np.ndarray,
        source_to_vocab: np.ndarray,
        vocab,
        pad_value: float,
    ):
        self.x = x.tocsr()
        self.y = np.asarray(y, dtype=np.int64)
        self.source_to_vocab = source_to_vocab
        self.vocab = vocab
        self.pad_value = float(pad_value)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = self.x.indptr[idx]
        end = self.x.indptr[idx + 1]
        source_idx = self.x.indices[start:end]
        values = self.x.data[start:end].astype(np.float32, copy=False)
        genes = self.source_to_vocab[source_idx]
        keep = genes >= 0
        genes = genes[keep]
        values = values[keep]
        genes = np.insert(genes, 0, self.vocab["<cls>"])
        values = np.insert(values, 0, self.pad_value)
        return {
            "id": torch.tensor(idx, dtype=torch.long),
            "genes": torch.from_numpy(genes).long(),
            "expressions": torch.from_numpy(values).float(),
            "label": torch.tensor(self.y[idx], dtype=torch.long),
        }

class LabeledCollator:
    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, examples):
        labels = torch.stack([example["label"] for example in examples])
        data = self.base_collator(examples)
        data["label"] = labels
        return data

def _load_model(model_dir: str | Path, n_cls: int, device: str, use_fast_transformer: bool):
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import GeneVocab
    from scgpt.utils import load_pretrained

    model_path = Path(model_dir)
    with (model_path / "args.json").open() as handle:
        configs = json.load(handle)
    vocab = GeneVocab.from_file(model_path / "vocab.json")
    for token in ["<pad>", "<cls>", "<eoc>"]:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab["<pad>"])

    model = TransformerModel(
        ntoken=len(vocab),
        d_model=configs["embsize"],
        nhead=configs["nheads"],
        d_hid=configs["d_hid"],
        nlayers=configs["nlayers"],
        nlayers_cls=configs["n_layers_cls"],
        n_cls=n_cls,
        vocab=vocab,
        dropout=configs["dropout"],
        pad_token=configs["pad_token"],
        pad_value=configs["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=use_fast_transformer,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    torch_device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(model_path / "best_model.pt", map_location=torch_device)
    load_pretrained(model, state, strict=False, verbose=False)
    model.to(torch_device)
    return model, vocab, configs

def _set_trainable(model, unfreeze_last_n_layers: int, train_embeddings: bool) -> int:
    for param in model.parameters():
        param.requires_grad = False
    for param in model.cls_decoder.parameters():
        param.requires_grad = True
    if unfreeze_last_n_layers > 0:
        layers = model.transformer_encoder.layers
        for layer in layers[-unfreeze_last_n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    if train_embeddings:
        for module in [model.encoder, model.value_encoder]:
            for param in module.parameters():
                param.requires_grad = True
    return sum(param.numel() for param in model.parameters() if param.requires_grad)

def _evaluate(model, loader, pad_token_id: int, device: torch.device):
    model.eval()
    pred_parts = []
    true_parts = []
    total_loss = 0.0
    total_seen = 0
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        for batch in loader:
            genes = batch["gene"].to(device)
            expr = batch["expr"].to(device)
            labels = batch["label"].to(device)
            padding_mask = genes.eq(pad_token_id)
            output = model(
                genes,
                expr,
                src_key_padding_mask=padding_mask,
                CLS=True,
                CCE=False,
                MVC=False,
                ECS=False,
            )
            logits = output["cls_output"]
            loss = loss_fn(logits, labels)
            pred_parts.append(torch.argmax(logits, dim=1).detach().cpu().numpy())
            true_parts.append(labels.detach().cpu().numpy())
            n = int(labels.shape[0])
            total_loss += float(loss.detach().cpu()) * n
            total_seen += n
    return (
        np.concatenate(true_parts),
        np.concatenate(pred_parts),
        total_loss / max(total_seen, 1),
    )

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["joint", "healthy"], required=True)
    parser.add_argument("--h5ad")
    parser.add_argument("--label-level", choices=["level1", "level2", "level3", "level4"], default="level4")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--model-dir", default="models/scGPT-human")
    parser.add_argument("--matrix-layer", default="counts")
    parser.add_argument("--max-cells-per-class", type=int, default=1000)
    parser.add_argument("--balance-level", choices=["level1", "level2", "level3", "level4"], default="level4")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=2)
    parser.add_argument("--train-embeddings", action="store_true")
    parser.add_argument("--use-fast-transformer", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--seed-training-rng",
        action="store_true",
        help=(
            "Also seed Python and PyTorch training RNGs, in addition to "
            "--random-state, which controls sampling and splitting."
        ),
    )
    args = parser.parse_args()

    if args.seed_training_rng:
        random.seed(args.random_state)
        np.random.seed(args.random_state)
        torch.manual_seed(args.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.random_state)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    schema = get_schema(args.mode)
    h5ad = args.h5ad or schema.default_reference
    columns = list(schema.label_columns.values())
    if schema.exclude_disease_level5 and "Disease_level5" in set(list_group_keys(h5ad, "obs")):
        columns.append("Disease_level5")
    obs = read_obs_columns(h5ad, columns)
    keep, filtering_summary = filter_reference_obs(obs, schema)
    rows = balanced_sample_indices(
        obs,
        keep,
        schema.label_columns[args.balance_level],
        max_cells_per_class=args.max_cells_per_class,
        random_state=args.random_state,
    )
    selected_obs = obs.iloc[rows].reset_index(drop=True)
    labels = selected_obs[schema.label_columns[args.label_level]].astype(str).to_numpy()
    classes, y = np.unique(labels, return_inverse=True)
    train_idx, val_idx = _split_indices(labels, args.test_size, args.random_state)
    print(
        f"Selected {len(rows)} cells; train={len(train_idx)}, val={len(val_idx)}, classes={len(classes)}.",
        flush=True,
    )

    x = read_csr_rows(h5ad, matrix_path_from_layer(args.matrix_layer), rows)
    var_names = read_var_names(h5ad)
    model, vocab, configs = _load_model(
        args.model_dir,
        n_cls=len(classes),
        device=args.device,
        use_fast_transformer=args.use_fast_transformer,
    )
    trainable = _set_trainable(model, args.unfreeze_last_n_layers, args.train_embeddings)
    device = next(model.parameters()).device
    print(f"Training on {device}; trainable parameters={trainable:,}.", flush=True)

    source_to_vocab, matched = map_genes_to_vocab(var_names, vocab)
    dataset = SparseLabeledCellDataset(
        x,
        y,
        source_to_vocab=source_to_vocab,
        vocab=vocab,
        pad_value=float(configs["pad_value"]),
    )

    from scgpt.data_collator import DataCollator

    train_collator = LabeledCollator(
        DataCollator(
            do_padding=True,
            pad_token_id=vocab[configs["pad_token"]],
            pad_value=configs["pad_value"],
            do_mlm=False,
            do_binning=True,
            max_length=args.max_length,
            sampling=True,
            keep_first_n_tokens=1,
        )
    )
    eval_collator = LabeledCollator(
        DataCollator(
            do_padding=True,
            pad_token_id=vocab[configs["pad_token"]],
            pad_value=configs["pad_value"],
            do_mlm=False,
            do_binning=True,
            max_length=args.max_length,
            sampling=False,
            keep_first_n_tokens=1,
        )
    )
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=args.batch_size,
        sampler=RandomSampler(Subset(dataset, train_idx)),
        collate_fn=train_collator,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=args.eval_batch_size,
        sampler=SequentialSampler(Subset(dataset, val_idx)),
        collate_fn=eval_collator,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    counts = np.bincount(y[train_idx], minlength=len(classes)).astype(np.float32)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** args.class_weight_power
    weights = weights / weights.mean()
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    pad_token_id = vocab[configs["pad_token"]]

    history = []
    best_macro_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        seen = 0
        step = 0
        for batch in train_loader:
            step += 1
            genes = batch["gene"].to(device)
            expr = batch["expr"].to(device)
            batch_y = batch["label"].to(device)
            padding_mask = genes.eq(pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                output = model(
                    genes,
                    expr,
                    src_key_padding_mask=padding_mask,
                    CLS=True,
                    CCE=False,
                    MVC=False,
                    ECS=False,
                )
                loss = loss_fn(output["cls_output"], batch_y)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad],
                    args.grad_clip,
                )
            scaler.step(optimizer)
            scaler.update()
            n = int(batch_y.shape[0])
            train_loss += float(loss.detach().cpu()) * n
            seen += n
            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"epoch={epoch} step={step} train_loss={train_loss / max(seen, 1):.4f}",
                    flush=True,
                )

        true_idx, pred_idx, val_loss = _evaluate(model, val_loader, pad_token_id, device)
        true_labels = classes[true_idx]
        pred_labels = classes[pred_idx]
        acc, macro_f1, weighted_f1, per_class = _classification_metrics(
            true_labels, pred_labels, classes
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(seen, 1),
            "val_loss": val_loss,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
        history.append(row)
        print(
            "epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            "acc={accuracy:.4f} macro_f1={macro_f1:.4f} weighted_f1={weighted_f1:.4f}".format(
                **row
            ),
            flush=True,
        )
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_state = {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }
            per_class.to_csv(outdir / "best_per_class_metrics.tsv", sep="\t", index=False)

    if best_state is None:
        raise RuntimeError("No model state was collected")
    torch.save(best_state, outdir / "best_model.pt")
    for filename in ["args.json", "vocab.json"]:
        shutil.copy2(Path(args.model_dir) / filename, outdir / filename)
    pd.DataFrame(history).to_csv(outdir / "history.tsv", sep="\t", index=False)
    filtering_summary.to_csv(outdir / "filtering_summary.tsv", sep="\t", index=False)
    (outdir / "label_map.json").write_text(
        json.dumps(
            {
                "label_level": args.label_level,
                "label_column": schema.label_columns[args.label_level],
                "classes": classes.tolist(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "mode": args.mode,
        "source_h5ad": str(h5ad),
        "model_dir": str(args.model_dir),
        "matrix_layer": args.matrix_layer,
        "label_level": args.label_level,
        "label_column": schema.label_columns[args.label_level],
        "n_selected_cells": int(len(rows)),
        "n_train_cells": int(len(train_idx)),
        "n_validation_cells": int(len(val_idx)),
        "n_classes": int(len(classes)),
        "n_vocab_matched_genes": int(matched),
        "max_cells_per_class": int(args.max_cells_per_class),
        "balance_level": args.balance_level,
        "random_state": int(args.random_state),
        "training_rng_seeded": bool(args.seed_training_rng),
        "test_size": float(args.test_size),
        "max_length": int(args.max_length),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "class_weight_power": float(args.class_weight_power),
        "unfreeze_last_n_layers": int(args.unfreeze_last_n_layers),
        "train_embeddings": bool(args.train_embeddings),
        "log_every": int(args.log_every),
        "best_macro_f1": float(best_macro_f1),
        "history": history,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(outdir / "summary.json", flush=True)

if __name__ == "__main__":
    main()
