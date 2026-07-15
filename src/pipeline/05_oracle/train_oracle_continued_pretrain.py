#!/usr/bin/env python
"""Continued pretraining of scGPT-human on oral atlas expression."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset

from oracle.features import matrix_path_from_layer
from oracle.filtering import balanced_sample_indices, filter_reference_obs
from oracle.h5ad_io import list_group_keys, read_csr_rows, read_obs_columns, read_var_names
from oracle.schema import get_schema
from oracle.scgpt_backend import SparseCellDataset, load_scgpt_model, map_genes_to_vocab

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Adapt public scGPT-human to oral atlas expression with masked expression "
            "modeling. The output directory is a drop-in scGPT model_dir."
        )
    )
    parser.add_argument("--mode", choices=["healthy", "joint"], default="healthy")
    parser.add_argument("--h5ad")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--model-dir", default="models/scGPT-human")
    parser.add_argument("--matrix-layer", default="counts")
    parser.add_argument("--balance-level", choices=["level1", "level2", "level3", "level4"], default="level4")
    parser.add_argument("--max-cells-per-class", type=int, default=500)
    parser.add_argument("--max-cells", type=int, default=0)
    parser.add_argument("--val-size", type=float, default=0.05)
    parser.add_argument("--random-state", type=int, default=471)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--mvc-weight", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--use-fast-transformer", action="store_true")
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=4)
    parser.add_argument("--unfreeze-all", action="store_true")
    parser.add_argument("--train-gene-encoder", action="store_true")
    parser.add_argument("--train-value-encoder", action="store_true")
    parser.add_argument("--no-train-decoder", action="store_true")
    parser.add_argument("--no-mvc", action="store_true")
    parser.add_argument("--no-eval-before-training", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_indices(n: int, val_size: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    order = np.arange(n, dtype=np.int64)
    rng.shuffle(order)
    if val_size <= 0:
        return order, np.array([], dtype=np.int64)
    n_val = int(round(n * val_size)) if val_size < 1 else int(val_size)
    n_val = max(1, min(n_val, n - 1))
    return order[n_val:], order[:n_val]

def select_rows(args: argparse.Namespace) -> tuple[str, np.ndarray, pd.DataFrame]:
    schema = get_schema(args.mode)
    h5ad = args.h5ad or schema.default_reference
    available_obs = set(list_group_keys(h5ad, "obs"))
    columns = list(schema.label_columns.values())
    if schema.exclude_disease_level5 and "Disease_level5" in available_obs:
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
    if args.max_cells and args.max_cells > 0 and len(rows) > args.max_cells:
        rng = np.random.default_rng(args.random_state)
        rows = rng.choice(rows, size=args.max_cells, replace=False).astype(np.int64)
    return h5ad, rows, filtering_summary

def configure_trainable(model: torch.nn.Module, args: argparse.Namespace) -> int:
    for param in model.parameters():
        param.requires_grad = False

    if args.unfreeze_all:
        for param in model.parameters():
            param.requires_grad = True
    else:
        layers = getattr(model.transformer_encoder, "layers")
        if args.unfreeze_last_n_layers > 0:
            for layer in layers[-args.unfreeze_last_n_layers :]:
                for param in layer.parameters():
                    param.requires_grad = True
        if args.train_gene_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = True
        if args.train_value_encoder:
            for param in model.value_encoder.parameters():
                param.requires_grad = True

    if not args.no_train_decoder:
        for param in model.decoder.parameters():
            param.requires_grad = True
        if hasattr(model, "mvc_decoder"):
            for param in model.mvc_decoder.parameters():
                param.requires_grad = True

    return sum(param.numel() for param in model.parameters() if param.requires_grad)

def masked_mse(input_tensor: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    denom = torch.clamp(mask.sum(), min=1.0)
    return torch.nn.functional.mse_loss(input_tensor * mask, target * mask, reduction="sum") / denom

def masked_relative_error(input_tensor: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return torch.tensor(0.0, device=input_tensor.device)
    return (torch.abs(input_tensor[mask] - target[mask]) / (target[mask] + 1e-6)).mean()

def make_loader(
    dataset: SparseCellDataset,
    indices: np.ndarray,
    *,
    batch_size: int,
    vocab,
    configs: dict[str, Any],
    max_length: int,
    mask_ratio: float,
    sampling: bool,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    from scgpt.data_collator import DataCollator

    subset = Subset(dataset, indices)
    sampler = RandomSampler(subset) if shuffle else SequentialSampler(subset)
    collator = DataCollator(
        do_padding=True,
        pad_token_id=vocab[configs["pad_token"]],
        pad_value=configs["pad_value"],
        do_mlm=True,
        do_binning=True,
        mlm_probability=mask_ratio,
        mask_value=configs["mask_value"],
        max_length=max_length,
        sampling=sampling,
        keep_first_n_tokens=1,
    )
    return DataLoader(
        subset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collator,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

def run_epoch(
    model,
    loader: DataLoader,
    *,
    device: torch.device,
    pad_token_id: int,
    mask_value: float,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    mvc: bool,
    mvc_weight: float,
    grad_clip: float,
    log_every: int,
    epoch: int,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    totals = {
        "loss": 0.0,
        "mlm_loss": 0.0,
        "mvc_loss": 0.0,
        "mlm_mre": 0.0,
        "masked_values": 0.0,
        "cells": 0.0,
    }
    autocast_enabled = device.type == "cuda"
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for step, batch in enumerate(loader, start=1):
            genes = batch["gene"].to(device, non_blocking=True)
            expr = batch["expr"].to(device, non_blocking=True)
            masked_expr = batch["masked_expr"].to(device, non_blocking=True)
            padding_mask = genes.eq(pad_token_id)
            masked_positions = masked_expr.eq(mask_value) & ~padding_mask

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                output = model(
                    genes,
                    masked_expr,
                    src_key_padding_mask=padding_mask,
                    CLS=False,
                    CCE=False,
                    MVC=mvc,
                    ECS=False,
                )
                mlm_loss = masked_mse(output["mlm_output"], expr, masked_positions)
                mvc_loss = (
                    masked_mse(output["mvc_output"], expr, masked_positions)
                    if mvc and "mvc_output" in output
                    else torch.zeros((), device=device)
                )
                loss = mlm_loss + float(mvc_weight) * mvc_loss

            if train:
                assert scaler is not None
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [param for param in model.parameters() if param.requires_grad],
                        grad_clip,
                    )
                scaler.step(optimizer)
                scaler.update()

            n = int(expr.shape[0])
            masked_n = int(masked_positions.sum().detach().cpu())
            totals["loss"] += float(loss.detach().cpu()) * n
            totals["mlm_loss"] += float(mlm_loss.detach().cpu()) * n
            totals["mvc_loss"] += float(mvc_loss.detach().cpu()) * n
            totals["mlm_mre"] += float(
                masked_relative_error(output["mlm_output"], expr, masked_positions).detach().cpu()
            ) * n
            totals["masked_values"] += masked_n
            totals["cells"] += n
            if train and log_every > 0 and step % log_every == 0:
                print(
                    f"epoch={epoch} step={step} loss={totals['loss']/totals['cells']:.4f} "
                    f"mlm={totals['mlm_loss']/totals['cells']:.4f} "
                    f"mvc={totals['mvc_loss']/totals['cells']:.4f} "
                    f"masked/cell={totals['masked_values']/totals['cells']:.1f}",
                    flush=True,
                )

    cells = max(totals["cells"], 1.0)
    return {
        "loss": totals["loss"] / cells,
        "mlm_loss": totals["mlm_loss"] / cells,
        "mvc_loss": totals["mvc_loss"] / cells,
        "mlm_mre": totals["mlm_mre"] / cells,
        "masked_values_per_cell": totals["masked_values"] / cells,
        "cells": totals["cells"],
    }

def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def main() -> None:
    args = parse_args()
    set_seed(args.random_state)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    h5ad, rows, filtering_summary = select_rows(args)
    print(f"Selected {len(rows):,} cells from {h5ad}", flush=True)
    if len(rows) < 2:
        raise ValueError("Need at least two selected cells")

    train_idx, val_idx = split_indices(len(rows), args.val_size, args.random_state)
    x = read_csr_rows(h5ad, matrix_path_from_layer(args.matrix_layer), rows)
    var_names = read_var_names(h5ad)
    model, vocab, configs = load_scgpt_model(
        args.model_dir,
        device=args.device,
        use_fast_transformer=args.use_fast_transformer,
    )
    model.train()
    device = next(model.parameters()).device
    source_to_vocab, matched = map_genes_to_vocab(var_names, vocab)
    dataset = SparseCellDataset(
        x,
        source_to_vocab=source_to_vocab,
        vocab=vocab,
        pad_value=float(configs["pad_value"]),
    )

    trainable = configure_trainable(model, args)
    print(
        f"Device={device}; vocab matched genes={matched:,}/{len(var_names):,}; "
        f"trainable params={trainable:,}",
        flush=True,
    )
    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        dataset,
        train_idx,
        batch_size=args.batch_size,
        vocab=vocab,
        configs=configs,
        max_length=args.max_length,
        mask_ratio=args.mask_ratio,
        sampling=True,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = make_loader(
        dataset,
        val_idx,
        batch_size=args.eval_batch_size,
        vocab=vocab,
        configs=configs,
        max_length=args.max_length,
        mask_ratio=args.mask_ratio,
        sampling=False,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    pad_token_id = vocab[configs["pad_token"]]
    mask_value = float(configs["mask_value"])
    use_mvc = not args.no_mvc

    config_payload = vars(args).copy()
    config_payload.update(
        {
            "source_h5ad": str(h5ad),
            "n_selected_cells": int(len(rows)),
            "n_train_cells": int(len(train_idx)),
            "n_val_cells": int(len(val_idx)),
            "n_input_genes": int(x.shape[1]),
            "n_vocab_matched_genes": int(matched),
            "trainable_parameters": int(trainable),
            "device_resolved": str(device),
        }
    )
    write_json(outdir / "training_config.json", config_payload)
    filtering_summary.to_csv(outdir / "filtering_summary.tsv", sep="\t", index=False)

    history = []
    best_val = float("inf")
    best_state = None
    if not args.no_eval_before_training:
        val_metrics = run_epoch(
            model,
            val_loader,
            device=device,
            pad_token_id=pad_token_id,
            mask_value=mask_value,
            optimizer=None,
            scaler=None,
            mvc=use_mvc,
            mvc_weight=args.mvc_weight,
            grad_clip=args.grad_clip,
            log_every=0,
            epoch=0,
        )
        row = {
            "epoch": 0,
            **{f"train_{key}": np.nan for key in val_metrics},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        best_val = row["val_loss"]
        best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(
            f"epoch=0 baseline val_loss={row['val_loss']:.4f} "
            f"val_mlm={row['val_mlm_loss']:.4f} val_mre={row['val_mlm_mre']:.4f}",
            flush=True,
        )
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            device=device,
            pad_token_id=pad_token_id,
            mask_value=mask_value,
            optimizer=optimizer,
            scaler=scaler,
            mvc=use_mvc,
            mvc_weight=args.mvc_weight,
            grad_clip=args.grad_clip,
            log_every=args.log_every,
            epoch=epoch,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device=device,
            pad_token_id=pad_token_id,
            mask_value=mask_value,
            optimizer=None,
            scaler=None,
            mvc=use_mvc,
            mvc_weight=args.mvc_weight,
            grad_clip=args.grad_clip,
            log_every=0,
            epoch=epoch,
        )
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_mlm={row['val_mlm_loss']:.4f} "
            f"val_mre={row['val_mlm_mre']:.4f}",
            flush=True,
        )
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No best state collected")
    torch.save(best_state, outdir / "best_model.pt")
    for filename in ["args.json", "vocab.json"]:
        shutil.copy2(Path(args.model_dir) / filename, outdir / filename)
    pd.DataFrame(history).to_csv(outdir / "history.tsv", sep="\t", index=False)
    summary = {
        **config_payload,
        "best_val_loss": float(best_val),
        "elapsed_seconds": float(time.time() - started),
        "history": history,
        "output_model_dir": str(outdir.resolve()),
        "base_model_dir": str(Path(args.model_dir).resolve()),
        "usage_note": "This directory is a drop-in scGPT model_dir for embedding scripts.",
    }
    write_json(outdir / "summary.json", summary)
    print(outdir / "summary.json", flush=True)

if __name__ == "__main__":
    main()
