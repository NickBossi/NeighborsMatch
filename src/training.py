# Model training 

from __future__ import annotations

import random
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import SEED, ExperimentConfig, GNNType, StopCriterion, get_device
from src.datasets.tree_dataset import TreeDataset, _BaseTreeDataset
from src.db import get_connection, insert_metric
from src.models.gnn_model import GNNModel

# Helps with memory and efficiency
def prebatch_to_device(
    data_list: list[Data], batch_size: int, device: torch.device
) -> list[Batch]:

    batches = []
    for i in range(0, len(data_list), batch_size):
        chunk = data_list[i : i + batch_size]
        batches.append(Batch.from_data_list(chunk).to(device))
    return batches


def save_checkpoint(
    model: GNNModel,
    config: ExperimentConfig,
    epoch: int,
    train_acc: float,
    test_acc: float,
    path: Path,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": {
            "gnn_type": config.gnn_type.name,
            "depth": config.depth,
            "num_layers": config.effective_num_layers(),
            "hidden_dim": config.hidden_dim,
            "last_layer_fa": config.last_layer_fa,
            "unroll": config.unroll,
            "layer_norm": config.layer_norm,
            "activation": config.activation,
            "residual": config.residual,
        },
        "epoch": epoch,
        "train_acc": train_acc,
        "test_acc": test_acc,
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, path)
    print(f"Checkpoint saved to {path}")


def load_model(path: Path, input_dim: int, output_dim: int, device: torch.device) -> GNNModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = GNNModel(
        gnn_type=GNNType.from_string(cfg["gnn_type"]),
        num_layers=cfg["num_layers"],
        input_dim=input_dim,
        hidden_dim=cfg["hidden_dim"],
        output_dim=output_dim,
        last_layer_fa=cfg["last_layer_fa"],
        unroll=cfg["unroll"],
        layer_norm=cfg["layer_norm"],
        activation=cfg["activation"],
        residual=cfg["residual"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(
        f"Loaded model from {path} (epoch {ckpt['epoch']}, "
        f"train_acc={ckpt['train_acc']:.4f}, test_acc={ckpt['test_acc']:.4f})"
    )
    return model


@torch.no_grad()
def evaluate(
    model: GNNModel,
    dataset: list[Data],
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    correct = total = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch).argmax(dim=1)
        correct += pred.eq(batch.y).sum().item()
        total += batch.y.size(0)
    return correct / total


def train(
    config: ExperimentConfig,
    resume: str | None = None,
    dataset_cls: type[_BaseTreeDataset] = TreeDataset,
    db_path: Path | None = None,
) -> tuple[float, float, int]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = get_device()
    print(f"Using device: {device}")

    dataset = dataset_cls(config.depth)
    X_train, X_test, in_dim, out_dim = dataset.generate_data(config.train_fraction)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    num_layers = config.effective_num_layers()
    model = GNNModel(
        gnn_type=config.gnn_type,
        num_layers=num_layers,
        input_dim=in_dim,
        hidden_dim=config.hidden_dim,
        output_dim=out_dim,
        last_layer_fa=config.last_layer_fa,
        unroll=config.unroll,
        layer_norm=config.layer_norm,
        activation=config.activation,
        residual=config.residual,
    ).to(device)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", threshold_mode="abs", factor=0.5, patience=10
    )

    best_train_acc = best_test_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    rounds_at_perfect = 0
    perfect_stop_rounds = max(1, 300 // config.eval_every)
    start_round = 1
    save_path = Path(config.save_dir)

    run_id = f"{config.gnn_type.name.lower()}_d{config.depth}_{uuid.uuid4().hex[:8]}"
    db_conn = get_connection() if db_path is None else get_connection(db_path)

    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        ckpt_cfg = ckpt["config"]
        model = GNNModel(
            gnn_type=GNNType.from_string(ckpt_cfg["gnn_type"]),
            num_layers=ckpt_cfg["num_layers"],
            input_dim=in_dim,
            hidden_dim=ckpt_cfg["hidden_dim"],
            output_dim=out_dim,
            last_layer_fa=ckpt_cfg["last_layer_fa"],
            unroll=ckpt_cfg["unroll"],
            layer_norm=ckpt_cfg["layer_norm"],
            activation=ckpt_cfg["activation"],
            residual=ckpt_cfg["residual"],
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", threshold_mode="abs", factor=0.5, patience=10
        )
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_round = ckpt["epoch"] // config.eval_every + 1
        best_train_acc = ckpt["train_acc"]
        best_test_acc = ckpt["test_acc"]
        best_epoch = ckpt["epoch"]
        print(
            f"Resumed from {resume} at epoch {ckpt['epoch']} "
            f"(train_acc={best_train_acc:.4f}, test_acc={best_test_acc:.4f})"
            f" [restored arch: activation={ckpt_cfg['activation']}, "
            f"layer_norm={ckpt_cfg['layer_norm']}, residual={ckpt_cfg['residual']}]"
        )

    random.shuffle(X_train)
    train_batches = prebatch_to_device(X_train, config.batch_size, device)
    num_batches = len(train_batches)
    print(f"Pre-batched: {num_batches} batches on {device}")

    num_rounds = config.max_epochs // config.eval_every
    for round_idx in range(start_round, num_rounds + 1):
        model.train()

        total_loss_t = torch.zeros(1, device=device)
        total_correct_t = torch.zeros(1, dtype=torch.long, device=device)
        total_examples = 0
        optimizer.zero_grad()
        step_count = 0

        for _epoch in range(config.eval_every):
            order = torch.randperm(num_batches)
            for idx in order:
                batch = train_batches[idx]
                out = model(batch)
                loss = F.cross_entropy(out, batch.y)

                total_loss_t += loss.detach() * batch.num_graphs
                total_examples += batch.num_graphs
                total_correct_t += out.detach().argmax(dim=1).eq(batch.y).sum()

                (loss / config.accum_grad).backward()
                step_count += 1
                if step_count % config.accum_grad == 0:
                    optimizer.step()
                    optimizer.zero_grad()

        train_acc = total_correct_t.item() / total_examples
        avg_loss = total_loss_t.item() / total_examples
        scheduler.step(train_acc)

        test_acc = 0 
        epoch = round_idx * config.eval_every
        lr = optimizer.param_groups[0]["lr"]

        # For early stopping
        improved = False
        if config.stop is StopCriterion.TRAIN:
            if train_acc > best_train_acc + 1e-4:
                best_train_acc, best_test_acc, best_epoch = train_acc, test_acc, epoch
                epochs_no_improve = 0
                improved = True
            else:
                epochs_no_improve += 1
        else:
            if test_acc > best_test_acc + 1e-4:
                best_test_acc, best_train_acc, best_epoch = test_acc, train_acc, epoch
                epochs_no_improve = 0
                improved = True
            else:
                epochs_no_improve += 1

        tag = " *" if improved else ""
        print(
            f"Epoch {epoch:>6d} | LR {lr:.6f} | "
            f"Loss {avg_loss:.5f} | Train {train_acc:.4f} | Test {test_acc:.4f}{tag}"
        )

        insert_metric(
            conn=db_conn,
            run_id=run_id,
            gnn_type=config.gnn_type.name,
            depth=config.depth,
            num_layers=num_layers,
            epoch=epoch,
            train_acc=train_acc,
            test_acc=test_acc,
            loss=avg_loss,
            lr=lr,
            layer_norm=config.layer_norm,
            activation=config.activation,
            residual=config.residual,
            last_layer_fa=config.last_layer_fa,
        )

        # Save best model
        if improved:
            ckpt_path = (
                save_path
                / f"{config.gnn_type.name.lower()}_depth{config.depth}_best.pt"
            )
            save_checkpoint(model, config, epoch, train_acc, test_acc, ckpt_path, optimizer, scheduler)

        if round(train_acc, 4) == 1.0:
            rounds_at_perfect += 1
            if rounds_at_perfect >= perfect_stop_rounds:
                print(f"Train accuracy at 1.0000 for {rounds_at_perfect * config.eval_every} epochs, stopping.")
                break
        else:
            rounds_at_perfect = 0
        if epochs_no_improve >= config.patience:
            print(
                f"No improvement for {config.patience * config.eval_every} epochs, stopping."
            )
            break

    db_conn.close()
    print(
        f"Best Train: {best_train_acc:.4f}, Test: {best_test_acc:.4f}, Epoch: {best_epoch}"
    )
    return best_train_acc, best_test_acc, best_epoch
