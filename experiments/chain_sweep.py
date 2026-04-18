from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ExperimentConfig, GNNType, StopCriterion
from src.datasets.tree_dataset import ChainTreeDataset
from src.training import train

RESULTS_DIR = Path("results/chain_results")
CKPT_ROOT = Path("checkpoints/chain")
DB_PATH = RESULTS_DIR / "chain.db"


GNN_ARCH_SETTINGS: dict[GNNType, dict] = {
    GNNType.GCN:  {"layer_norm": True,  "activation": True,  "residual": True},
    GNNType.GGNN: {"layer_norm": False, "activation": False, "residual": False},
    GNNType.GIN:  {"layer_norm": True,  "activation": True,  "residual": True},
    GNNType.GAT:  {"layer_norm": True,  "activation": False, "residual": True},
}

GNN_BATCH_OVERRIDES: dict[GNNType, dict[int, dict]] = {
    GNNType.GCN: {
        2: {"batch_size": 64, "eval_every": 1000},
        3: {"batch_size": 64},
        4: {"batch_size": 1024},
        5: {"batch_size": 1024},
        6: {"batch_size": 1024},
        7: {"batch_size": 2048},
        8: {"batch_size": 1024, "accum_grad": 2},
    },
    GNNType.GGNN: {
        2: {"batch_size": 64, "eval_every": 1000},
        3: {"batch_size": 64},
        4: {"batch_size": 1024},
        5: {"batch_size": 1024},
        6: {"batch_size": 1024},
        7: {"batch_size": 1024, "accum_grad": 2},
        8: {"batch_size": 512,  "accum_grad": 4},
    },
    GNNType.GIN: {
        2: {"batch_size": 64, "eval_every": 1000},
        3: {"batch_size": 64},
        4: {"batch_size": 1024},
        5: {"batch_size": 1024},
        6: {"batch_size": 1024},
        7: {"batch_size": 1024, "accum_grad": 2},
        8: {"batch_size": 512,  "accum_grad": 4},
    },
    GNNType.GAT: {
        2: {"batch_size": 64, "eval_every": 1000},
        3: {"batch_size": 64},
        4: {"batch_size": 1024},
        5: {"batch_size": 1024},
        6: {"batch_size": 1024},
        7: {"batch_size": 2048},
        8: {"batch_size": 1024, "accum_grad": 2},
    },
}


def run_sweep(
    gnn_type: GNNType,
    base_config: ExperimentConfig,
    min_depth: int,
    max_depth: int,
) -> dict[int, tuple[float, float, int]]:
    
    arch = GNN_ARCH_SETTINGS[gnn_type]
    overrides = GNN_BATCH_OVERRIDES.get(gnn_type, {})
    ckpt_dir = CKPT_ROOT / gnn_type.name.lower()

    results: dict[int, tuple[float, float, int]] = {}
    for depth in range(min_depth, max_depth + 1):
        cfg = ExperimentConfig(
            **{
                **vars(base_config),
                "gnn_type": gnn_type,
                "depth": depth,
                "num_layers": depth + 1,
                "save_dir": str(ckpt_dir),
                **arch,
                **(overrides.get(depth, {})),
            }
        )

        print(f"\n{'='*60}")
        print(f"[Chain] {gnn_type.name}  depth={depth}  layers={cfg.effective_num_layers()}")
        print(f"{'='*60}")

        tr, te, ep = train(cfg, dataset_cls=ChainTreeDataset, db_path=DB_PATH)
        results[depth] = (tr, te, ep)

    return results


def print_summary(gnn_type: GNNType, results: dict[int, tuple[float, float, int]], min_depth: int, max_depth: int) -> None:
    print(f"\n{'='*60}")
    print(f"Summary — {gnn_type.name} (chain tree)")
    print(f"{'='*60}")
    print(f"{'Depth':>5} {'Train':>8} {'Test':>8} {'Epoch':>7}")
    for d in range(min_depth, max_depth + 1):
        if d in results:
            tr, te, ep = results[d]
            print(f"{d:>5} {tr:>8.4f} {te:>8.4f} {ep:>7}")


def save_results(gnn_type: GNNType, results: dict[int, tuple[float, float, int]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{gnn_type.name.lower()}_sweep.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                str(d): {"train_acc": r[0], "test_acc": r[1], "epoch": r[2]}
                for d, r in results.items()
            },
            f,
            indent=2,
        )
    print(f"Results saved to {out_path}")


def main() -> None:
    parser = ArgumentParser(description="Chain-tree bottleneck sweep")
    parser.add_argument("--type", default="GCN", type=str, help="GNN type: GCN, GGNN, GIN, GAT")
    parser.add_argument("--all", action="store_true", help="Run all four GNN types sequentially")
    parser.add_argument("--min_depth", default=2, type=int)
    parser.add_argument("--max_depth", default=6, type=int)
    parser.add_argument("--hidden_dim", default=16, type=int)
    parser.add_argument("--train_fraction", default=0.8, type=float)
    parser.add_argument("--max_epochs", default=50000, type=int)
    parser.add_argument("--eval_every", default=100, type=int)
    parser.add_argument("--batch_size", default=1024, type=int)
    parser.add_argument("--accum_grad", default=1, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--patience", default=20, type=int)
    parser.add_argument("--stop", default="TRAIN", type=str, choices=["TRAIN", "TEST"])
    parser.add_argument("--last_layer_fa", action="store_true")
    parser.add_argument("--loader_workers", default=0, type=int)
    args = parser.parse_args()


    base_config = ExperimentConfig(
        gnn_type=GNNType.GCN,      
        hidden_dim=args.hidden_dim,
        train_fraction=args.train_fraction,
        max_epochs=args.max_epochs,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        accum_grad=args.accum_grad,
        lr=args.lr,
        patience=args.patience,
        stop=StopCriterion.from_string(args.stop),
        last_layer_fa=args.last_layer_fa,
        loader_workers=args.loader_workers,
        save_dir=str(CKPT_ROOT),  
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    types_to_run = (
        [GNNType.GCN, GNNType.GGNN, GNNType.GIN, GNNType.GAT]
        if args.all
        else [GNNType.from_string(args.type)]
    )

    all_results: dict[GNNType, dict[int, tuple[float, float, int]]] = {}
    for gnn_type in types_to_run:
        results = run_sweep(gnn_type, base_config, args.min_depth, args.max_depth)
        all_results[gnn_type] = results
        print_summary(gnn_type, results, args.min_depth, args.max_depth)
        save_results(gnn_type, results)

    if len(types_to_run) > 1:
        print(f"\n{'='*60}")
        print("Combined summary : chain tree")
        print(f"{'='*60}")
        for gnn_type in types_to_run:
            print_summary(gnn_type, all_results[gnn_type], args.min_depth, args.max_depth)


if __name__ == "__main__":
    main()
