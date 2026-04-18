# Script for running binary tree experiment, testing different architectures 
# on binary trees of different lengths for the neighbors matching problem.

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ExperimentConfig, GNNType, StopCriterion
from src.training import train


def main():
    parser = ArgumentParser(description="Bottleneck GNN experiments")
    parser.add_argument("--type", default="GCN", type=str, help="GNN type: GCN, GGNN, GIN, GAT")
    parser.add_argument("--depth", default=3, type=int)
    parser.add_argument("--num_layers", default=None, type=int)
    parser.add_argument("--hidden_dim", default=16, type=int)
    parser.add_argument("--train_fraction", default=0.8, type=float)
    parser.add_argument("--max_epochs", default=20000, type=int)
    parser.add_argument("--eval_every", default=100, type=int)
    parser.add_argument("--batch_size", default=1024, type=int)
    parser.add_argument("--accum_grad", default=1, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--patience", default=20, type=int)
    parser.add_argument("--stop", default="TRAIN", type=str, choices=["TRAIN", "TEST"])
    parser.add_argument("--last_layer_fa", action="store_true")
    parser.add_argument("--no_layer_norm", action="store_true")
    parser.add_argument("--no_activation", action="store_true")
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument("--unroll", action="store_true")
    parser.add_argument("--save_dir", default="checkpoints", type=str)
    parser.add_argument("--loader_workers", default=0, type=int)
    parser.add_argument("--sweep", action="store_true", help="Run depths 2-6")
    parser.add_argument("--min_depth", default=2, type=int)
    parser.add_argument("--max_depth", default=6, type=int)
    parser.add_argument("--resume", default=None, type=str, help="Path to checkpoint to resume from")

    args = parser.parse_args()

    config = ExperimentConfig(
        gnn_type=GNNType.from_string(args.type),
        depth=args.depth,
        num_layers=args.num_layers,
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
        layer_norm=not args.no_layer_norm,
        activation=not args.no_activation,
        residual=not args.no_residual,
        unroll=args.unroll,
        save_dir=args.save_dir,
        loader_workers=args.loader_workers,
    )

    if args.sweep:
        gnn_arch_settings = {
            GNNType.GCN:  {"layer_norm": True,  "activation": True,  "residual": True},
            GNNType.GGNN: {"layer_norm": False, "activation": False, "residual": False},
            GNNType.GIN:  {"layer_norm": True,  "activation": True,  "residual": True},
            GNNType.GAT:  {"layer_norm": True,  "activation": False, "residual": True},
        }

        gnn_batch_overrides = {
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
                8: {"batch_size": 512, "accum_grad": 4},
            },
            GNNType.GIN: {
                2: {"batch_size": 64, "eval_every": 1000},
                3: {"batch_size": 64},
                4: {"batch_size": 1024},
                5: {"batch_size": 1024},
                6: {"batch_size": 1024},
                7: {"batch_size": 1024, "accum_grad": 2},
                8: {"batch_size": 512, "accum_grad": 4},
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

        arch = gnn_arch_settings.get(config.gnn_type, {})
        overrides = gnn_batch_overrides.get(config.gnn_type, {})
        results = {}
        for depth in range(args.min_depth, args.max_depth + 1):
            cfg = ExperimentConfig(
                **{
                    **{k: v for k, v in config.__dict__.items()},
                    "depth": depth,
                    "num_layers": depth + 1,
                    **arch,
                    **(overrides.get(depth, {})),
                }
            )
            print(f"\n{'='*60}")
            print(f"Depth {depth}, Layers {cfg.effective_num_layers()}")
            print(f"{'='*60}")
            tr, te, ep = train(cfg)
            results[depth] = (tr, te, ep)

        print(f"\n{'='*60}")
        print(f"Summary — {config.gnn_type.name}")
        print(f"{'='*60}")
        print(f"{'Depth':>5} {'Train':>8} {'Test':>8} {'Epoch':>7}")
        for d in range(args.min_depth, args.max_depth + 1):
            tr, te, ep = results[d]
            print(f"{d:>5} {tr:>8.4f} {te:>8.4f} {ep:>7}")

        summary_path = Path(config.save_dir) / f"{config.gnn_type.name.lower()}_sweep.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(
                {str(d): {"train_acc": r[0], "test_acc": r[1], "epoch": r[2]} for d, r in results.items()},
                f,
                indent=2,
            )
        print(f"Sweep results saved to {summary_path}")
    else:
        train(config, resume=args.resume)


if __name__ == "__main__":
    main()
