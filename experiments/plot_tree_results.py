
#Plot best training accuracy vs. depth for each GNN architecture.

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PLOTS_DIR = Path("plots")

GNN_TYPES = ["GCN", "GGNN", "GIN", "GAT"]

STYLE: dict[str, dict] = {
    "GCN":  {"color": "#3764AC", "marker": "o",  "linestyle": "-"},
    "GGNN": {"color": "#DD8452", "marker": "s",  "linestyle": "--"},
    "GIN":  {"color": "#55A868", "marker": "^",  "linestyle": "-."},
    "GAT":  {"color": "#C44E52", "marker": "D",  "linestyle": ":"},
}


def load_from_db(db_path: Path) -> dict[str, dict[int, float]]:

    if not db_path.exists():
        return {}

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT gnn_type, depth, MAX(train_acc) AS best_train_acc
        FROM learning_curves
        GROUP BY gnn_type, depth
        ORDER BY gnn_type, depth
        """
    ).fetchall()
    conn.close()

    results: dict[str, dict[int, float]] = {}
    for gnn_type, depth, best_acc in rows:
        results.setdefault(gnn_type, {})[int(depth)] = float(best_acc)
    return results


def plot_topology(
    data: dict[str, dict[int, float]],
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))

    for gnn in GNN_TYPES:
        if gnn not in data:
            continue
        depths = sorted(data[gnn])
        accs = [data[gnn][d] for d in depths]
        s = STYLE[gnn]
        ax.plot(
            depths, accs,
            label=gnn,
            color=s["color"],
            marker=s["marker"],
            linestyle=s["linestyle"],
            linewidth=2,
            markersize=7,
        )

    ax.set_xlabel("Depth", fontsize=13)
    ax.set_ylabel("Training Accuracy", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=11, loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_comparison(
    binary_data: dict[str, dict[int, float]],
    chain_data: dict[str, dict[int, float]],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, data, subtitle in zip(
        axes,
        [binary_data, chain_data],
        ["Binary Tree", "Chain Tree"],
    ):
        for gnn in GNN_TYPES:
            if gnn not in data:
                continue
            depths = sorted(data[gnn])
            accs = [data[gnn][d] for d in depths]
            s = STYLE[gnn]
            ax.plot(
                depths, accs,
                label=gnn,
                color=s["color"],
                marker=s["marker"],
                linestyle=s["linestyle"],
                linewidth=2,
                markersize=7,
            )
        ax.set_title(subtitle, fontsize=13)
        ax.set_xlabel("Depth", fontsize=12)
        ax.set_ylim(-0.05, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.legend(fontsize=10, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Training Accuracy", fontsize=12)
    fig.suptitle("GNN Bottleneck: Binary Tree vs Chain Tree", fontsize=14, y=1.01)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    binary_data = load_from_db(root / "results" / "binary_tree_results" / "binary.db")
    chain_data  = load_from_db(root / "results" / "chain_results" / "chain.db")

    plots_dir = root / "plots"

    if binary_data:
        plot_topology(
            binary_data,
            title="GNN Bottleneck : Binary Tree",
            save_path=plots_dir / "binary_tree_results.png",
        )
    else:
        print("No binary-tree data found in binary.db")

    if chain_data:
        plot_topology(
            chain_data,
            title="GNN Bottleneck — Chain Tree",
            save_path=plots_dir / "chain_tree_results.png",
        )
    else:
        print("No chain-tree data found in chain.db")

    if binary_data and chain_data:
        plot_comparison(
            binary_data,
            chain_data,
            save_path=plots_dir / "comparison_results.png",
        )


if __name__ == "__main__":
    main()
