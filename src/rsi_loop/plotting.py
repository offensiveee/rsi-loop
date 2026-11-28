"""Write a small accuracy chart for one run."""

from __future__ import annotations

from pathlib import Path


def plot_metrics(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generations = [int(row["generation"]) for row in rows]
    math_scores = [float(row["math_accuracy"]) for row in rows]
    code_scores = [float(row["code_accuracy"]) for row in rows]
    combined = [float(row["combined_accuracy"]) for row in rows]

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(generations, math_scores, marker="o", label="math")
    axis.plot(generations, code_scores, marker="s", label="code")
    axis.plot(generations, combined, marker="D", linewidth=2, label="combined")
    for row, score in zip(rows, combined):
        decision = str(row.get("decision", ""))
        if decision in {"baseline", ""}:
            continue
        axis.annotate(
            decision,
            (int(row["generation"]), score),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axis.set_xlabel("generation (0 = base model)")
    axis.set_ylabel("held-out accuracy")
    axis.set_ylim(-0.05, 1.05)
    axis.set_xticks(generations)
    axis.set_title("Held-out accuracy by generation")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
