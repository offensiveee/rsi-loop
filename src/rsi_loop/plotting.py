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
    axis.legend(loc="center right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_samples(rows: list[dict], path: Path) -> None:
    """Kept training rows versus solution samples that were not kept."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generations = [int(row["generation"]) for row in rows]
    kept = [int(row.get("fresh") or 0) for row in rows]
    rejected = [int(row.get("rejected") or 0) for row in rows]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.bar(generations, kept, color="#2A9D8F", label="kept")
    axis.bar(generations, rejected, bottom=kept, color="#D0D5DD", label="rejected")
    axis.set_xlabel("generation (0 = base model)")
    axis.set_ylabel("solution samples")
    axis.set_xticks(generations)
    axis.set_title("Samples kept and rejected")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_loss(run_dir: Path, path: Path) -> None:
    """Per-step training loss for each generation that actually trained."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    found = False
    generations = sorted((run_dir / "generations").glob("gen_*"))
    for folder in generations:
        meta_path = folder / "checkpoint" / "train_meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        losses = [float(value) for value in meta.get("step_losses", [])]
        if not losses:
            continue
        found = True
        axis.plot(range(1, len(losses) + 1), losses, marker="o", label=folder.name)
    axis.set_xlabel("training step")
    axis.set_ylabel("loss")
    axis.set_title("LoRA training loss")
    axis.grid(True, axis="y", alpha=0.3)
    if found:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "no training steps", ha="center", va="center", transform=axis.transAxes)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
