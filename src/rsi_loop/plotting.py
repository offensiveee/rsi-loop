"""Charts for one experiment, drawn only from that run's logs."""

from __future__ import annotations

import json
from pathlib import Path

_MATH = "#1F4E79"
_CODE = "#C46B2C"
_COMBINED = "#1B7F4E"
_BASELINE = "#6B7280"
_KEEP = "#1B7F4E"
_DROP = "#B42318"
_FUNNEL = ("#1F4E79", "#3D7EA6", "#7BA7C9", "#1B7F4E")


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#1F2933",
            "axes.labelcolor": "#1F2933",
            "xtick.color": "#1F2933",
            "ytick.color": "#1F2933",
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.8,
            "font.size": 11,
            "axes.titlesize": 13,
            "legend.frameon": False,
            "lines.linewidth": 2.2,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    if path.suffix.lower() == ".png":
        figure.savefig(path.with_suffix(".svg"))
    figure.clf()
    import matplotlib.pyplot as plt

    plt.close(figure)


def plot_metrics(rows: list[dict], path: Path) -> None:
    plt = _pyplot()
    generations = [int(row["generation"]) for row in rows]
    math_scores = [float(row["math_accuracy"]) for row in rows]
    code_scores = [float(row["code_accuracy"]) for row in rows]
    combined = [float(row["combined_accuracy"]) for row in rows]
    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    if combined:
        axis.axhline(combined[0], color=_BASELINE, linestyle="--", linewidth=1.2, label="baseline combined")
    axis.plot(generations, math_scores, marker="o", color=_MATH, label="math pass@1")
    axis.plot(generations, code_scores, marker="s", color=_CODE, label="code pass@1")
    axis.plot(generations, combined, marker="D", color=_COMBINED, label="combined")
    for row, score in zip(rows, combined):
        decision = str(row.get("decision", ""))
        if decision in {"keep", "rollback"}:
            axis.scatter(
                [int(row["generation"])],
                [score],
                s=80,
                zorder=5,
                color=_KEEP if decision == "keep" else _DROP,
                marker="*" if decision == "keep" else "X",
                label=decision if decision not in axis.get_legend_handles_labels()[1] else None,
            )
            axis.annotate(
                decision,
                (int(row["generation"]), score),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
                color=_KEEP if decision == "keep" else _DROP,
            )
    axis.set_xlabel("generation (0 = base model)")
    axis.set_ylabel("held-out pass@1")
    axis.set_ylim(-0.05, 1.05)
    axis.set_xticks(generations)
    axis.set_title("Held-out accuracy by generation")
    axis.legend(loc="best")
    _save(figure, path)


def plot_samples(rows: list[dict], path: Path) -> None:
    plot_funnel(rows, path)


def plot_funnel(rows: list[dict], path: Path) -> None:
    """Proposed problems, verified solutions, deduped rows, and rows that were trained."""
    plt = _pyplot()
    import numpy as np

    generations = [int(row["generation"]) for row in rows if int(row["generation"]) > 0]
    stages = (
        ("proposed", "proposed", lambda row: int(row.get("proposed_math") or 0) + int(row.get("proposed_code") or 0)),
        ("verified", "verified", lambda row: int(row.get("verified") or 0)),
        ("deduped", "deduped", lambda row: int(row.get("fresh") or 0)),
        ("trained", "trained", lambda row: int(row.get("trained") or 0)),
    )
    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    if not generations:
        axis.text(0.5, 0.5, "no generations", ha="center", va="center", transform=axis.transAxes)
    else:
        width = 0.18
        positions = np.arange(len(generations))
        selected = [row for row in rows if int(row["generation"]) > 0]
        for offset, ((_, label, getter), color) in enumerate(zip(stages, _FUNNEL)):
            values = [getter(row) for row in selected]
            axis.bar(positions + (offset - 1.5) * width, values, width=width, color=color, label=label)
        axis.set_xticks(positions)
        axis.set_xticklabels([str(item) for item in generations])
    axis.set_xlabel("generation")
    axis.set_ylabel("count")
    axis.set_title("Self-generated data funnel")
    axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _save(figure, path)


def plot_loss(run_dir: Path, path: Path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    found = False
    for folder in sorted((run_dir / "generations").glob("gen_*")):
        meta_path = folder / "checkpoint" / "train_meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        losses = [float(value) for value in meta.get("step_losses", [])]
        if not losses:
            continue
        found = True
        axis.plot(range(1, len(losses) + 1), losses, marker="o", label=folder.name.replace("gen_", "generation "))
    axis.set_xlabel("training step")
    axis.set_ylabel("cross-entropy loss")
    axis.set_title("LoRA training loss")
    if found:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "no training steps", ha="center", va="center", transform=axis.transAxes)
    _save(figure, path)


def plot_summary(rows: list[dict], path: Path) -> None:
    """A compact table of the logged generation metrics."""
    plt = _pyplot()
    headers = ["gen", "decision", "math", "code", "combined", "trained", "loss", "seconds"]
    table = []
    for row in rows:
        loss = row.get("train_loss")
        table.append(
            [
                str(row.get("generation")),
                str(row.get("decision")),
                f"{int(row.get('math_correct') or 0)}/{int(row.get('math_total') or 0)}",
                f"{int(row.get('code_correct') or 0)}/{int(row.get('code_total') or 0)}",
                f"{float(row.get('combined_accuracy') or 0):.3f}",
                str(int(row.get("trained") or 0)),
                "" if loss is None else f"{float(loss):.4f}",
                f"{float(row.get('seconds') or 0):.1f}",
            ]
        )
    figure, axis = plt.subplots(figsize=(9.2, 0.7 + 0.38 * max(1, len(table))))
    axis.axis("off")
    axis.set_title("Generation log", loc="left", pad=8)
    rendered = axis.table(cellText=table or [["—"] * len(headers)], colLabels=headers, loc="center")
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(9)
    rendered.scale(1, 1.35)
    for (row_index, _), cell in rendered.get_celld().items():
        cell.set_edgecolor("#E5E7EB")
        if row_index == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(color="white", weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#F8FAFC")
    _save(figure, path)


def render_charts(run_dir: Path) -> list[Path]:
    """Rebuild every figure from metrics.json and the per-generation train logs."""
    rows = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    plot_metrics(rows, run_dir / "accuracy.png")
    plot_metrics(rows, run_dir / "plot.png")
    plot_funnel(rows, run_dir / "funnel.png")
    plot_funnel(rows, run_dir / "samples.png")
    plot_loss(run_dir, run_dir / "loss.png")
    plot_summary(rows, run_dir / "summary.png")
    written = []
    for name in ("accuracy", "funnel", "loss", "summary", "plot", "samples"):
        for suffix in (".png", ".svg"):
            path = run_dir / f"{name}{suffix}"
            if path.is_file():
                written.append(path)
    return written


def write_experiment_log(run_dir: Path) -> Path:
    """One JSON document a chart or a table can be rebuilt from."""
    config = {}
    config_path = run_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    blind = {}
    blind_path = run_dir / "blind_set.json"
    if blind_path.is_file():
        blind = json.loads(blind_path.read_text(encoding="utf-8"))
    rows = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    generations = []
    for row in rows:
        generations.append(
            {
                "generation": row.get("generation"),
                "decision": row.get("decision"),
                "math_pass_at_1": row.get("math_accuracy"),
                "code_pass_at_1": row.get("code_accuracy"),
                "combined": row.get("combined_accuracy"),
                "math_correct": row.get("math_correct"),
                "math_total": row.get("math_total"),
                "code_correct": row.get("code_correct"),
                "code_total": row.get("code_total"),
                "proposed": int(row.get("proposed_math") or 0) + int(row.get("proposed_code") or 0),
                "verified": row.get("verified"),
                "deduped": row.get("fresh"),
                "trained": row.get("trained"),
                "samples_drawn": row.get("samples_drawn"),
                "rejected": row.get("rejected"),
                "train_loss": row.get("train_loss"),
                "train_steps": row.get("train_steps"),
                "wall_seconds": row.get("seconds"),
            }
        )
    payload = {
        "model_id": config.get("model_id"),
        "blind_set": config.get("blind_set"),
        "blind_notes": blind.get("notes"),
        "fallback": blind.get("fallback"),
        "device": config.get("device"),
        "eval_max_new_tokens": config.get("eval_max_new_tokens") or config.get("max_new_tokens"),
        "generations": generations,
    }
    path = run_dir / "experiment.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
