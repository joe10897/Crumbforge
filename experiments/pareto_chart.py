"""Draw the bytes-accuracy-robustness Pareto frontier from pareto_results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_polished = HERE / "pareto_polished.json"
rows = json.loads((_polished if _polished.exists() else HERE / "pareto_results.json").read_text())
bench = json.loads((HERE / "benchmark_results.json").read_text()) if (HERE / "benchmark_results.json").exists() else []

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=200)
fig.patch.set_facecolor("white")
fig.suptitle("CrumbForge Pareto sweep — searched from scratch, strict split",
             fontsize=14, weight="bold", x=0.02, ha="left")

styles = {("mnist", "pow"): ("o", "#111111"), ("mnist", "mod89"): ("s", "#c0392b"),
          ("fashion", "pow"): ("o", "#888888"), ("fashion", "mod89"): ("s", "#e67e22")}

# Panel 1: bytes vs test accuracy
ax = axes[0]
for (ds, gen), (marker, color) in styles.items():
    pts = sorted([r for r in rows if r["dataset"] == ds and r["generator"] == gen],
                 key=lambda r: r["bytes"])
    if not pts:
        continue
    ax.plot([r["bytes"] for r in pts], [r["test_acc"] for r in pts],
            marker=marker, color=color, label=f"{ds} {gen}", linewidth=1.6)
    for r in pts:
        ax.annotate(f"{r['test_acc']:.1f}", (r["bytes"], r["test_acc"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
ax.scatter([154], [95.11], marker="*", s=260, color="#2471a3", zorder=5,
           label="Cranmer published (154B)")
for r in bench:  # earlier 60-generation benchmark, hollow markers
    marker, color = styles[(r["dataset"], r["generator"])]
    ax.scatter([r["bytes"]], [r["test_acc"]], marker=marker, s=90,
               facecolors="none", edgecolors=color, linewidths=1.4, zorder=4)
ax.set_xlabel("program bytes (weights included)")
ax.set_ylabel("test accuracy %")
ax.set_title("Bytes vs accuracy", loc="left", fontsize=11)
ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

# Panel 2: bytes vs robustness (shift 3px), MNIST only
ax = axes[1]
for gen in ("pow", "mod89"):
    marker, color = styles[("mnist", gen)]
    pts = sorted([r for r in rows if r["dataset"] == "mnist" and r["generator"] == gen],
                 key=lambda r: r["bytes"])
    ax.plot([r["bytes"] for r in pts], [r["test_acc"] for r in pts],
            marker=marker, color=color, label=f"{gen} clean", linewidth=1.6)
    ax.plot([r["bytes"] for r in pts], [r["test_shift3px"] for r in pts],
            marker=marker, color=color, linestyle="--", label=f"{gen} shift 3px", linewidth=1.2)
ax.scatter([154], [53.56], marker="*", s=260, color="#2471a3", zorder=5)
ax.set_xlabel("program bytes")
ax.set_ylabel("MNIST test accuracy %")
ax.set_title("Robustness cost (MNIST)", loc="left", fontsize=11)
ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

# Panel 3: gap to continuous ceiling by bytes
ax = axes[2]
for (ds, gen), (marker, color) in styles.items():
    pts = sorted([r for r in rows if r["dataset"] == ds and r["generator"] == gen],
                 key=lambda r: r["bytes"])
    if not pts:
        continue
    ax.plot([r["bytes"] for r in pts],
            [r["ceiling_val"] - r["val_acc"] for r in pts],
            marker=marker, color=color, label=f"{ds} {gen}", linewidth=1.6)
ax.axhline(0, color="#111111", linewidth=0.8)
ax.set_xlabel("program bytes")
ax.set_ylabel("val gap to ceiling (points)")
ax.set_title("Search gap vs byte budget", loc="left", fontsize=11)
ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

fig.text(0.02, 0.01, "Solid: 200-generation sweep + 20k polish.  Hollow: earlier 60-generation benchmark (same split).  Star: Cranmer published program.",
         fontsize=8, color="#555555")
fig.tight_layout(rect=[0, 0.04, 1, 0.92])
out = HERE / "pareto.png"
fig.savefig(out, facecolor="white")
print(out)
