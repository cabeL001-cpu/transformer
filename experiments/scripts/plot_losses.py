"""Plot train/val loss for the four controlled experiments.

Each experiment gets one figure with two panels:
  left  - early stage: loss descent speed (first 200 steps; 1400 for normalization
          so both divergence events at step 514 and 1340 stay visible)
  right - stable stage: final loss level (last 1.5k steps)
Figures are sized so they render large on a 16:9 beamer slide with readable text.
"""

from pathlib import Path
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from experiment_store import read_rows

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
DATA = EXPERIMENTS_DIR / "data"
FIGS = Path(os.environ.get("CS336_FIG_DIR", EXPERIMENTS_DIR / "figs"))
FIGS.mkdir(parents=True, exist_ok=True)

UNIFORM = math.log(10000.0)  # cross-entropy of uniform prediction over the 10k vocab

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

EXPERIMENTS = {
    "learning_rate": {
        "suptitle": "Learning rate: descent speed (early) vs final loss level (stable)",
        "runs": [
            ("baseline", r"baseline, $\alpha_{max}$=0.005", "black"),
            ("lr_003", r"$\alpha_{max}$=0.003", "#1f77b4"),
            ("lr_0075", r"$\alpha_{max}$=0.0075", "#d62728"),
        ],
        "early": (0, 200),
        "stable": (3500, 5000),
        "early_ylim": (3.1, 9.7),
        "figsize": (10.0, 2.9),
        "show_uniform": False,
        "divergences": [],
    },
    "normalization": {
        "suptitle": "Normalization: pre-norm (baseline) / post-norm / none",
        "runs": [
            ("baseline", "pre-norm (baseline)", "black"),
            ("post_norm", "post-norm", "#2ca02c"),
            ("no_norm_lr_0005", r"no norm, $\alpha_{max}$=0.0005", "#1f77b4"),
            ("no_norm_lr_0015", r"no norm, $\alpha_{max}$=0.0015", "#ff7f0e"),
            ("no_norm", r"no norm, $\alpha_{max}$=0.005", "#d62728"),
        ],
        "early": (0, 1400),
        "stable": (3500, 5000),
        "early_ylim": (1.5, 10.6),
        "figsize": (10.5, 2.95),
        "show_uniform": True,
        "divergences": [
            (514, "#d62728", (598, 9.95, "left"),
             r"no norm, $\alpha_{max}$=0.005: diverges $\to\infty$ (NaN @514)"),
            (1340, "#ff7f0e", (1318, 8.35, "right"),
             r"no norm, $\alpha_{max}$=0.0015: diverges $\to\infty$ (NaN @1340)"),
        ],
    },
    "position_encoding": {
        "suptitle": "Position encoding: RoPE (baseline) vs no position encoding",
        "runs": [
            ("baseline", "RoPE (baseline)", "black"),
            ("no_rope", "no position encoding", "#9467bd"),
        ],
        "early": (0, 200),
        "stable": (3500, 5000),
        "early_ylim": (3.1, 9.7),
        "figsize": (10.0, 2.9),
        "show_uniform": False,
        "divergences": [],
    },
    "linear": {
        "suptitle": "FFN: SwiGLU (baseline) vs SiLU, roughly equal parameters",
        "runs": [
            ("baseline", r"SwiGLU, $d_{ff}$=1344 (baseline)", "black"),
            ("silu", r"SiLU, $d_{ff}$=2048", "#1f77b4"),
        ],
        "early": (0, 200),
        "stable": (3500, 5000),
        "early_ylim": (3.1, 9.7),
        "figsize": (10.0, 2.9),
        "show_uniform": False,
        "divergences": [],
    },
}


FIGURE_GROUPS = {'learning_rate': 'lr', 'stress': 'lr', 'batch': 'batch', 'batch_bars': 'batch', 'allnorm': 'norm', 'normalization': 'norm', 'norm_order': 'norm', 'norm_remove': 'norm', 'linear': 'ffn', 'position_encoding': 'rope', 'classical': 'classical_chinese', 'precision': 'data_type', 'precision_bars': 'data_type', 'long': 'owt', 'timed': 'owt'}


def figure_dir(name):
    """Return the directory for one experimental figure."""
    path = FIGS / FIGURE_GROUPS[name] if name in FIGURE_GROUPS else FIGS
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_data():
    train, val = {}, {}
    for group in ("lr", "norm", "ffn", "rope"):
        records = {}
        for row in read_rows(group, "train_loss"):
            records.setdefault(row["run"], []).append((int(row["step"]), float(row["loss"])))
        for run, rows in records.items():
            train.setdefault(run, rows)
        for row in read_rows(group, "val_loss"):
            if row["context_length"] == "128" and row["protocol"] in {"archived_eval", "checkpoint_eval"}:
                val.setdefault(row["run"], {})[int(row["step"])] = float(row["loss"])
    return train, val


def finite_series(pairs):
    steps = np.array([s for s, v in pairs if math.isfinite(v)])
    losses = np.array([v for s, v in pairs if math.isfinite(v)])
    return steps, losses


def style(ax):
    ax.grid(True, which="major", color="0.85", linewidth=0.6)
    ax.grid(True, which="minor", color="0.93", linewidth=0.4)
    ax.minorticks_on()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=9)


def plot_experiment(name, spec, train, val):
    fig, (ax_e, ax_s) = plt.subplots(1, 2, figsize=spec["figsize"])
    lab_entries = []

    for run, label, color in spec["runs"]:
        ts, tl = finite_series(train[run])

        # early panel: raw per-step train + val markers (val drawn on top)
        m = (ts <= spec["early"][1])
        ax_e.plot(ts[m], tl[m], color=color, lw=0.7, alpha=0.4, zorder=2)
        vs = sorted(val.get(run, {}).items())
        vx = np.array([s for s, _ in vs]) if vs else np.empty(0)
        vy = np.array([v for _, v in vs]) if vs else np.empty(0)
        me = vx <= spec["early"][1]
        if me.any():
            ax_e.plot(vx[me], vy[me], color=color, lw=2.0, marker="o", ms=4.6,
                      markerfacecolor=color, markeredgecolor="white",
                      markeredgewidth=0.7, zorder=5)

        # stable panel: raw per-step train + val markers (no smoothing)
        ms_ = (ts >= spec["stable"][0]) & (ts <= spec["stable"][1])
        ax_s.plot(ts[ms_], tl[ms_], color=color, lw=0.7, alpha=0.4, zorder=2)
        ms_v = (vx >= spec["stable"][0]) & (vx <= spec["stable"][1])
        if ms_v.any():
            ax_s.plot(vx[ms_v], vy[ms_v], color=color, lw=2.0, marker="o", ms=4.6,
                      markerfacecolor=color, markeredgecolor="white",
                      markeredgewidth=0.7, zorder=5)
        # collect final val values; labels are placed collision-free after layout
        if vs:
            lab_entries.append((vs[-1][1], vs[-1][0], color))

    if spec["show_uniform"]:
        ax_e.axhline(UNIFORM, color="0.45", lw=0.8, ls="--")

    for dstep, color, (tx, ty, ha), text in spec["divergences"]:
        ax_e.axvline(dstep, color=color, lw=0.9, ls=":")
        ax_e.annotate(text, xy=(dstep, UNIFORM + 0.1), xytext=(tx, ty),
                      ha=ha, va="center", fontsize=8.5, color=color,
                      arrowprops=dict(arrowstyle="->", color=color, lw=0.9))

    ax_e.set_xlim(*spec["early"])
    ax_e.set_ylim(*spec["early_ylim"])
    ax_e.set_xlabel("training step")
    ax_e.set_ylabel("loss")
    ax_e.set_title(f"early stage: descent speed (step {spec['early'][0]}-{spec['early'][1]})")
    style(ax_e)

    ax_s.set_xlim(spec["stable"][0], spec["stable"][1] + 320)
    ax_s.set_xlabel("training step")
    ax_s.set_title(f"stable stage: final loss level (step {spec['stable'][0]}-{spec['stable'][1]})")
    ax_s.margins(y=0.15)
    style(ax_s)

    train_handles = [Line2D([], [], color=c, lw=0.9, alpha=0.6, label=f"{lab} — train")
                     for _, lab, c in spec["runs"]]
    valid_handles = [Line2D([], [], color=c, lw=2.0, marker="o", ms=4.6,
                            markerfacecolor=c, markeredgecolor="white",
                            markeredgewidth=0.7,
                            label=f"{lab} — valid")
                     for _, lab, c in spec["runs"]]
    extra_handles = [Line2D([], [], color="0.35", lw=0.9, alpha=0.6,
                            label="train: raw per-step loss (no smoothing)")]
    if spec["show_uniform"]:
        extra_handles.append(Line2D([], [], color="0.45", lw=0.8, ls="--",
                                    label=f"uniform ln(10000) = {UNIFORM:.2f}"))
    # column-major legend: pairs train+valid per run so each column = one group
    handles = [h for pair in zip(train_handles, valid_handles) for h in pair]
    handles += extra_handles
    ncol = len(spec["runs"]) + 1
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.975), ncol=ncol,
               fontsize=7.6 if len(spec["runs"]) <= 3 else 6.8, frameon=False,
               columnspacing=0.9, handlelength=1.3, handletextpad=0.45)

    fig.suptitle(spec["suptitle"], fontsize=10.5, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.80))

    # place final-val value labels at the right end, separated by at least one text line
    if lab_entries:
        fig.canvas.draw()
        bb = ax_s.get_window_extent()
        ylo, yhi = ax_s.get_ylim()
        units_per_pt = (yhi - ylo) / bb.height * fig.dpi / 72.0
        min_gap = 13 * units_per_pt
        prev = None
        for lv, ls, color in sorted(lab_entries):
            y = lv if prev is None or lv - prev >= min_gap else prev + min_gap
            prev = y
            ax_s.annotate(f"{lv:.3f}", xy=(ls, lv), textcoords="offset points",
                          xytext=(12, (y - lv) / units_per_pt), fontsize=9,
                          color=color, va="center")

    output = figure_dir(name)
    out_pdf = output / f"{name}.pdf"
    out_png = output / f"{name}.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, dpi=230, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"saved {out_pdf.name} and {out_png.name}")


def main():
    train, val = load_data()
    for name, spec in EXPERIMENTS.items():
        plot_experiment(name, spec, train, val)


if __name__ == "__main__":
    main()
