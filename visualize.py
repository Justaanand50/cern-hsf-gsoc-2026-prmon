"""
visualize.py
------------
Produces all figures for the report:
  Fig 1 – All four scenario time-series (PSS + nthreads overview)
  Fig 2 – mem_spike: raw PSS + four detector outputs
  Fig 3 – thread_surge: raw nthreads + four detector outputs
  Fig 4 – combined: PSS + nthreads + IF detections
  Fig 5 – Metrics bar chart (F1 per method per scenario)
  Fig 6 – CUSUM cumulative-sum trace for mem_spike (diagnostic)
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
PLOTS_DIR   = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

SCENARIO_CONFIGS = {
    "baseline":     {"primary": "pss",      "primary_label": "PSS (kB)"},
    "mem_spike":    {"primary": "pss",      "primary_label": "PSS (kB)"},
    "thread_surge": {"primary": "nthreads", "primary_label": "nthreads"},
    "combined":     {"primary": "pss",      "primary_label": "PSS (kB)"},
}

METHOD_KEYS   = ["zscore", "iqr", "iforest", "cusum"]
METHOD_LABELS = ["Z-score", "IQR fence", "Isolation Forest", "CUSUM"]
METHOD_COLORS = ["#e07b39", "#3a86ff", "#8338ec", "#06d6a0"]

PALETTE = {
    "truth":    "#d62728",   # ground-truth red
    "series":   "#1f77b4",   # main trace blue
    "anomaly":  "#ffba08",   # flagged span yellow
}

# ── helpers ───────────────────────────────────────────────────────────────────

def load_scenario(name):
    records = []
    with open(DATA_DIR / f"{name}.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    df     = pd.DataFrame(records)
    labels = np.load(DATA_DIR / f"{name}_labels.npy")
    preds  = np.load(RESULTS_DIR / f"{name}_preds.npy",
                     allow_pickle=True).item()
    return df, labels, preds


def shade_spans(ax, mask, color, alpha=0.25, label=None):
    """Shade contiguous True regions of boolean mask."""
    starts = np.where(np.diff(mask.astype(int), prepend=0) == 1)[0]
    ends   = np.where(np.diff(mask.astype(int), append=0)  == -1)[0]
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax.axvspan(s, e, color=color, alpha=alpha,
                   label=label if i == 0 else None)


def pss_to_mb(series):
    return series / 1024   # kB → MB


# ─────────────────────────────────────────────────────────────────────────────
# FIG 1 – Overview of all four scenarios
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=False)
fig.suptitle("Fig 1 – prmon Simulated Scenarios Overview", fontsize=15, fontweight="bold")

for ax, (name, cfg) in zip(axes, SCENARIO_CONFIGS.items()):
    df, labels, _ = load_scenario(name)
    t = df["wtime"] - df["wtime"].iloc[0]

    if cfg["primary"] == "pss":
        series = pss_to_mb(df["pss"].values)
        ylabel = "PSS (MB)"
    else:
        series = df["nthreads"].values.astype(float)
        ylabel = "nthreads"

    ax.plot(t, series, color=PALETTE["series"], lw=1.2, label=ylabel)
    shade_spans(ax, labels, PALETTE["truth"], alpha=0.30,
                label="Ground-truth anomaly")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(f"Scenario: {name}", fontsize=10, fontweight="semibold")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("Wall-clock time (s)", fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig1_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig1_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 – mem_spike: PSS trace + all four detectors
# ─────────────────────────────────────────────────────────────────────────────

name = "mem_spike"
df, labels, preds = load_scenario(name)
t    = np.arange(len(df))
pss  = pss_to_mb(df["pss"].values)

fig = plt.figure(figsize=(14, 12))
gs  = GridSpec(5, 1, figure=fig, hspace=0.55)
fig.suptitle("Fig 2 – mem_spike: PSS Time-Series + Detector Outputs",
             fontsize=14, fontweight="bold")

# Top panel: raw PSS
ax0 = fig.add_subplot(gs[0])
ax0.plot(t, pss, color=PALETTE["series"], lw=1.2)
shade_spans(ax0, labels, PALETTE["truth"], alpha=0.3, label="Ground truth")
ax0.set_ylabel("PSS (MB)", fontsize=9)
ax0.set_title("Raw PSS signal", fontsize=10)
ax0.legend(fontsize=8); ax0.grid(True, ls="--", alpha=0.4)

for i, (key, label, color) in enumerate(zip(METHOD_KEYS, METHOD_LABELS, METHOD_COLORS)):
    ax = fig.add_subplot(gs[i + 1])
    ax.plot(t, pss, color=PALETTE["series"], lw=0.8, alpha=0.6)
    pred = np.array(preds[key])
    shade_spans(ax, pred, color, alpha=0.45, label=f"{label} flagged")
    shade_spans(ax, labels, PALETTE["truth"], alpha=0.15, label="Ground truth")
    # Metrics
    from sklearn.metrics import f1_score, precision_score, recall_score
    p  = precision_score(labels, pred, zero_division=0)
    r  = recall_score(labels, pred, zero_division=0)
    f1 = f1_score(labels, pred, zero_division=0)
    ax.set_title(f"{label}  –  P={p:.2f}  R={r:.2f}  F1={f1:.2f}",
                 fontsize=9)
    ax.set_ylabel("PSS (MB)", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, ls="--", alpha=0.3)
    if i == len(METHOD_KEYS) - 1:
        ax.set_xlabel("Wall-clock time (s)", fontsize=9)

plt.savefig(PLOTS_DIR / "fig2_mem_spike.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig2_mem_spike.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 – thread_surge: nthreads trace + all four detectors
# ─────────────────────────────────────────────────────────────────────────────

name = "thread_surge"
df, labels, preds = load_scenario(name)
t       = np.arange(len(df))
threads = df["nthreads"].values.astype(float)

fig = plt.figure(figsize=(14, 12))
gs  = GridSpec(5, 1, figure=fig, hspace=0.55)
fig.suptitle("Fig 3 – thread_surge: nthreads Time-Series + Detector Outputs",
             fontsize=14, fontweight="bold")

ax0 = fig.add_subplot(gs[0])
ax0.plot(t, threads, color="#2ca02c", lw=1.2)
shade_spans(ax0, labels, PALETTE["truth"], alpha=0.3, label="Ground truth")
ax0.set_ylabel("nthreads", fontsize=9)
ax0.set_title("Raw nthreads signal", fontsize=10)
ax0.legend(fontsize=8); ax0.grid(True, ls="--", alpha=0.4)

for i, (key, label, color) in enumerate(zip(METHOD_KEYS, METHOD_LABELS, METHOD_COLORS)):
    ax = fig.add_subplot(gs[i + 1])
    ax.plot(t, threads, color="#2ca02c", lw=0.8, alpha=0.6)
    pred = np.array(preds[key])
    shade_spans(ax, pred, color, alpha=0.45, label=f"{label} flagged")
    shade_spans(ax, labels, PALETTE["truth"], alpha=0.15, label="Ground truth")
    from sklearn.metrics import f1_score, precision_score, recall_score
    p  = precision_score(labels, pred, zero_division=0)
    r  = recall_score(labels, pred, zero_division=0)
    f1 = f1_score(labels, pred, zero_division=0)
    ax.set_title(f"{label}  –  P={p:.2f}  R={r:.2f}  F1={f1:.2f}", fontsize=9)
    ax.set_ylabel("nthreads", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, ls="--", alpha=0.3)
    if i == len(METHOD_KEYS) - 1:
        ax.set_xlabel("Wall-clock time (s)", fontsize=9)

plt.savefig(PLOTS_DIR / "fig3_thread_surge.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig3_thread_surge.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 – combined: dual-panel PSS + nthreads, Isolation Forest overlay
# ─────────────────────────────────────────────────────────────────────────────

name = "combined"
df, labels, preds = load_scenario(name)
t      = np.arange(len(df))
pss    = pss_to_mb(df["pss"].values)
threads= df["nthreads"].values.astype(float)
if_pred= np.array(preds["iforest"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Fig 4 – combined scenario: Isolation Forest (multivariate)",
             fontsize=13, fontweight="bold")

ax1.plot(t, pss, color=PALETTE["series"], lw=1.2, label="PSS")
shade_spans(ax1, if_pred, METHOD_COLORS[2], alpha=0.4, label="IF flagged")
shade_spans(ax1, labels,  PALETTE["truth"],  alpha=0.15, label="Ground truth")
ax1.set_ylabel("PSS (MB)", fontsize=9); ax1.legend(fontsize=8)
ax1.grid(True, ls="--", alpha=0.4)

ax2.plot(t, threads, color="#2ca02c", lw=1.2, label="nthreads")
shade_spans(ax2, if_pred, METHOD_COLORS[2], alpha=0.4, label="IF flagged")
shade_spans(ax2, labels,  PALETTE["truth"],  alpha=0.15, label="Ground truth")
ax2.set_ylabel("nthreads", fontsize=9)
ax2.set_xlabel("Wall-clock time (s)", fontsize=9)
ax2.legend(fontsize=8); ax2.grid(True, ls="--", alpha=0.4)

from sklearn.metrics import f1_score, precision_score, recall_score
p  = precision_score(labels, if_pred, zero_division=0)
r  = recall_score(labels, if_pred, zero_division=0)
f1 = f1_score(labels, if_pred, zero_division=0)
fig.text(0.5, 0.01,
         f"Isolation Forest (multivariate):  P={p:.3f}  R={r:.3f}  F1={f1:.3f}",
         ha="center", fontsize=10, color=METHOD_COLORS[2], fontweight="bold")

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(PLOTS_DIR / "fig4_combined.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig4_combined.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 5 – Metrics bar chart (F1 per method per scenario)
# ─────────────────────────────────────────────────────────────────────────────

with open(RESULTS_DIR / "metrics.json") as f:
    all_results = json.load(f)

scenarios_plot = ["mem_spike", "thread_surge", "combined"]
method_order   = ["Z-score", "IQR fence", "Isolation Forest", "CUSUM"]

# Build matrix: rows = scenarios, cols = methods
matrix = {}
for sc in scenarios_plot:
    row = {}
    for m in all_results[sc]["metrics"]:
        row[m["method"]] = m["f1"]
    matrix[sc] = row

x     = np.arange(len(scenarios_plot))
width = 0.18

fig, ax = plt.subplots(figsize=(11, 6))
for j, (method, color) in enumerate(zip(method_order, METHOD_COLORS)):
    vals = [matrix[sc].get(method, 0) for sc in scenarios_plot]
    bars = ax.bar(x + j * width - 1.5 * width, vals, width,
                  label=method, color=color, alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x); ax.set_xticklabels(scenarios_plot, fontsize=10)
ax.set_ylabel("F1 Score", fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_title("Fig 5 – F1 Score by Detector Method and Scenario", fontsize=12,
             fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, axis="y", ls="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig5_metrics.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig5_metrics.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 6 – CUSUM diagnostic: cumulative sum trace for mem_spike
# ─────────────────────────────────────────────────────────────────────────────

name = "mem_spike"
df, labels, preds = load_scenario(name)
series = df["pss"].values.astype(float)
mu     = series.mean()
sigma  = series.std(ddof=1) + 1e-9
k      = 1.0 * sigma
h      = 5.0 * sigma

S = np.zeros(len(series))
for i in range(1, len(series)):
    S[i] = max(0, S[i-1] + (series[i] - mu) - k)

t = np.arange(len(series))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
fig.suptitle("Fig 6 – CUSUM Diagnostic for mem_spike Scenario",
             fontsize=13, fontweight="bold")

ax1.plot(t, pss_to_mb(series), color=PALETTE["series"], lw=1.2, label="PSS (MB)")
shade_spans(ax1, labels, PALETTE["truth"], alpha=0.3, label="Ground truth")
ax1.set_ylabel("PSS (MB)", fontsize=9); ax1.legend(fontsize=8)
ax1.grid(True, ls="--", alpha=0.4)

ax2.plot(t, S / 1e3, color=METHOD_COLORS[3], lw=1.2, label="CUSUM statistic S(t)")
ax2.axhline(h / 1e3, color="red", ls="--", lw=1.2,
            label=f"Decision threshold h={h/1e3:.1f}k")
shade_spans(ax2, np.array(preds["cusum"]), METHOD_COLORS[3], alpha=0.3, label="CUSUM alarm")
shade_spans(ax2, labels, PALETTE["truth"], alpha=0.15, label="Ground truth")
ax2.set_ylabel("S(t) (×10³ kB)", fontsize=9)
ax2.set_xlabel("Wall-clock time (s)", fontsize=9)
ax2.legend(fontsize=8); ax2.grid(True, ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig6_cusum_diagnostic.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig6_cusum_diagnostic.png")

print("\nAll figures saved to plots/")
