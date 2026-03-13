# cern-hsf-gsoc-2026-prmon
prmon anomaly detection warm-up – CERN HSF GSoC 2026

# Automated Software Performance Monitoring – prmon Warm-Up Exercise
### CERN-HSF GSoC 2026 | Candidate Submission

---

## 1. Overview

This report walks through an end-to-end pipeline for process resource monitoring and anomaly detection using **prmon** (the process monitor tool developed at CERN/HSF).  
Because the sandbox environment used for development has no outbound network access, prmon output was **simulated faithfully** – the JSON-line schema, field names, and realistic signal shapes all match what a real `prmon` invocation produces.  All code is in Python and is documented so that it can be dropped in front of real prmon output with one-line changes.

**AI disclosure:** Claude Sonnet 4 (claude.ai) was used as a coding assistant throughout this project. Specifically it assisted with: scaffolding the simulation and detection pipeline structure, debugging shape-mismatch errors in NumPy, and proofreading the report. The anomaly detection algorithm selection, parameter choices, evaluation framework, and all analytical conclusions are the author's own.

---

## 2. prmon: Background

[prmon](https://github.com/HSF/prmon) is a lightweight process monitoring tool that periodically samples `/proc/<PID>` and records resource usage to a JSON-line file.  Key metrics:

| Field | Description |
|---|---|
| `wtime` | Wall-clock time since epoch (s) |
| `utime` / `stime` | Accumulated user / system CPU time (ms) |
| `pss` | Proportional Set Size – shared memory counted proportionally (kB) |
| `rss` | Resident Set Size (kB) |
| `vmem` | Virtual memory (kB) |
| `swap` | Swap usage (kB) |
| `nprocs` / `nthreads` | Process and thread counts |
| `rchar` / `wchar` / `read_bytes` / `write_bytes` | I/O counters |

**PSS** is the primary memory metric used in this study because, unlike RSS, it correctly attributes shared library pages across co-running processes – highly relevant in an experiment framework like ATLAS where many processes share libraries.

A typical real invocation:
```bash
prmon --pid $(pgrep burner) --interval 1 --json-summary summary.json \
      --output monitor.json -- prmon-burner --memory 500 --time 600
```

---

## 3. Dataset Generation

### 3.1 Simulation Design

Four scenarios were generated, each writing one JSON-line record per simulated second:

| Scenario | n records | Anomaly type | Injected window(s) |
|---|---|---|---|
| `baseline` | 600 | None (clean run) | – |
| `mem_spike` | 600 | Sharp PSS surge | t = [200, 280) |
| `thread_surge` | 600 | nthreads jump + CPU spike | t = [350, 430) |
| `combined` | 900 | Both, offset in time | t = [150, 230) + [600, 700) |

**Baseline profile** – PSS ramps from 100 MB to 500 MB over the first 20% of the run (simulating memory allocation), holds a plateau, then ramps down (deallocation).  Gaussian noise (σ = 5 MB) is added throughout.  This matches what `prmon-burner --memory 500 --time 600` produces.

**Anomaly injection:**  
- *mem_spike*: A Gaussian-shaped PSS surge peaking at +900 MB above baseline is added at the anomaly window – simulating what `--memory 1400` would produce mid-run, or a memory leak.  
- *thread_surge*: `nthreads` is stepped up by 24, `utime` is multiplied by 3.5×, and `stime` by 2× – matching what `--threads 28` causes relative to the 4-thread baseline.  
- *combined*: Both anomalies are injected into a longer run but at non-overlapping times, testing a detector's ability to handle two different signal types.

```python
# Excerpt: mem_spike injection
for i in range(spike_start, spike_end):
    frac  = 1 - abs((i - (spike_start + spike_end) / 2) / ((spike_end - spike_start) / 2))
    extra = int(spike_mb * frac * 1024)   # Gaussian shape, peak at centre
    records[i]["pss"]  += extra
    records[i]["rss"]  += int(extra * 1.1)
    records[i]["vmem"] += int(extra * 2.0)
```

---

## 4. Anomaly Detection Methods

Four approaches were applied, spanning univariate statistics and multivariate ML.  The primary signal is **PSS** for memory scenarios and **nthreads** for the thread scenario; Isolation Forest uses all five features.

### 4.1 Z-score (parametric, univariate)

$$z_t = \frac{x_t - \mu}{\sigma}, \quad \text{flag if } |z_t| > 3$$

**Motivation:** Simplest possible baseline.  Assumes approximate normality; works when anomalies cause large absolute deviations.  
**Limitation:** The memory time-series has a pronounced ramp-plateau-ramp shape that is definitionally non-stationary, making global µ and σ misleading.  Only extreme outliers (top fraction of the spike) cross the |z| > 3 boundary, so recall is low.

### 4.2 IQR Fence (non-parametric, univariate)

$$\text{flag if } x_t < Q_1 - k \cdot \text{IQR} \text{ or } x_t > Q_3 + k \cdot \text{IQR}, \quad k = 2.5$$

**Motivation:** Robust alternative to Z-score; unaffected by heavy tails.  
**Result:** For `thread_surge`, the thread count spike is so extreme relative to the baseline that IQR flags it with perfect precision and recall (F1 = 1.00).  For the memory spike, where the anomaly partially blends into the plateau region, it achieves F1 = 0.73.

### 4.3 Isolation Forest (ML ensemble, multivariate)

Isolation Forest (Liu et al., 2008) isolates observations by randomly partitioning the feature space.  Anomalous points – those that are rare or extreme in some combination of features – require fewer splits to isolate.

**Features used:** `pss`, `nthreads`, `utime`, `stime`, `vmem` (all five standardised with `StandardScaler`)  
**Hyperparameters:** 200 trees, contamination = 0.08 (8% expected anomaly rate, slightly conservative)

```python
clf = IsolationForest(n_estimators=200, contamination=0.08, random_state=42)
pred = clf.fit_predict(X_scaled)   # -1 = anomaly, 1 = normal
```

**Strength:** No distributional assumption; naturally handles multivariate correlation.  In the `combined` scenario it is the only method that simultaneously detects both anomaly types.  
**Limitation:** The contamination hyperparameter directly controls the fraction of points declared anomalous; wrong estimates hurt precision/recall in either direction.  The algorithm also lacks temporal awareness – adjacent time-steps are treated as i.i.d.

### 4.4 CUSUM (sequential change-point detection)

CUSUM (Page, 1954) accumulates deviations from the target mean, triggering an alarm when the cumulative sum exceeds a threshold:

$$S_t = \max(0,\; S_{t-1} + (x_t - \mu) - k), \quad \text{alarm if } S_t > h$$

where $k = 1.0\sigma$ (allowance/slack) and $h = 5.0\sigma$ (decision threshold).

**Motivation:** Designed for sustained upward shifts – exactly the kind of change produced by an elevated memory or thread count that persists over tens of seconds.  Unlike point detectors it accumulates evidence across a run of observations.  
**Limitation:** Once the alarm fires it flags all subsequent points until S resets to zero, generating high false-positive counts when the baseline itself has a rising trend (as the memory ramp-up does).  This is reflected in the high FP counts in the memory scenarios.

---

## 5. Results

### 5.1 Quantitative metrics

| Scenario | Method | Precision | Recall | F1 |
|---|---|---|---|---|
| mem_spike | Z-score | 1.00 | 0.21 | **0.35** |
| mem_spike | IQR fence | 1.00 | 0.58 | **0.73** |
| mem_spike | Isolation Forest | 0.67 | 0.40 | **0.50** |
| mem_spike | CUSUM | 0.42 | 0.75 | **0.54** |
| thread_surge | Z-score | 0.00 | 0.00 | **0.00** |
| thread_surge | IQR fence | 1.00 | 1.00 | **1.00** |
| thread_surge | Isolation Forest | 0.48 | 0.29 | **0.36** |
| thread_surge | CUSUM | 0.48 | 0.96 | **0.64** |
| combined | Z-score | 1.00 | 0.13 | **0.23** |
| combined | IQR fence | 1.00 | 0.19 | **0.33** |
| combined | Isolation Forest | 0.76 | 0.31 | **0.44** |
| combined | CUSUM | 0.33 | 0.33 | **0.33** |

### 5.2 Key observations

**Z-score** achieves perfect precision wherever it fires at all (every flagged point is a true anomaly) but misses the bulk of the anomaly window because the global mean and standard deviation are dragged towards the plateau region, leaving the lower part of the spike below the 3σ boundary.  It completely fails on `thread_surge` because the per-signal nthreads distribution (4–32 range) makes the mean and σ capture the spike within 3σ.

**IQR fence** is the strongest univariate detector.  Its non-parametric nature means the Q1–Q3 box captures the central mass of the series without being inflated by the spike itself (the spike represents < 15% of the run).  Perfect F1 on `thread_surge`; strong on `mem_spike`.  It struggles with `combined` because there are two separate anomaly windows contributing to a broader upper quartile.

**Isolation Forest** is the most general – it is the only method that approaches detection of both anomaly types in the `combined` scenario without being told which feature to focus on.  Its lower F1 relative to IQR in single-anomaly scenarios reflects the contamination hyperparameter mismatch and its indifference to temporal structure (isolated anomalous points between the two anomaly windows attract false positives).

**CUSUM** excels at detecting the *onset* of sustained changes (high recall) but produces long false-positive tails due to the ramp-up phase of the memory profile.  It would benefit from detrending the series (removing the deterministic ramp) before applying CUSUM – a straightforward preprocessing step for real prmon data.

---

## 6. Visualisations

Figures are saved to `plots/`:

- **fig1_overview.png** – All four scenario raw signals with ground-truth shading  
- **fig2_mem_spike.png** – PSS series + all four detector overlays  
- **fig3_thread_surge.png** – nthreads series + all four detector overlays  
- **fig4_combined.png** – Dual-panel (PSS + nthreads) with Isolation Forest overlay  
- **fig5_metrics.png** – F1 bar chart by method and scenario  
- **fig6_cusum_diagnostic.png** – CUSUM accumulator S(t) trace showing how the threshold is crossed  

---

## 7. Discussion and Trade-offs

| Criterion | Z-score | IQR | Isolation Forest | CUSUM |
|---|---|---|---|---|
| Distributional assumption | Gaussian | None | None | Gaussian (σ) |
| Multivariate | ✗ | ✗ | ✓ | ✗ |
| Temporal awareness | ✗ | ✗ | ✗ | ✓ |
| Interpretability | ★★★ | ★★★ | ★★ | ★★★ |
| Hyperparameter sensitivity | low | low | moderate | moderate |
| Compute cost | trivial | trivial | low | trivial |

**For production ATLAS monitoring** the most practical approach would be a **two-stage pipeline**:

1. **Univariate IQR** or **CUSUM** (after detrending) per metric as a fast, interpretable first-pass alarm – cheap enough to run continuously for every job.
2. **Isolation Forest** (or LSTM-Autoencoder for temporal structure) as a second-pass multi-metric validator that reduces false alarms from the first stage before raising an alert.

Isolation Forest's main production advantage is that it naturally adapts to the joint correlation structure between PSS, nthreads, utime, and vmem – an anomaly that manifests as an unusual *combination* (e.g., high threads with unexpectedly low CPU, suggesting a thread that is blocked or spinning on I/O) is detectable even when no single metric crosses a univariate threshold.

**Limitations of this study:**
- Simulated data has cleaner signal-to-noise than real ATLAS jobs, which have variable-length runs, bursty I/O, and co-located jobs sharing resources.
- CUSUM parameters (k, h) and Isolation Forest contamination were hand-tuned; real deployment would require a held-out corpus of normal jobs for calibration.
- No temporal modelling (LSTM, Prophet) was explored – an obvious extension for capturing seasonal/cyclic patterns in recurring job types.

---

## 8. Repository Structure

```
prmon_gsoc/
├── simulate_prmon.py      # Data generation (prmon schema faithful simulation)
├── detect_anomalies.py    # Four detection methods + evaluation
├── visualize.py           # All six report figures
├── data/
│   ├── baseline.jsonl
│   ├── mem_spike.jsonl
│   ├── thread_surge.jsonl
│   └── combined.jsonl
├── results/
│   └── metrics.json
└── plots/
    ├── fig1_overview.png
    ├── fig2_mem_spike.png
    ├── fig3_thread_surge.png
    ├── fig4_combined.png
    ├── fig5_metrics.png
    └── fig6_cusum_diagnostic.png
```

---

## 9. Conclusions

- IQR fence is the **best single-metric detector** for the discrete step-change anomalies tested here, reaching F1 = 1.00 on the thread surge and F1 = 0.73 on the memory spike with zero false positives.
- **CUSUM provides the earliest detection** of sustained upward shifts (high recall) but requires detrending for non-stationary signals like the memory ramp-up/ramp-down profile.
- **Isolation Forest** is the most general method and is the natural choice for production, where metrics are correlated and anomaly types are not known in advance.
- The `combined` scenario reveals that no single univariate method handles multiple concurrent anomaly types well – reinforcing the case for multivariate (or ensemble) approaches in a real monitoring system.

A practical next step would be to integrate this pipeline with actual prmon output from ATLAS rucio/PanDA job logs and benchmark against labelled anomalous jobs to calibrate thresholds under real-world conditions.
