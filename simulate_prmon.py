"""
simulate_prmon.py
-----------------
Simulates prmon JSON-line output for three scenarios:
  1. baseline   – normal memory burner run
  2. mem_spike  – elevated PSS (anomaly: memory leak-like surge)
  3. thread_surge – elevated nthreads + CPU (anomaly: runaway threads)

prmon's real output schema (one JSON object per line, written every --interval seconds):
  wtime        wall-clock seconds since epoch
  utime        user CPU time (ms)
  stime        system CPU time (ms)
  rss          Resident Set Size (kB)
  pss          Proportional Set Size (kB)   ← primary memory metric
  vmem         Virtual memory (kB)
  swap         Swap usage (kB)
  rchar        chars read (bytes)
  wchar        chars written (bytes)
  read_bytes   actual storage read (bytes)
  write_bytes  actual storage write (bytes)
  nprocs       number of processes
  nthreads     number of threads
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────

def smooth(arr, w=5):
    """Simple moving-average smoothing to make traces realistic."""
    kernel = np.ones(w) / w
    return np.convolve(arr, kernel, mode="same")

def write_prmon_json(records: list[dict], path: Path):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {len(records)} records → {path}")

# ── scenario generators ───────────────────────────────────────────────────────

def baseline_run(n=600, interval=1, t0=0):
    """
    Normal memory burner: PSS ramps up over ~2 min, plateaus, ramps down.
    Matches what `prmon --pid <pid> -- prmon-burner --memory 500 --time 600`
    would look like.
    """
    records = []
    # PSS profile: ramp-up (20%), plateau (60%), ramp-down (20%)
    r1 = max(1, int(n * 0.20))
    r2 = max(1, n - 2 * r1)
    pss_mb = np.concatenate([
        np.linspace(100, 500, r1),
        np.full(r2, 500),
        np.linspace(500, 100, n - r1 - r2),
    ])
    pss_mb += rng.normal(0, 5, n)          # small noise
    pss_mb = np.clip(pss_mb, 50, None)

    rss_mb = pss_mb * rng.uniform(1.05, 1.15, n)
    vmem_mb = pss_mb * rng.uniform(2.0, 2.5, n)

    utime_base = np.cumsum(rng.uniform(80, 120, n))   # ms per tick
    stime_base = np.cumsum(rng.uniform(5, 15, n))

    for i in range(n):
        records.append({
            "wtime":       t0 + i * interval,
            "utime":       int(utime_base[i]),
            "stime":       int(stime_base[i]),
            "rss":         int(rss_mb[i] * 1024),
            "pss":         int(pss_mb[i] * 1024),
            "vmem":        int(vmem_mb[i] * 1024),
            "swap":        0,
            "rchar":       int(rng.uniform(1e6, 5e6)),
            "wchar":       int(rng.uniform(1e4, 5e4)),
            "read_bytes":  int(rng.uniform(0, 1e5)),
            "write_bytes": int(rng.uniform(0, 1e4)),
            "nprocs":      1,
            "nthreads":    int(rng.integers(4, 8)),
        })
    return records


def mem_spike_run(n=600, interval=1, t0=0,
                  spike_start=200, spike_end=280, spike_mb=900):
    """
    Anomaly type 1 – memory spike.
    Baseline normal memory profile with a sharp PSS surge injected at
    [spike_start, spike_end].  Simulates a burner run with a larger --memory
    argument or a leak-like event.
    """
    records = baseline_run(n, interval, t0)
    for i in range(spike_start, min(spike_end, n)):
        frac = 1 - abs((i - (spike_start + spike_end) / 2) /
                        ((spike_end - spike_start) / 2))
        extra = int(spike_mb * frac * 1024)
        records[i]["pss"]  += extra
        records[i]["rss"]  += int(extra * 1.1)
        records[i]["vmem"] += int(extra * 2.0)
    return records


def thread_surge_run(n=600, interval=1, t0=0,
                     surge_start=350, surge_end=430, extra_threads=24):
    """
    Anomaly type 2 – thread/process surge.
    Simulates a burner run with elevated --threads, causing nthreads to jump
    and CPU time to increase sharply.
    """
    records = baseline_run(n, interval, t0)
    for i in range(surge_start, min(surge_end, n)):
        records[i]["nthreads"] += extra_threads + int(rng.integers(-2, 3))
        # More threads → more CPU
        records[i]["utime"]   = int(records[i]["utime"] * 3.5)
        records[i]["stime"]   = int(records[i]["stime"] * 2.0)
        # Memory also rises slightly with more threads (stack space)
        records[i]["pss"]  += int(extra_threads * 512)
        records[i]["vmem"] += int(extra_threads * 8 * 1024)
    return records


def combined_run(n=900, interval=1, t0=0):
    """
    Anomaly type 3 – combined: both a memory spike and a thread surge in the
    same run, offset in time.  Harder to separate; tests detector robustness.
    """
    records = baseline_run(n, interval, t0)
    # Memory spike
    for i in range(150, 230):
        frac = 1 - abs((i - 190) / 40)
        extra = int(700 * frac * 1024)
        records[i]["pss"]  += extra
        records[i]["rss"]  += int(extra * 1.1)
    # Thread surge
    for i in range(600, 700):
        records[i]["nthreads"] += 32
        records[i]["utime"]    = int(records[i]["utime"] * 4)
        records[i]["stime"]    = int(records[i]["stime"] * 2.5)
        records[i]["pss"]      += int(32 * 512)
    return records


# ── ground-truth labels ───────────────────────────────────────────────────────

def make_labels(n, anomaly_ranges):
    """Return boolean array; True = ground-truth anomaly."""
    labels = np.zeros(n, dtype=bool)
    for (s, e) in anomaly_ranges:
        labels[s:e] = True
    return labels


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating prmon simulation data …")

    scenarios = {
        "baseline":     (baseline_run(600),        []),
        "mem_spike":    (mem_spike_run(600),        [(200, 280)]),
        "thread_surge": (thread_surge_run(600),     [(350, 430)]),
        "combined":     (combined_run(900),         [(150, 230), (600, 700)]),
    }

    meta = {}
    for name, (records, anomaly_ranges) in scenarios.items():
        path = DATA_DIR / f"{name}.jsonl"
        write_prmon_json(records, path)
        labels = make_labels(len(records), anomaly_ranges)
        label_path = DATA_DIR / f"{name}_labels.npy"
        np.save(label_path, labels)
        meta[name] = {
            "n_records": len(records),
            "anomaly_ranges": anomaly_ranges,
            "n_anomalies": int(labels.sum()),
        }

    with open(DATA_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDataset summary:")
    for name, info in meta.items():
        print(f"  {name:15s}  n={info['n_records']:4d}  "
              f"anomalies={info['n_anomalies']:3d}  "
              f"ranges={info['anomaly_ranges']}")
    print("\nDone.")
