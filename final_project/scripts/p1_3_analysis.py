"""
Assignment 3 - 3D motion data: problem identification, post-processing, comparison.

Put this file in  scripts/  (next to p1_2_post_processing.py) and run:
    python scripts/p1_3_analysis.py

Input : data/raw_keypoints/*.npz         (output of p1_create_raw_keypoints.py)
Output: data/report_figs/<name>_*.png    (figures for the PPT)
        data/processed/<name>_*.npy/csv  (smoothed / corrected motions, Unity CSV)
        data/report_figs/metrics.csv     (numbers for the PPT table)

Three versions of every motion are compared:
    RAW       : BlazePose world landmarks as extracted
    PROVIDED  : provided method (per-frame ground correction + clamp)
    SMOOTH+G  : [bonus] Savitzky-Golay smoothing + sequence-level ground correction
This file is self-contained: it does NOT import utils.viser_test.
"""
import os
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "report_figs")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

FPS = 24
# BlazePose landmark ids
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32
FEET = [L_FOOT, R_FOOT]

# smoothing parameters (tune these and report the effect!)
SG_WINDOW = 9# frames, must be odd
SG_POLY = 3
CONTACT_THRESH = 0.05  # m: foot counts as "on the ground" below this height


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_raw_keypoints(npz_path):
    """(T, 33, 3) array, same logic as the provided scripts."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    seq = []
    for _, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        pts = g[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if pts.shape == (33, 3):
            seq.append(pts)
    return np.asarray(seq)


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------
def provided_height_correction(raw_seq):
    """The provided method: per-frame ground = lowest foot, then clamp at 0."""
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    seq[:, :, 1] -= ground[:, None]
    n_clamped = int((seq[:, :, 1] < 0).sum())   # joints pushed below ground
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq, n_clamped


def global_height_correction(seq_in):
    """[bonus] One ground level for the WHOLE sequence (robust percentile),
    so jumps / raised feet keep their real height."""
    seq = seq_in.copy()
    foot_min = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    ground = np.percentile(foot_min, 5)          # robust to a few outlier frames
    seq[:, :, 1] -= ground
    return seq


def smooth_savgol(seq, window=SG_WINDOW, poly=SG_POLY):
    """[bonus] Savitzky-Golay filter along time for every joint/axis."""
    T = len(seq)
    w = min(window, T if T % 2 == 1 else T - 1)
    if w <= poly:                                 # too short to filter
        return seq.copy()
    return savgol_filter(seq, window_length=w, polyorder=poly, axis=0)


# ----------------------------------------------------------------------------
# Metrics (numbers you can put on the slide)
# ----------------------------------------------------------------------------
def jitter(seq):
    """Mean magnitude of acceleration (2nd difference) over all joints. Lower = smoother."""
    acc = np.diff(seq, n=2, axis=0)
    return float(np.linalg.norm(acc, axis=2).mean())


def ground_drift(seq):
    """Std of the lowest-foot height over time. For a person standing/walking on flat
    ground this should be small; large values = floating / sinking."""
    return float(np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1]).std())


def foot_sliding(seq):
    """Mean horizontal speed (m/s) of a foot while it is 'on the ground'.
    Needs a ground-referenced sequence (y = height). Lower = less sliding."""
    speeds = []
    for f in FEET:
        h = seq[:, f, 1]
        v = np.linalg.norm(np.diff(seq[:, f][:, [0, 2]], axis=0), axis=1) * FPS
        contact = h[1:] < CONTACT_THRESH
        if contact.any():
            speeds.append(v[contact].mean())
    return float(np.mean(speeds)) if speeds else float("nan")


def hip_height_range(seq):
    """Range (max-min) of mean hip height. Per-frame correction destroys jumps/crouches."""
    hip = seq[:, [L_HIP, R_HIP], 1].mean(axis=1)
    return float(hip.max() - hip.min())


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def t_axis(n):
    return np.arange(n) / FPS


def plot_foot_height(name, raw, prov, glob_):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharex=True)
    for a, (title, s) in zip(ax, [("RAW (hip-centered)", raw),
                                  ("PROVIDED (per-frame)", prov),
                                  ("GLOBAL ground [bonus]", glob_)]):
        a.plot(t_axis(len(s)), s[:, L_FOOT, 1], label="left foot")
        a.plot(t_axis(len(s)), s[:, R_FOOT, 1], label="right foot")
        a.axhline(0, color="k", lw=0.8, ls="--")
        a.set_title(title); a.set_xlabel("time (s)"); a.set_ylabel("foot height y (m)")
    ax[0].legend()
    fig.suptitle(f"Foot height over time - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_1_foot_height.png"), dpi=200)
    plt.close(fig)


def plot_hip_height(name, prov, glob_):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for s, lbl in [(prov, "PROVIDED (per-frame)"), (glob_, "GLOBAL ground [bonus]")]:
        hip = s[:, [L_HIP, R_HIP], 1].mean(axis=1)
        ax.plot(t_axis(len(s)), hip, label=lbl)
    ax.set_xlabel("time (s)"); ax.set_ylabel("hip height (m)")
    ax.set_title(f"Hip height: does the body motion survive? - {name}")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_2_hip_height.png"), dpi=200)
    plt.close(fig)


def plot_smoothing(name, before, after):
    """Right-wrist trajectory before/after smoothing (x, y, z)."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharex=True)
    for i, axis in enumerate("xyz"):
        ax[i].plot(t_axis(len(before)), before[:, R_WRIST, i], alpha=0.6, label="before")
        ax[i].plot(t_axis(len(after)), after[:, R_WRIST, i], lw=2, label="after (Savitzky-Golay)")
        ax[i].set_title(f"right wrist {axis}"); ax[i].set_xlabel("time (s)")
    ax[0].legend()
    fig.suptitle(f"Jitter reduction - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_3_smoothing.png"), dpi=200)
    plt.close(fig)


def plot_metrics(name, m):
    """Bar charts: before vs. after for each metric."""
    keys = ["jitter", "ground_drift", "foot_sliding", "hip_height_range"]
    titles = ["Jitter (mean |accel|)", "Ground drift (std, m)",
              "Foot sliding (m/s)", "Hip height range (m)"]
    cols = ["RAW", "PROVIDED", "SMOOTH+GLOBAL"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, k, t in zip(ax, keys, titles):
        vals = [m[c][k] for c in cols]
        a.bar(range(3), vals, color=["#999", "#4c72b0", "#dd8452"])
        a.set_xticks(range(3)); a.set_xticklabels(["raw", "provided", "smooth+\nglobal"])
        a.set_title(t)
    fig.suptitle(f"Quantitative comparison - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_4_metrics.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def export_unity_csv(motion, path):
    T, N, _ = motion.shape
    rows = [[t, j, *motion[t, j], 1.0] for t in range(T) for j in range(N)]
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]) \
        .to_csv(path, index=False)


# ----------------------------------------------------------------------------
def main():
    paths = sorted(glob(os.path.join(RAW_DIR, "*.npz")))
    print(f"Found {len(paths)} raw keypoint files")
    all_rows = []

    for p in paths:
        name = os.path.basename(p).replace(".npz", "")
        raw = load_raw_keypoints(p)
        if len(raw) < 5:
            print(f"Skip (too short): {name}")
            continue

        prov, n_clamped = provided_height_correction(raw)

        # bonus pipeline: smooth FIRST (on raw), then one global ground level
        smooth = smooth_savgol(raw)
        smooth_glob = global_height_correction(smooth)
        glob_only = global_height_correction(raw)

        # metrics (RAW has no ground reference, so use a global-corrected copy
        # only for the ground-dependent metric foot_sliding)
        m = {
            "RAW": dict(jitter=jitter(raw), ground_drift=ground_drift(raw),
                        foot_sliding=foot_sliding(glob_only),
                        hip_height_range=hip_height_range(raw)),
            "PROVIDED": dict(jitter=jitter(prov), ground_drift=ground_drift(prov),
                             foot_sliding=foot_sliding(prov),
                             hip_height_range=hip_height_range(prov)),
            "SMOOTH+GLOBAL": dict(jitter=jitter(smooth_glob), ground_drift=ground_drift(smooth_glob),
                                  foot_sliding=foot_sliding(smooth_glob),
                                  hip_height_range=hip_height_range(smooth_glob)),
        }
        total = prov.shape[0] * prov.shape[1]
        print(f"\n=== {name} ({len(raw)} frames) ===")
        print(f"joints clamped by provided method: {n_clamped}/{total} "
              f"({100 * n_clamped / total:.1f}%)")
        print(pd.DataFrame(m).T.round(4))

        for k, v in m.items():
            all_rows.append(dict(video=name, version=k, clamped_pct=100 * n_clamped / total
                                 if k == "PROVIDED" else np.nan, **v))

        plot_foot_height(name, raw, prov, glob_only)
        plot_hip_height(name, prov, glob_only)
        plot_smoothing(name, raw, smooth)
        plot_metrics(name, m)

        np.save(os.path.join(PROC_DIR, f"{name}_smooth_global.npy"), smooth_glob)
        export_unity_csv(smooth_glob, os.path.join(PROC_DIR, f"{name}_smooth_global.csv"))

    if all_rows:
        out = os.path.join(FIG_DIR, "metrics.csv")
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"\nMetrics saved: {out}\nFigures saved in: {FIG_DIR}")

    # To watch it in 3D (needs utils/viser_test.py from class):
    #   from utils.viser_test import PoseViser
    #   PoseViser(fps=30).play_sequence(np.load(".../xxx_smooth_global.npy"))


if __name__ == "__main__":
    main()
