"""
Assignment 3 - 3D motion data: problem identification, post-processing, comparison (v2).

Put this file in  scripts/  and run:
    python scripts/p1_3_analysis_v2.py

Input : data/raw_keypoints/*.npz
Output: data/report_figs/<name>_*.png, data/report_figs/metrics.csv
        data/processed/<name>_{raw,target,smooth_provided,smooth_calib}.{npy,csv}

Four versions of each motion are compared:
    RAW             : BlazePose world landmarks as extracted (hip-centered, no ground)
    PROVIDED        : provided method (per-frame lowest foot = ground, clamp at 0)
    SMOOTH+PROVIDED : [bonus 1] Savitzky-Golay smoothing, then the provided ground fix
    SMOOTH+CALIB    : [bonus 2] smoothing + foot-bias-calibrated ground (this file's idea)

Problem found in the provided method (walking video):
    The estimated contact height of the left and right foot differs by several cm
    (a constant bias). The provided method uses "the lower foot" as ground every
    frame, so whenever the lower foot switches, the ground level jumps by that bias
    and the whole body jumps with it (a staircase in hip height, extra jitter).
Fix (SMOOTH+CALIB):
    1) estimate each foot's own contact level (low percentile over the sequence)
    2) remove the bias between the two feet before choosing the lower foot
    3) lightly smooth the ground level over time
    The remaining left/right error is split evenly (each foot is off by half the bias).
Self-contained: does NOT import utils.viser_test.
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

# ----------------------------- settings (tune & report) ---------------------
FPS = 24            # your Walk_01 video is 24 fps
SG_WINDOW = 9       # smoothing window (frames, odd). 9 chosen from the 5/9/15 comparison
SG_POLY = 3
CONTACT_PCT = 10    # percentile of a foot's height used as its "contact level"
GROUND_WIN = 9      # smoothing window for the ground level (frames, odd)

# BlazePose landmark ids
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_FOOT, R_FOOT = 31, 32


# ----------------------------------------------------------------------------
# Loading / export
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


def export_unity_csv(motion, path):
    T, N, _ = motion.shape
    rows = [[t, j, *motion[t, j], 1.0] for t in range(T) for j in range(N)]
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]) \
        .to_csv(path, index=False)


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------
def _odd_window(w, n, poly):
    """Largest valid odd window <= w for a signal of length n (or None)."""
    w = min(w, n if n % 2 == 1 else n - 1)
    return w if w > poly else None


def provided_height_correction(raw_seq):
    """The provided method: per-frame ground = lowest foot, then clamp at 0."""
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    seq[:, :, 1] -= ground[:, None]
    n_clamped = int((seq[:, :, 1] < 0).sum())
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq, n_clamped


def smooth_savgol(seq, window=SG_WINDOW, poly=SG_POLY):
    """[bonus 1] Savitzky-Golay along time for every joint/axis."""
    w = _odd_window(window, len(seq), poly)
    if w is None:
        return seq.copy()
    return savgol_filter(seq, window_length=w, polyorder=poly, axis=0)


def calibrated_ground_correction(seq_in, pct=CONTACT_PCT, ground_win=GROUND_WIN):
    """[bonus 2] Ground level from the lower foot AFTER removing the constant
    left/right contact-height bias, then smoothed over time. No clamping, so
    real pelvis motion (crouch / fall) is kept. Returns (seq, info dict)."""
    seq = seq_in.copy()
    yL, yR = seq[:, L_FOOT, 1], seq[:, R_FOOT, 1]
    cL, cR = np.percentile(yL, pct), np.percentile(yR, pct)    # each foot's contact level
    c_mid = 0.5 * (cL + cR)
    ground = np.minimum(yL - cL, yR - cR) + c_mid              # bias-free lower-foot level
    w = _odd_window(ground_win, len(ground), 2)
    if w is not None:
        ground = savgol_filter(ground, window_length=w, polyorder=2)
    seq[:, :, 1] -= ground[:, None]
    return seq, dict(bias_cm=100 * abs(cL - cR))


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def jitter(seq):
    """Mean magnitude of acceleration (2nd difference) over all joints. Lower = smoother."""
    return float(np.linalg.norm(np.diff(seq, n=2, axis=0), axis=2).mean())


def hip_height(seq):
    return seq[:, [L_HIP, R_HIP], 1].mean(axis=1)


def hip_metrics(seq, has_ground):
    """Pelvis height range and largest frame-to-frame jump (cm).
    Meaningless for RAW (hip is the origin, no ground) -> NaN."""
    if not has_ground:
        return float("nan"), float("nan")
    h = hip_height(seq)
    return float(100 * (h.max() - h.min())), float(100 * np.abs(np.diff(h)).max())


def foot_penetration(seq, has_ground):
    """Mean depth (cm) of the lowest foot below the ground, 0 if above. The provided
    method gets 0 by construction because it clamps."""
    if not has_ground:
        return float("nan")
    low = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    return float(100 * np.maximum(0, -low).mean())


def all_metrics(seq, has_ground):
    rng, step = hip_metrics(seq, has_ground)
    return dict(jitter=jitter(seq), hip_range_cm=rng, hip_step_cm=step,
                foot_penetration_cm=foot_penetration(seq, has_ground))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def t_axis(n):
    return np.arange(n) / FPS


def plot_foot_height(name, raw, prov, calib):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharex=True)
    for a, (title, s) in zip(ax, [("RAW (hip-centered)", raw),
                                  ("PROVIDED (per-frame)", prov),
                                  ("SMOOTH+CALIB [bonus]", calib)]):
        a.plot(t_axis(len(s)), s[:, L_FOOT, 1], label="left foot")
        a.plot(t_axis(len(s)), s[:, R_FOOT, 1], label="right foot")
        a.axhline(0, color="k", lw=0.8, ls="--")
        a.set_title(title); a.set_xlabel("time (s)"); a.set_ylabel("foot height y (m)")
    ax[0].legend()
    fig.suptitle(f"Foot height over time - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_1_foot_height.png"), dpi=200)
    plt.close(fig)


def plot_hip_height(name, prov, sprov, calib):
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, lbl in [(prov, "PROVIDED"), (sprov, "SMOOTH+PROVIDED"),
                   (calib, "SMOOTH+CALIB [bonus]")]:
        ax.plot(t_axis(len(s)), 100 * hip_height(s), label=lbl, lw=2 if s is calib else 1.2)
    ax.set_xlabel("time (s)"); ax.set_ylabel("hip height (cm)")
    ax.set_title(f"Hip height after ground correction - {name}")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_2_hip_height.png"), dpi=200)
    plt.close(fig)


def plot_smoothing(name, before, after):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharex=True)
    for i, axis in enumerate("xyz"):
        ax[i].plot(t_axis(len(before)), before[:, R_WRIST, i], alpha=0.6, label="before")
        ax[i].plot(t_axis(len(after)), after[:, R_WRIST, i], lw=2,
                   label=f"after (SG, window {SG_WINDOW})")
        ax[i].set_title(f"right wrist {axis}"); ax[i].set_xlabel("time (s)")
    ax[0].legend()
    fig.suptitle(f"Jitter reduction - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_3_smoothing.png"), dpi=200)
    plt.close(fig)


def plot_metrics(name, m):
    keys = ["jitter", "hip_range_cm", "hip_step_cm", "foot_penetration_cm"]
    titles = ["Jitter (mean |accel|)", "Hip height range (cm)",
              "Max hip jump per frame (cm)", "Foot penetration (cm)"]
    cols = ["RAW", "PROVIDED", "SMOOTH+PROVIDED", "SMOOTH+CALIB"]
    colors = ["#999999", "#4c72b0", "#8172b3", "#dd8452"]
    labels = ["raw", "provided", "smooth+\nprovided", "smooth+\ncalib"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for a, k, t in zip(ax, keys, titles):
        vals = [m[c][k] for c in cols]
        a.bar(range(4), [0 if np.isnan(v) else v for v in vals], color=colors)
        for i, v in enumerate(vals):
            if np.isnan(v):
                a.text(i, 0, "n/a", ha="center", va="bottom", fontsize=8)
        a.set_xticks(range(4)); a.set_xticklabels(labels, fontsize=8)
        a.set_title(t, fontsize=10)
    fig.suptitle(f"Quantitative comparison - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}_4_metrics.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def process(name, raw):
    prov, n_clamped = provided_height_correction(raw)
    smooth = smooth_savgol(raw)
    sprov, _ = provided_height_correction(smooth)
    calib, info = calibrated_ground_correction(smooth)

    m = {
        "RAW": all_metrics(raw, False),
        "PROVIDED": all_metrics(prov, True),
        "SMOOTH+PROVIDED": all_metrics(sprov, True),
        "SMOOTH+CALIB": all_metrics(calib, True),
    }
    total = prov.shape[0] * prov.shape[1]
    print(f"\n=== {name} ({len(raw)} frames, {FPS} fps, SG window {SG_WINDOW}) ===")
    print(f"left/right foot contact-height bias: {info['bias_cm']:.1f} cm")
    print(f"joints clamped by provided method: {n_clamped}/{total} ({100 * n_clamped / total:.1f}%)")
    print(pd.DataFrame(m).T.round(4))

    plot_foot_height(name, raw, prov, calib)
    plot_hip_height(name, prov, sprov, calib)
    plot_smoothing(name, raw, smooth)
    plot_metrics(name, m)

    for tag, s in [("raw", raw), ("target", prov),
                   ("smooth_provided", sprov), ("smooth_calib", calib)]:
        np.save(os.path.join(PROC_DIR, f"{name}_{tag}.npy"), s)
        export_unity_csv(s, os.path.join(PROC_DIR, f"{name}_{tag}.csv"))

    rows = []
    for k, v in m.items():
        rows.append(dict(video=name, version=k, fps=FPS, sg_window=SG_WINDOW,
                         bias_cm=info["bias_cm"] if k == "SMOOTH+CALIB" else np.nan, **v))
    return rows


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
        all_rows += process(name, raw)
    if all_rows:
        out = os.path.join(FIG_DIR, "metrics.csv")
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"\nMetrics saved: {out}\nFigures saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()
