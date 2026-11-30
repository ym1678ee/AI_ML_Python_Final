import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "report_figs")
os.makedirs(FIG_DIR, exist_ok=True)

FPS = 24
NOSE = 0
VERSIONS = [("target", "PROVIDED", "#4c72b0", 1.2),
            ("smooth_provided", "SMOOTH+PROVIDED", "#8172b3", 1.2),
            ("smooth_calib", "SMOOTH+CALIB [bonus]", "#dd8452", 2.0)]

fig, ax = plt.subplots(figsize=(8, 2.7))
for tag, label, color, lw in VERSIONS:
    df = pd.read_csv(os.path.join(PROC, f"Walk_01_{tag}.csv"))
    head = df[df.landmark == NOSE].sort_values("frame")["y"].to_numpy() * 100  # cm
    print(f"{tag:16s} head height range={np.ptp(head):.2f} cm, "
          f"max frame-to-frame change={np.abs(np.diff(head)).max():.2f} cm")
    ax.plot(np.arange(len(head)) / FPS, head, label=label, color=color, lw=lw)
ax.set_xlabel("time (s)")
ax.set_ylabel("head height (cm)")
ax.set_title("Head height (nose) after ground correction - Walk_01", pad=22)
ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout()
out = os.path.join(FIG_DIR, "Walk_01_5_head_height.png")
fig.savefig(out, dpi=200)
print("saved:", out)
