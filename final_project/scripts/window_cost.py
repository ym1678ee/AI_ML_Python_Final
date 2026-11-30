import os
import numpy as np
from p1_3_analysis_v2 import load_raw_keypoints, smooth_savgol, jitter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = load_raw_keypoints(os.path.join(ROOT, "data", "raw_keypoints", "Walk_01.npz"))
j_raw = jitter(raw)

for w in (5, 9, 15):
    s = smooth_savgol(raw, window=w)
    rmse = np.sqrt(((s - raw) ** 2).sum(-1).mean())
    f_raw, f_s = raw[:, [31, 32], 1], s[:, [31, 32], 1]
    keep = (f_s.max(0) - f_s.min(0)) / (f_raw.max(0) - f_raw.min(0))
    print(f"window={w:2d} ({w/24:.2f}s): jitter vs RAW={100*(jitter(s)/j_raw-1):+.0f}%, "
          f"RMSE={rmse*100:.2f} cm, foot swing kept(L, R)={keep.round(3)}")
