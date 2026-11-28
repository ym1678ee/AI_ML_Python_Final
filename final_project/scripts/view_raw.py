import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                              # utils 폴더를 찾기 위해
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from utils.viser_test import PoseViser
from p1_3_analysis_v2 import load_raw_keypoints

raw = load_raw_keypoints(os.path.join(ROOT, "data", "raw_keypoints", "Walk_01.npz"))
print(raw.shape)
PoseViser(fps=24).play_sequence(raw)