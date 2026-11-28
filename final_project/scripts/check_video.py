import os, sys
from glob import glob
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 경로를 주면 그 영상만, 안 주면 data/raw_videos/ 안의 mp4를 전부 확인
#   python scripts/check_video.py data/raw_videos/Walk_01.mp4
paths = sys.argv[1:] or sorted(glob(os.path.join(ROOT, "data", "raw_videos", "*.mp4")))
if not paths:
    sys.exit("영상이 없습니다: data/raw_videos/ 에 mp4를 넣거나 경로를 인자로 주세요.")

for p in paths:
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        print(f"열 수 없음: {p}")
        continue
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{os.path.basename(p)}: fps={fps:.2f}, frames={n}, size={w}x{h}, length={n/fps:.1f}s")
    cap.release()