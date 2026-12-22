r"""
check_video.py - Bir videonun pose cikarimina uygun olup olmadigini test eder.
Kullanim:  python check_video.py data\raw\VIDEO.mp4

Videodan esit aralikli ~40 kare alir, YOLOv8-pose calistirir ve
kameraya yakin oyuncunun ne kadar iyi algilandigini raporlar.
Ornek gorseller outputs\check\ klasorune kaydedilir.
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

N_SAMPLES = 40
N_SAVE = 6
OUT_DIR = os.path.join("outputs", "check")


def main():
    if len(sys.argv) < 2:
        sys.exit("Kullanim: python check_video.py data\\raw\\VIDEO.mp4")
    path = sys.argv[1]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Video acilamadi: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {w}x{h}, {fps:.1f} fps, {total / fps / 60:.1f} dk")

    model = YOLO("yolov8n-pose.pt")
    os.makedirs(OUT_DIR, exist_ok=True)

    step = max(1, total // N_SAMPLES)
    good, heights, confs, checked = 0, [], [], 0

    for k, i in enumerate(range(0, total, step)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        checked += 1
        res = model(frame, verbose=False)[0]

        best, best_area = None, 0
        if res.boxes is not None and len(res.boxes):
            for j, (x1, y1, x2, y2) in enumerate(res.boxes.xyxy.cpu().numpy()):
                cy = (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)
                # yakin oyuncu: goruntunun alt kisminda ve en buyuk kutu
                if cy > 0.35 * h and area > best_area:
                    best, best_area = j, area

        if best is not None:
            x1, y1, x2, y2 = res.boxes.xyxy.cpu().numpy()[best]
            hr = (y2 - y1) / h
            kc = res.keypoints.conf
            mc = float(kc[best].mean()) if kc is not None else 0.0
            heights.append(hr)
            confs.append(mc)
            if mc > 0.5 and hr > 0.15:
                good += 1

        if k < N_SAVE:
            cv2.imwrite(os.path.join(OUT_DIR, f"sample_{k}.jpg"), res.plot())

    cap.release()
    ratio = good / max(1, checked)
    print(f"\nKontrol edilen kare     : {checked}")
    print(f"Oyuncu iyi algilanan    : {good}  (%{100 * ratio:.0f})")
    if heights:
        print(f"Ort. oyuncu boyu / ekran: {np.mean(heights):.2f}")
        print(f"Ort. keypoint guveni    : {np.mean(confs):.2f}")
    print(f"Ornek gorseller         : {OUT_DIR}\\")

    if ratio >= 0.7:
        print("\nSONUC: UYGUN - bu videoyla devam edebilirsin.")
    elif ratio >= 0.4:
        print("\nSONUC: IDARE EDER - kullanilabilir ama daha net bir video daha iyi olur.")
    else:
        print("\nSONUC: UYGUN DEGIL - oyuncu cok kucuk/uzak veya kamera cok degisiyor.")


if __name__ == "__main__":
    main()
