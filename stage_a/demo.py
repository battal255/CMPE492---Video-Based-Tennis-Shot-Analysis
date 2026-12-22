r"""
demo.py - Uctan uca demo: videoyu analiz eder, vuruslari tespit edip siniflandirir,
iskelet + etiketlerin basildigi bir video ve ozet istatistikler uretir.

Kullanim:
  python demo.py data\raw\ZwKj5D1RGOo.mp4 --start 10 --dur 1
     --start : baslangic dakikasi   (varsayilan 0)
     --dur   : kac dakika islenecek (varsayilan 1)

Ciktilar (outputs\demo\):
  <video>_demo.mp4     -> iskelet + anlik vurus etiketi + sayaclar
  <video>_events.csv   -> tespit edilen her vurus (zaman, tur, guven)
  <video>_summary.txt  -> vurus dagilimi ve ritim istatistikleri
"""
import argparse
import csv
import os
from collections import Counter

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from extract_pose import AFTER, BEFORE, T, fill_missing, frame_features, pick_player
from train import CNNBiLSTM

WEIGHTS = os.path.join("weights", "shot_classifier.pt")
OUT_DIR = os.path.join("outputs", "demo")
SHOT_THR = 0.7          # vurus sayilmasi icin min. (1 - p_idle)
MIN_SEP = 20            # iki vurus arasi min. kare
SHOW_FOR = 30           # etiket ekranda kac kare kalsin
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
COLORS = {"forehand": (0, 200, 0), "backhand": (255, 140, 0), "serve": (0, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=1.0)
    args = ap.parse_args()

    ckpt = torch.load(WEIGHTS, map_location="cpu")
    labels = list(ckpt["labels"])
    model = CNNBiLSTM(ckpt["n_feat"], len(labels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()
    idle_i = labels.index("idle") if "idle" in labels else None

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Video acilamadi: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(args.start * 60 * fps)
    n = min(int(args.dur * 60 * fps), total - f0)
    print(f"Islenecek: {n} kare ({n / fps:.0f} sn), {args.start} dk'dan itibaren")

    # ---- 1. gecis: her karede pose ----
    pose = YOLO("yolov8n-pose.pt")
    feats = np.zeros((n, 51), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    kps = [None] * n                       # cizim icin piksel keypoint'ler
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for i in tqdm(range(n), desc="pose"):
        good, frame = cap.read()
        if not good:
            n = i
            break
        res = pose(frame, verbose=False)[0]
        j = pick_player(res, H)
        if j is not None:
            feats[i] = frame_features(res, j)
            ok[i] = True
            c = res.keypoints.conf
            kps[i] = (res.keypoints.xy[j].cpu().numpy(),
                      c[j].cpu().numpy() if c is not None else np.ones(17))
    feats, ok, kps = feats[:n], ok[:n], kps[:n]
    if not ok.any():
        raise SystemExit("Hic oyuncu algilanamadi.")
    feats = fill_missing(feats, ok)

    # ---- 2. kayan pencere ile siniflandirma ----
    centers = np.arange(BEFORE, n - AFTER)
    wins = np.stack([feats[c - BEFORE:c + AFTER + 1] for c in centers])
    with torch.no_grad():
        x = torch.tensor((wins - mean) / std, dtype=torch.float32)
        probs = torch.cat([torch.softmax(model(x[i:i + 256]), 1)
                           for i in range(0, len(x), 256)]).numpy()
    shot_score = 1 - probs[:, idle_i] if idle_i is not None else probs.max(1)

    # ---- 3. vurus olaylari: esigi gecen yerel tepeler ----
    events = []
    order = np.argsort(-shot_score)
    taken = np.zeros(len(centers), dtype=bool)
    for k in order:
        if shot_score[k] < SHOT_THR:
            break
        if taken[max(0, k - MIN_SEP):k + MIN_SEP + 1].any():
            continue
        taken[k] = True
        p = probs[k].copy()
        if idle_i is not None:
            p[idle_i] = 0
        cls = int(p.argmax())
        events.append((int(centers[k]), labels[cls], float(probs[k, cls])))
    events.sort()
    print(f"{len(events)} vurus tespit edildi")

    # ---- 4. ciktilar ----
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    with open(os.path.join(OUT_DIR, f"{base}_events.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "shot", "confidence"])
        for f, lab, conf in events:
            wr.writerow([f0 + f, round((f0 + f) / fps, 2), lab, round(conf, 3)])

    cnt = Counter(lab for _, lab, _ in events)
    times = np.array([(f0 + f) / fps for f, _, _ in events])
    gaps = np.diff(times) if len(times) > 1 else np.array([])
    lines = [f"Video: {args.video}  ({args.start} dk + {n / fps:.0f} sn)",
             f"Toplam vurus: {len(events)}"]
    for lab in [l for l in labels if l != "idle"]:
        pct = 100 * cnt[lab] / max(1, len(events))
        lines.append(f"  {lab:9s}: {cnt[lab]:3d}  (%{pct:.0f})")
    if len(gaps):
        lines.append(f"Vuruslar arasi ort. sure: {gaps.mean():.2f} sn (min {gaps.min():.2f}, "
                     f"max {gaps.max():.2f})")
        lines.append(f"Dakikada vurus: {60 * len(events) / (n / fps):.1f}")
    fb = cnt["forehand"] + cnt["backhand"]
    if fb:
        lines.append(f"Forehand/backhand orani: %{100 * cnt['forehand'] / fb:.0f} / "
                     f"%{100 * cnt['backhand'] / fb:.0f}")
    summary = "\n".join(lines)
    with open(os.path.join(OUT_DIR, f"{base}_summary.txt"), "w") as fh:
        fh.write(summary + "\n")
    print("\n" + summary)

    # ---- 5. 2. gecis: etiketli video ----
    out_path = os.path.join(OUT_DIR, f"{base}_demo.mp4")
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    ev_at = {f: (lab, conf) for f, lab, conf in events}
    running = Counter()
    current, until = None, -1
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for i in tqdm(range(n), desc="video"):
        good, frame = cap.read()
        if not good:
            break
        if i in ev_at:
            current, until = ev_at[i], i + SHOW_FOR
            running[ev_at[i][0]] += 1
        if kps[i] is not None:
            xy, cf = kps[i]
            for a, b in SKELETON:
                if cf[a] > 0.3 and cf[b] > 0.3:
                    cv2.line(frame, tuple(map(int, xy[a])), tuple(map(int, xy[b])),
                             (255, 255, 0), 2, cv2.LINE_AA)
            for p, c in zip(xy, cf):
                if c > 0.3:
                    cv2.circle(frame, tuple(map(int, p)), 3, (0, 255, 255), -1, cv2.LINE_AA)
        # sayac paneli
        cv2.rectangle(frame, (10, 10), (300, 40 + 28 * (len(labels) - 1)), (0, 0, 0), -1)
        y = 35
        for lab in [l for l in labels if l != "idle"]:
            cv2.putText(frame, f"{lab}: {running[lab]}", (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, COLORS.get(lab, (255, 255, 255)), 2, cv2.LINE_AA)
            y += 28
        if current and i <= until:
            lab, conf = current
            txt = f"{lab.upper()}  {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            x0 = (W - tw) // 2
            cv2.rectangle(frame, (x0 - 15, 20), (x0 + tw + 15, 35 + th), (0, 0, 0), -1)
            cv2.putText(frame, txt, (x0, 25 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        COLORS.get(lab, (255, 255, 255)), 3, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"\nDemo video -> {out_path}")


if __name__ == "__main__":
    main()
