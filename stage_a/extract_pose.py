r"""
extract_pose.py - Etiketlenen her vurus icin YOLOv8-pose keypoint dizisi cikarir.
Kullanim:  python extract_pose.py

Girdi : data\annotations\labels.csv  (label_shots.py ciktisi)
        data\raw\<video>               (csv'deki video adlari)
Cikti : data\processed\sequences.npz
        X: (N, T, 51)  -> T kare, her karede 17 keypoint x (x, y, guven)
        y: (N,)        -> sinif indeksi

IDLE ornekleri OTOMATIK uretilir: etiketli vuruslardan en az 2 sn uzak
anlar secilir, bilek hareketi cok yuksek olanlar (etiketlenmemis bir vurus
olabilir) elenir.
"""
import csv
import os
from collections import Counter, defaultdict

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

LABELS = ["forehand", "backhand", "serve", "idle"]
BEFORE, AFTER = 20, 10            # temas anindan 20 kare once, 10 kare sonra
T = BEFORE + AFTER + 1            # 31 kare ~ 1 saniye (30 fps)
MIN_GAP_S = 2.0                   # idle, etiketli vuruslardan en az bu kadar uzak
CAND_FACTOR = 3                   # gereken idle sayisinin 3 kati aday dene
RAW = os.path.join("data", "raw")
CSV_PATH = os.path.join("data", "annotations", "labels.csv")
OUT = os.path.join("data", "processed", "sequences.npz")
WRISTS = (9, 10)
rng = np.random.default_rng(42)


def pick_player(res, h):
    """Kameraya yakin oyuncu: goruntunun alt kisminda olan en buyuk kutu."""
    if res.boxes is None or len(res.boxes) == 0:
        return None
    best, best_area = None, 0.0
    for j, (x1, y1, x2, y2) in enumerate(res.boxes.xyxy.cpu().numpy()):
        if (y1 + y2) / 2 < 0.35 * h:
            continue
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best, best_area = j, area
    return best


def frame_features(res, j):
    """17 keypoint'i kalca merkezine gore kaydirip kutu boyuna bolerek normalize eder."""
    xy = res.keypoints.xy[j].cpu().numpy()                      # (17, 2) piksel
    conf = res.keypoints.conf
    conf = conf[j].cpu().numpy() if conf is not None else np.ones(17)
    x1, y1, x2, y2 = res.boxes.xyxy[j].cpu().numpy()
    scale = max(y2 - y1, 1.0)
    hip = xy[[11, 12]].mean(axis=0)                             # sol/sag kalca ortasi
    xy_n = (xy - hip) / scale
    return np.concatenate([xy_n, conf[:, None]], axis=1).reshape(-1)   # (51,)


def fill_missing(seq, ok):
    """Algilanamayan kareleri en yakin gecerli kareyle doldurur."""
    idx = np.where(ok)[0]
    for t in range(len(seq)):
        if not ok[t]:
            seq[t] = seq[idx[np.argmin(np.abs(idx - t))]]
    return seq


def wrist_motion(seq):
    """Pencere icindeki en hizli bilek hareketi (kareler arasi yer degistirme)."""
    pts = seq.reshape(len(seq), 17, 3)[:, WRISTS, :2]           # (T, 2, 2)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=-1).max())


def extract_window(cap, model, h, center):
    """center karesinin etrafindaki T karelik pencerenin pose dizisi (ya da None)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, center - BEFORE))
    seq = np.zeros((T, 51), dtype=np.float32)
    ok = np.zeros(T, dtype=bool)
    for t in range(T):
        good, frame = cap.read()
        if not good:
            break
        res = model(frame, verbose=False)[0]
        j = pick_player(res, h)
        if j is not None:
            seq[t] = frame_features(res, j)
            ok[t] = True
    if ok.mean() < 0.5:                  # karelerin yarisindan azinda oyuncu varsa at
        return None
    return fill_missing(seq, ok)


def idle_candidates(shot_frames, total, fps, n):
    """Etiketli vuruslardan uzak, rastgele n aday kare."""
    gap = int(MIN_GAP_S * fps)
    shots = np.array(sorted(shot_frames))
    allowed = np.ones(total, dtype=bool)
    allowed[: BEFORE + 1] = False
    allowed[total - AFTER - 1:] = False
    for f in shots:
        allowed[max(0, f - gap): f + gap + 1] = False
    pool = np.where(allowed)[0]
    if len(pool) == 0:
        return []
    picks = rng.choice(pool, size=min(n, len(pool)), replace=False)
    return sorted(int(p) for p in picks)


def main():
    with open(CSV_PATH, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] in LABELS]
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    counts = Counter(r["label"] for r in rows)
    print(f"{len(rows)} etiket, {len(by_video)} video  ->  {dict(counts)}")

    shot_counts = [counts[c] for c in ("forehand", "backhand", "serve") if counts[c] > 0]
    n_idle_needed = max(0, int(np.median(shot_counts)) - counts["idle"]) if shot_counts else 0
    print(f"Otomatik uretilecek idle: {n_idle_needed}")

    model = YOLO("yolov8n-pose.pt")
    X, y, meta, dropped = [], [], [], 0
    shot_motion = []
    idle_pool = []          # (hareket, seq, meta)

    # videolarin uzunluguna gore idle adaylarini paylastir
    lengths = {}
    for vid in by_video:
        cap = cv2.VideoCapture(os.path.join(RAW, vid))
        lengths[vid] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
    total_len = max(1, sum(lengths.values()))

    for vid, items in by_video.items():
        cap = cv2.VideoCapture(os.path.join(RAW, vid))
        if not cap.isOpened():
            print(f"!! video acilamadi, atlaniyor: {vid}")
            continue
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        items.sort(key=lambda r: int(r["frame"]))

        for r in tqdm(items, desc=f"{vid} etiketli"):
            f = int(r["frame"])
            seq = extract_window(cap, model, h, f)
            if seq is None:
                dropped += 1
                continue
            X.append(seq)
            y.append(LABELS.index(r["label"]))
            meta.append(f"{vid}:{f}:{r['label']}")
            if r["label"] != "idle":
                shot_motion.append(wrist_motion(seq))

        n_cand = int(np.ceil(CAND_FACTOR * n_idle_needed * lengths[vid] / total_len))
        if n_cand > 0:
            shot_frames = [int(r["frame"]) for r in items]
            for f in tqdm(idle_candidates(shot_frames, lengths[vid], fps, n_cand),
                          desc=f"{vid} idle aday"):
                seq = extract_window(cap, model, h, f)
                if seq is not None:
                    idle_pool.append((wrist_motion(seq), seq, f"{vid}:{f}:idle-auto"))
        cap.release()

    # idle secimi: bilek hareketi, vuruslarin %25'lik diliminden dusuk olanlar
    if idle_pool and n_idle_needed > 0:
        thr = np.percentile(shot_motion, 25) if shot_motion else np.inf
        calm = sorted([p for p in idle_pool if p[0] < thr], key=lambda p: p[0])
        rng.shuffle(calm)
        chosen = calm[:n_idle_needed]
        for _, seq, m in chosen:
            X.append(seq)
            y.append(LABELS.index("idle"))
            meta.append(m)
        print(f"Idle: {len(idle_pool)} aday, {len(calm)} sakin, {len(chosen)} secildi "
              f"(esik {thr:.3f})")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    X = np.stack(X)
    np.savez_compressed(OUT, X=X, y=np.array(y), labels=np.array(LABELS), meta=np.array(meta))
    print(f"\nKaydedildi -> {OUT}")
    print(f"X shape: {X.shape}   atilan ornek: {dropped}")
    print("Sinif dagilimi:", dict(Counter(LABELS[i] for i in y)))


if __name__ == "__main__":
    main()
