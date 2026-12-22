r"""
track_players.py - Iki oyuncuyu karistirmadan takip eder (yakin + uzak).

Nasil karismaz?
  1) Kort kalibrasyonu: 4 dis kose (cift cizgileri) bir kez tiklanir -> homografi.
     Her kisinin ayak noktasi kort koordinatina (metre) cevrilir. Kortun disinda
     kalan herkes (hakem, top toplayicilar, cizgi hakemleri, seyirci) elenir.
  2) Uzak oyuncu icin ayri, buyutulmus kirpma: kortun uzak yarisi kirpilip pose
     modeline yuksek cozunurlukte verilir -> uzak oyuncu ~2-3 kat daha net.
  3) Zamansal sureklilik: her yaridaki oyuncu, bir onceki konumuna en yakin ve
     en guvenilir aday olarak secilir.
  4) Forma rengi profili: tekrar/yakin plan sonrasi ve taraf degisiminde kimin
     hangi yarida oldugu renk histogramiyla belirlenir (P1/P2 karismaz).
  5) Yayin kesintileri: kalibrasyon karesine benzemeyen kareler (tekrar, yakin
     plan, reklam) "kort gorunumu degil" diye isaretlenip atlanir.

Kullanim:
  python track_players.py data\raw\match.mp4 --start 0 --dur 5 --p1 "Oyuncu A" --p2 "Oyuncu B"
     --start / --dur : dakika   --fps : saniyede islenecek kare (vars. 10)
  Ilk calistirmada bir pencere acilir: 4 kosesi tiklanir (sira ekranda yazar).

Ciktilar (outputs\track\):
  <video>_tracks.npz   -> t, view, near_id, kp (N,2,17,3), foot (N,2,2), box (N,2,4)
                          indeks 0 = P1 (baslangicta yakin), 1 = P2 (baslangicta uzak)
  <video>_track_preview.mp4 -> kontrol videosu (kutular + isimler + kort)
"""
import argparse
import json
import warnings
import os

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=RuntimeWarning)
COURT_W, COURT_L = 10.97, 23.77            # cift kort, metre
NET_Y = COURT_L / 2
COURT_PTS = np.float32([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]])
CORNER_NAMES = ["UZAK-SOL", "UZAK-SAG", "YAKIN-SAG", "YAKIN-SOL"]
# Oyuncu sayilacak bolge (metre): yan cizgilerden 2.5 m, dip cizgiden 7 m disari
X_MIN, X_MAX = -2.5, COURT_W + 2.5
FAR_Y = (-7.0, NET_Y - 0.3)
NEAR_Y = (NET_Y + 0.3, COURT_L + 7.0)
HOME = {"near": np.array([COURT_W / 2, COURT_L + 1.0]), "far": np.array([COURT_W / 2, -1.0])}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = [(0, 220, 255), (255, 120, 0)]     # P1 sari, P2 mavi


# ---------------------------------------------------------------- kalibrasyon
def calibrate(frame, path):
    pts = []
    disp = frame.copy()

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    win = "Kalibrasyon: 4 dis koseyi sirayla tikla, sonra ENTER (r = sifirla)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        disp = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(disp, p, 6, (0, 0, 255), -1)
            cv2.putText(disp, CORNER_NAMES[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.polylines(disp, [np.int32(pts)], len(pts) == 4, (0, 255, 0), 2)
        msg = (f"Tikla: {CORNER_NAMES[len(pts)]} (cift cizgi kosesi)" if len(pts) < 4
               else "Tamam -> ENTER")
        cv2.putText(disp, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k in (13, 10) and len(pts) == 4:
            break
        if k == 27:
            raise SystemExit("Kalibrasyon iptal.")
    cv2.destroyWindow(win)
    with open(path, "w") as fh:
        json.dump({"corners": pts}, fh)
    print(f"Kalibrasyon kaydedildi -> {path}")
    return np.float32(pts)


# ---------------------------------------------------------------- yardimcilar
def to_court(H, pts):
    p = cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H)
    return p.reshape(-1, 2)


def foot_point(kp, box):
    """Ayak bilekleri guvenilirse ortasi, degilse kutunun alt orta noktasi."""
    ank = kp[[15, 16]]
    good = ank[:, 2] > 0.3
    if good.any():
        return ank[good, :2].mean(0)
    return np.array([(box[0] + box[2]) / 2, box[3]])


def torso_hist(frame, kp):
    """Omuz-kalca kutusundan forma rengi histogrami (HSV)."""
    pts = kp[[5, 6, 11, 12]]
    if (pts[:, 2] < 0.3).sum() > 1:
        return None
    x0, y0 = pts[:, :2].min(0).astype(int)
    x1, y1 = pts[:, :2].max(0).astype(int)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None).flatten()


def detections(model, img, imgsz, offset=(0, 0), conf=0.25):
    res = model(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    out = []
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return out
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    xy = res.keypoints.xy.cpu().numpy()
    kc = res.keypoints.conf
    kc = kc.cpu().numpy() if kc is not None else np.ones(xy.shape[:2])
    ox, oy = offset
    for b, c, k, q in zip(boxes, confs, xy, kc):
        kp = np.concatenate([k + [ox, oy], q[:, None]], axis=1)
        out.append({"box": b + [ox, oy, ox, oy], "conf": float(c), "kp": kp})
    return out


def in_official_zone(foot):
    """File hizasinda yan cizgilerin disi: hakem sandalyesi, file hakemi, top
    toplayicilar. Oyuncular buraya neredeyse hic gitmez."""
    return abs(foot[1] - NET_Y) < 3.0 and (foot[0] < -0.5 or foot[0] > COURT_W + 0.5)


def norm_pose(kp):
    """Eklemleri kalca merkezine gore, govde boyuyla olceklenmis hale getirir."""
    good = kp[:, 2] > 0.3
    if good[[5, 6, 11, 12]].sum() < 3:
        return None
    hip = kp[[11, 12], :2][good[[11, 12]]].mean(0) if good[[11, 12]].any() else kp[[5, 6], :2].mean(0)
    sh = kp[[5, 6], :2][good[[5, 6]]].mean(0) if good[[5, 6]].any() else hip
    torso = max(np.linalg.norm(sh - hip), 1.0)
    out = (kp[:, :2] - hip) / torso
    out[~good] = np.nan
    return out


def pose_dist(a, b):
    if a is None or b is None:
        return 1.0
    d = np.linalg.norm(a - b, axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) >= 5 else 1.0


def pick(cands, H, half, st, frame, fps=10.0):
    """Bir yari icin oyuncuyu secer. Aday, onceki oyuncuyla su acilardan karsilastirilir:
       - konum: hiz tahminiyle ongorulen yere yakinlik + fiziksel hiz siniri
       - eklem yapisi: govdeye gore normalize iskelet bir onceki kareye benziyor mu
         (kosu/yurume sirasinda eklemler kareden kareye az degisir; baska biri farkli durur)
       - boy: kutu yuksekligi ani degismez (top toplayici cocuk / oturan hakem elenir)
       - forma rengi: oyuncunun renk profiline benzerlik"""
    ylo, yhi = FAR_Y if half == "far" else NEAR_Y
    dt = 1.0 / fps
    recent = st["foot"] is not None and st["age"] <= 15
    if recent:
        steps = st["age"] + 1
        pred = st["foot"] + st["vel"] * steps * dt
    best, best_s = None, 0.0
    for d in cands:
        foot = to_court(H, [foot_point(d["kp"], d["box"])])[0]
        if not (X_MIN <= foot[0] <= X_MAX and ylo <= foot[1] <= yhi):
            continue
        if in_official_zone(foot):
            continue
        hgt = d["box"][3] - d["box"][1]
        npose = norm_pose(d["kp"])
        hist = torso_hist(frame, d["kp"])
        if recent:
            dist = np.linalg.norm(foot - pred)
            # oyuncu en fazla ~8 m/sn kosar; tahminden bu kadar uzak aday imkansiz
            if dist > 1.0 + 0.8 * steps:
                continue
            s = d["conf"] * np.exp(-dist / 1.5)
            s *= np.exp(-pose_dist(npose, st["pose"]) / 0.8)
            if st["h"]:
                s *= np.exp(-abs(np.log(max(hgt, 1) / st["h"])) / 0.25)
        else:
            s = d["conf"] * np.exp(-np.linalg.norm(foot - HOME[half]) / 8.0)
            if st["h"]:                                   # uzun aradan sonra boy yine onemli
                s *= np.exp(-abs(np.log(max(hgt, 1) / st["h"])) / 0.4)
        if st["hist"] is not None and hist is not None:
            sim = cv2.compareHist(np.float32(hist), np.float32(st["hist"]), cv2.HISTCMP_CORREL)
            s *= max(0.15, (1 + sim) / 2)
        if s > best_s:
            best, best_s = dict(d, foot=foot, npose=npose, hist=hist, hgt=hgt), s
    return best


def update_state(st, d, fps=10.0):
    if st["foot"] is not None and st["age"] <= 15:
        v = (d["foot"] - st["foot"]) * fps / (st["age"] + 1)
        sp = np.linalg.norm(v)
        if sp > 8:
            v = v * 8 / sp
        st["vel"] = 0.6 * st["vel"] + 0.4 * v
    else:
        st["vel"] = np.zeros(2)
    st["foot"], st["age"] = d["foot"], 0
    if d["npose"] is not None:
        st["pose"] = d["npose"]
    st["h"] = d["hgt"] if not st["h"] else 0.8 * st["h"] + 0.2 * d["hgt"]
    if d["hist"] is not None:
        st["hist"] = d["hist"] if st["hist"] is None else 0.9 * st["hist"] + 0.1 * d["hist"]


# ---------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help="dakika")
    ap.add_argument("--dur", type=float, default=5.0, help="dakika")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--p1", default="P1", help="baslangicta YAKIN oyuncunun adi")
    ap.add_argument("--p2", default="P2", help="baslangicta UZAK oyuncunun adi")
    ap.add_argument("--model", default="yolov8s-pose.pt")
    ap.add_argument("--far-imgsz", type=int, default=1280)
    ap.add_argument("--calib", default=None, help="kalibrasyon json (yoksa tiklatir)")
    ap.add_argument("--calib-time", type=float, default=None, help="kalibrasyon karesi (dk)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--changeover", type=float, default=20.0,
                    help="iki oyuncunun kortta birlikte gorunmedigi bu kadar sn = degisim molasi")
    ap.add_argument("--swap", choices=["rule", "color"], default="rule")
    ap.add_argument("--output-dir", default=os.path.join("outputs", "track"))
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Video acilamadi: {a.video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    base = os.path.splitext(os.path.basename(a.video))[0]
    os.makedirs(a.output_dir, exist_ok=True)

    # --- kalibrasyon
    calib_path = a.calib or os.path.join("data", f"calib_{base}.json")
    ct = a.calib_time if a.calib_time is not None else a.start
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ct * 60 * vfps))
    ok, ref_frame = cap.read()
    if not ok:
        raise SystemExit("Kalibrasyon karesi okunamadi.")
    if os.path.exists(calib_path):
        corners = np.float32(json.load(open(calib_path))["corners"])
        print(f"Kalibrasyon yuklendi: {calib_path}")
    else:
        corners = calibrate(ref_frame, calib_path)
    H = cv2.getPerspectiveTransform(corners, COURT_PTS)
    Hinv = np.linalg.inv(H)

    # uzak yari kirpma bolgesi (goruntu pikseli)
    far_poly = np.float32([[X_MIN, FAR_Y[0]], [X_MAX, FAR_Y[0]],
                           [X_MAX, NET_Y + 1.0], [X_MIN, NET_Y + 1.0]])
    fp = cv2.perspectiveTransform(far_poly.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
    fx0, fy0 = np.clip(fp.min(0), 0, [W - 1, Hh - 1]).astype(int)
    fx1, fy1 = np.clip(fp.max(0), 0, [W, Hh]).astype(int)
    print(f"Uzak oyuncu kirpmasi: x {fx0}-{fx1}, y {fy0}-{fy1}")

    # kort gorunumu testi: kalibrasyondan hesaplanan kort cizgileri gercekten
    # beyaz cizgi uzerine dusuyor mu? (tekrar / yakin plan / reklamda dusmez)
    segs = [((0, 0), (COURT_W, 0)), ((0, COURT_L), (COURT_W, COURT_L)),
            ((0, 0), (0, COURT_L)), ((COURT_W, 0), (COURT_W, COURT_L)),
            ((1.37, 0), (1.37, COURT_L)), ((9.6, 0), (9.6, COURT_L)),
            ((1.37, 5.485), (9.6, 5.485)), ((1.37, 18.285), (9.6, 18.285)),
            ((5.485, 5.485), (5.485, 18.285))]
    mpts = np.concatenate([np.linspace(a, b, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
                           for a, b in segs])
    on_ref = cv2.perspectiveTransform(np.float32(mpts).reshape(-1, 1, 2), Hinv)
    off_ref = cv2.perspectiveTransform(np.float32(mpts + [0.7, 0.7]).reshape(-1, 1, 2), Hinv)

    def frac(g, dil, pts):
        p = np.round(pts.reshape(-1, 2)).astype(int)
        ok_ = (p[:, 0] >= 5) & (p[:, 0] < W - 5) & (p[:, 1] >= 5) & (p[:, 1] < Hh - 5)
        if ok_.sum() < 20:
            return 0.0
        px, py = p[ok_, 0], p[ok_, 1]
        v = dil[py, px]
        vert = (g[py - 4, px] + g[py + 4, px]) / 2
        horz = (g[py, px - 4] + g[py, px + 4]) / 2
        return float(((v - np.minimum(vert, horz)) > 12).mean())

    def line_score(f, M=None):
        g8 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = g8.astype(np.int16)
        dil = cv2.dilate(g8, np.ones((3, 3), np.uint8)).astype(np.int16)
        on, off = on_ref, off_ref
        if M is not None:
            on, off = cv2.perspectiveTransform(on_ref, M), cv2.perspectiveTransform(off_ref, M)
        return frac(g, dil, on) - frac(g, dil, off)

    # kamera hareketi: her kare kalibrasyon karesine ORB ozellikleriyle hizalanir
    # (yayin kamerasi takip ederken hafifce doner/yakinlasir; homografi guncellenir)
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref_kp, ref_des = orb.detectAndCompute(cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY), None)

    def align(f):
        """Kalibrasyon karesinden bu kareye homografi (bulunamazsa None)."""
        kp_, des = orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        if des is None or ref_des is None or len(kp_) < 30:
            return None
        m = bf.match(ref_des, des)
        if len(m) < 20:
            return None
        src = np.float32([ref_kp[x.queryIdx].pt for x in m])
        dst = np.float32([kp_[x.trainIdx].pt for x in m])
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if M is None or inl.sum() < 15:
            return None
        return M

    ref_score = line_score(ref_frame)
    print(f"Kort cizgisi uyumu (kalibrasyon karesi): %{100 * ref_score:.0f}")
    if ref_score < 0.25:
        print("UYARI: kose tiklamalari cizgilere tam oturmamis olabilir. "
              "data\\calib_*.json silip tekrar kalibre etmeyi dusun.")

    model = YOLO(a.model)
    f0 = int(a.start * 60 * vfps)
    f1 = min(total, f0 + int(a.dur * 60 * vfps))
    idxs = sorted(set(int(round(f0 + k * vfps / a.fps))
                      for k in range(int((f1 - f0) / vfps * a.fps))))
    N = len(idxs)
    print(f"{N} kare islenecek ({a.fps:.0f} kare/sn, {a.dur} dk)")

    t = np.zeros(N)
    view = np.zeros(N, bool)
    kp = np.full((N, 2, 17, 3), np.nan, np.float32)     # slot: 0 = yakin, 1 = uzak
    foot = np.full((N, 2, 2), np.nan, np.float32)
    box = np.full((N, 2, 4), np.nan, np.float32)
    hists = [[None, None] for _ in range(N)]
    Ms = np.tile(np.eye(3), (N, 1, 1))
    why = {"hizalama": 0, "cizgi": 0}
    why_ok = lambda f, M: line_score(f, M) > 0.5 * ref_score
    last_M = None
    last_view_t = -1e9
    state = {h_: {"foot": None, "vel": np.zeros(2), "age": 99, "pose": None, "h": None,
                  "hist": None} for h_ in ("near", "far")}

    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    fi = f0
    for n, target in enumerate(tqdm(idxs, desc="takip")):
        while fi < target:                       # aradaki kareleri hizlica atla
            cap.grab()
            fi += 1
        ok, frame = cap.read()
        fi += 1
        if not ok:
            N = n
            break
        t[n] = target / vfps
        M = align(frame)
        if M is None and last_M is not None and why_ok(frame, last_M):
            M = last_M                     # kamera hemen hemen ayni: son hizalama gecerli
        if M is None:
            why["hizalama"] += 1
        elif not why_ok(frame, M):
            why["cizgi"] += 1
        view[n] = M is not None and why_ok(frame, M)
        if view[n]:
            last_M = M
        if not view[n]:
            state["near"]["age"] += 1
            state["far"]["age"] += 1
            continue
        if t[n] - last_view_t > a.changeover:            # mola sonrasi taraflar degisti:
            for h_ in ("near", "far"):                    # yari bazli profilleri sifirla
                state[h_].update(foot=None, vel=np.zeros(2), age=99, pose=None, h=None,
                                 hist=None)
        last_view_t = t[n]
        Ms[n] = M
        Hc = H @ np.linalg.inv(M)                       # bu kare -> kort (metre)
        cb = cv2.perspectiveTransform(np.float32([[fx0, fy0], [fx1, fy0], [fx1, fy1],
                                                  [fx0, fy1]]).reshape(-1, 1, 2), M).reshape(-1, 2)
        cx0, cy0 = np.clip(cb.min(0), 0, [W - 1, Hh - 1]).astype(int)
        cx1, cy1 = np.clip(cb.max(0), 0, [W, Hh]).astype(int)
        full = detections(model, frame, 640)
        crop = frame[cy0:cy1, cx0:cx1]
        far_c = (detections(model, crop, a.far_imgsz, offset=(cx0, cy0), conf=0.08)
                 if crop.size else [])
        for s, half, cands in ((0, "near", full), (1, "far", far_c)):
            d = pick(cands, Hc, half, state[half], frame, a.fps)
            if d is None:
                state[half]["age"] += 1
                continue
            kp[n, s], foot[n, s], box[n, s] = d["kp"], d["foot"], d["box"]
            hists[n][s] = d["hist"]
            update_state(state[half], d, a.fps)
    cap.release()
    t, view, kp, foot, box, hists = t[:N], view[:N], kp[:N], foot[:N], box[:N], hists[:N]
    Ms = Ms[:N]

    # --- kimlik: oyuncular yalnizca oyun aralarinda (degisim molasi, uzun yayin arasi)
    # taraf degistirir. Mola: kort gorunumunun en az CHANGEOVER sn kesildigi yer.
    # Varsayilan: her molada taraf degisir (tenis kurali: tek sayili oyunlardan sonra);
    # --swap color ile forma rengine gore karar verilir.
    near_id = np.zeros(N, int)
    # aktif kare: kort gorunumu var VE iki oyuncu da kortta bulundu
    active = view & np.isfinite(foot[:, 0, 0]) & np.isfinite(foot[:, 1, 0])
    vt = t[active]
    breaks = []
    if len(vt) > 1:
        gaps = np.diff(vt)
        breaks = [float(vt[i + 1]) for i in np.where(gaps > a.changeover)[0]]
    cur = 0
    seg_start = [t[0]] + breaks
    for k, b0 in enumerate(seg_start):
        b1 = seg_start[k + 1] if k + 1 < len(seg_start) else np.inf
        m = (t >= b0) & (t < b1)
        if k > 0:
            if a.swap == "rule":
                cur = 1 - cur
            else:
                sim = lambda x, y: cv2.compareHist(np.float32(x), np.float32(y),
                                                   cv2.HISTCMP_CORREL)
                idx = np.where(m & view)[0]
                hn = [hists[i][0] for i in idx if hists[i][0] is not None]
                hf = [hists[i][1] for i in idx if hists[i][1] is not None]
                if hn and hf and prof[0] is not None:
                    hn, hf = np.mean(hn, 0), np.mean(hf, 0)
                    keep = sim(hn, prof[cur]) + sim(hf, prof[1 - cur])
                    swap = sim(hn, prof[1 - cur]) + sim(hf, prof[cur])
                    if swap > keep:
                        cur = 1 - cur
        elif a.swap == "color":
            idx = np.where(m & view)[0]
            hn = [hists[i][0] for i in idx if hists[i][0] is not None]
            hf = [hists[i][1] for i in idx if hists[i][1] is not None]
            prof = [np.mean(hn, 0) if hn else None, np.mean(hf, 0) if hf else None]
        near_id[m] = cur
    print(f"Degisim molalari (sn): {[round(b) for b in breaks]}")
    # slotlari kimlige cevir: indeks 0 = P1, 1 = P2
    order = np.stack([near_id, 1 - near_id], 1)            # P1 hangi slotta?
    rows = np.arange(N)
    p_kp = np.stack([kp[rows, order[:, 0]], kp[rows, order[:, 1]]], 1)
    p_foot = np.stack([foot[rows, order[:, 0]], foot[rows, order[:, 1]]], 1)
    p_box = np.stack([box[rows, order[:, 0]], box[rows, order[:, 1]]], 1)

    out = os.path.join(a.output_dir, f"{base}_tracks.npz")
    np.savez_compressed(out, t=t, view=view, near_id=near_id, kp=p_kp, foot=p_foot,
                        box=p_box, names=np.array([a.p1, a.p2]), corners=corners,
                        kp_slot=kp, foot_slot=foot, box_slot=box,
                        fps=a.fps, video=a.video)
    found = np.isfinite(p_foot[..., 0])
    print(f"\nKaydedildi -> {out}")
    print(f"Elenen kareler: hizalanamayan {why['hizalama']}, cizgisi tutmayan {why['cizgi']}")
    print(f"Kort gorunumu: %{100 * view.mean():.0f} kare  |  taraf degisimi: "
          f"{int((np.diff(near_id) != 0).sum())}")
    for i, nm in enumerate([a.p1, a.p2]):
        print(f"  {nm:15s}: kort karelerinin %{100 * found[view, i].mean():.0f}'inde bulundu")

    if a.no_preview:
        return
    # --- kontrol videosu
    prev_path = os.path.join(a.output_dir, f"{base}_track_preview.mp4")
    vw = cv2.VideoWriter(prev_path, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, Hh))
    cap = cv2.VideoCapture(a.video)
    names = [a.p1, a.p2]
    for n in tqdm(range(N), desc="onizleme"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idxs[n])
        ok, frame = cap.read()
        if not ok:
            break
        if view[n]:
            cc = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), Ms[n]).reshape(-1, 2)
            cv2.polylines(frame, [np.int32(cc)], True, (0, 255, 0), 1, cv2.LINE_AA)
            for i in range(2):
                if not np.isfinite(p_box[n, i, 0]):
                    continue
                x0, y0, x1, y1 = p_box[n, i].astype(int)
                cv2.rectangle(frame, (x0, y0), (x1, y1), COLORS[i], 2)
                cv2.putText(frame, names[i], (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, COLORS[i], 2, cv2.LINE_AA)
                k = p_kp[n, i]
                for a_, b_ in SKELETON:
                    if k[a_, 2] > 0.3 and k[b_, 2] > 0.3:
                        cv2.line(frame, tuple(k[a_, :2].astype(int)), tuple(k[b_, :2].astype(int)),
                                 COLORS[i], 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "kort gorunumu degil (atlandi)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        vw.write(frame)
    vw.release()
    print(f"Kontrol videosu -> {prev_path}")


if __name__ == "__main__":
    main()
