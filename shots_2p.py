r"""
shots_2p.py - Iki oyuncunun vuruslarini tespit eder: ZAMAN (ses) + KIM (poz + sira) + TUR.

  1) Vurus ani  : raket sesinin keskin "pop"u -> sesteki ani enerji artislari (1-6 kHz).
  2) Kim vurdu  : o anda bilegi en hizli hareket eden oyuncu + rallide vuruslarin
                  sirayla gitmesi kurali (Viterbi). Uzak oyuncunun zayif pozunu
                  sira kurali telafi eder.
  3) Tur        : rallinin ilk vurusu + kol basin ustunde / dip cizgi arkasi -> SERVIS.
                  Diger vuruslarda bileklerin govdeye gore hangi tarafta oldugu ->
                  FOREHAND / BACKHAND (uzak oyuncu kameraya dondugu icin taraf aynalanir,
                  solak oyuncular icin de ters cevrilir).

Kullanim:
  python shots_2p.py outputs\track\match_tracks.npz data\raw\match_audio.m4a --hand1 R --hand2 R
     --hand1/--hand2 : P1 / P2 baskin el (R = sag, L = sol)
     --video         : etiketli kontrol videosu da uret

Ciktilar (outputs\shots\):
  <video>_shots.csv    -> zaman, ralli, vurus no, oyuncu, tur, guven, kort konumu
  <video>_summary.txt  -> oyuncu bazinda vurus dagilimi, ralli istatistikleri
  <video>_shots.mp4    -> (--video ile) iskelet + anlik vurus etiketi
"""
import argparse
import json
import csv
import os
import subprocess
import wave
import warnings
from collections import Counter

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
SR = 16000
HOP = 160                      # 10 ms
WIN = 512
RALLY_GAP = 3.0                # bu kadar sn vurus yoksa ralli biter
MIN_HIT_GAP = 0.9              # iki gercek vurus arasi en az (sekme / yanki sesini eler)
COURT_L = 23.77
TYPES = ["serve", "forehand", "backhand"]


# ---------------------------------------------------------------- ses
def load_audio(path, t0, dur):
    import imageio_ffmpeg
    wav = os.path.splitext(path)[0] + f"_{round(1000*t0)}_{round(1000*dur)}_{os.stat(path).st_mtime_ns}.wav"
    if not os.path.exists(wav):
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t0:.3f}",
               "-t", f"{dur:.3f}", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), wav]
        subprocess.run(cmd, check=True)
    with wave.open(wav) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x


def onsets(x):
    """Spektral aki (1-6 kHz) tepeleri: (zaman_sn, guc) listesi."""
    n = 1 + (len(x) - WIN) // HOP
    if n <= 0:
        return []
    # Keep one frame of overlap so the flux is identical at chunk boundaries.
    flux = np.zeros(n)
    win = np.hanning(WIN)
    for start in range(1, n, 2048):
        end = min(n, start + 2048)
        idx = np.arange(WIN)[None, :] + HOP * np.arange(start-1, end)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, 32:193]
        spec = np.log1p(100 * spec)
        flux[start:end] = np.maximum(0, np.diff(spec, axis=0)).sum(1)
    out = []
    for i in range(15, len(flux) - 15):
        v = flux[i]
        if v < flux[i - 15:i + 16].max():
            continue
        base = np.median(flux[max(0, i - 300):i + 300]) + 1e-6
        if v > 2.8 * base:
            out.append(((i * HOP + WIN / 2) / SR, v / base))
    return out


# ---------------------------------------------------------------- poz
def body_features(kp):
    """Govdeye gore normalize bilek konumu ve hizi (oyuncu basina)."""
    hip = np.nanmean(kp[:, :, [11, 12], :2], axis=2)          # (N,2,2)
    sh = np.nanmean(kp[:, :, [5, 6], :2], axis=2)
    torso = np.linalg.norm(sh - hip, axis=-1)                  # (N,2)
    torso = np.where(torso > 1, torso, np.nan)
    wr = kp[:, :, [9, 10], :2]                                 # (N,2,2,2)
    rel = (wr - hip[:, :, None, :]) / torso[:, :, None, None]
    speed = np.linalg.norm(np.diff(rel, axis=0), axis=-1).max(-1)    # (N-1,2)
    speed = np.vstack([np.zeros((1, 2)), speed])
    head_y = kp[:, :, 0, 1]
    overhead = np.nanmin(wr[..., 1], axis=-1) < head_y          # bilek basin ustunde
    return rel, np.nan_to_num(speed), overhead


def window(t, tc, a, b):
    return np.where((t >= tc + a) & (t <= tc + b))[0]


# ---------------------------------------------------------------- taraf degisimi
MIN_CHANGEOVER_GAP = 150.0     # iki degisim arasinda en az 2 oyun var (~2.5 dk)


def torso_hist(frame, kp):
    pts = kp[[5, 6, 11, 12]]
    if not np.isfinite(pts).all() or (pts[:, 2] < 0.3).sum() > 1:
        return None
    x0, y0 = pts[:, :2].min(0).astype(int)
    x1, y1 = pts[:, :2].max(0).astype(int)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]),
                         None).flatten()


def side_colors(cap, vfps, t, idx, ks):
    """Verilen karelerde yakin/uzak slottaki oyuncunun ortalama forma rengi."""
    hn, hf = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t[i] * vfps)))
        ok, fr = cap.read()
        if not ok:
            continue
        a_, b_ = torso_hist(fr, ks[i, 0]), torso_hist(fr, ks[i, 1])
        if a_ is not None:
            hn.append(a_)
        if b_ is not None:
            hf.append(b_)
    return (np.mean(hn, 0) if hn else None), (np.mean(hf, 0) if hf else None)


def confirm_changeovers(cand, t, active, ks, video):
    """Tenis kurallari + renk kontrolu:
       - aday mola: iki oyuncunun birlikte kortta gorunmedigi >= --changeover sn
       - iki degisim arasi en az ~2.5 dk (arada en az iki oyun oynanir)
       - forma renkleri molanin oncesi/sonrasinda 'taraflar AYNI' diyorsa reddet
         (havlu / uzun tekrar gibi yanlis alarmlar). Renk kararsizsa kural gecerli."""
    cap = cv2.VideoCapture(video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sim = lambda x, y: cv2.compareHist(np.float32(x), np.float32(y), cv2.HISTCMP_CORREL)
    out, last = [], -1e9
    for b in cand:
        if b - last < MIN_CHANGEOVER_GAP:
            print(f"  mola adayi {b:.0f} sn reddedildi (bir oncekine cok yakin)")
            continue
        before = np.where(active & (t < b) & (t >= b - 60))[0][-12:]
        after = np.where(active & (t >= b) & (t < b + 60))[0][:12]
        nb, fb = side_colors(cap, vfps, t, before, ks)
        na, fa = side_colors(cap, vfps, t, after, ks)
        if all(x is not None for x in (nb, fb, na, fa)):
            keep = sim(nb, na) + sim(fb, fa)
            swap = sim(nb, fa) + sim(fb, na)
            if keep > swap + 0.2:
                print(f"  mola adayi {b:.0f} sn reddedildi (renkler: taraflar degismemis)")
                continue
        out.append(b)
        last = b
    cap.release()
    return out


# ---------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks")
    ap.add_argument("audio")
    ap.add_argument("--hand1", default="R")
    ap.add_argument("--hand2", default="R")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--type-model", default=None,
                    help="egitilmis forehand/backhand modeli (train_type.py ciktisi)")
    ap.add_argument("--changeover", type=float, default=None,
                    help="kimlikleri yeniden hesapla: iki oyuncunun birlikte gorunmedigi "
                         "bu kadar sn = taraf degisimi (or. 20)")
    ap.add_argument("--output-dir", default=os.path.join("outputs", "shots"))
    a = ap.parse_args()

    d = np.load(a.tracks, allow_pickle=True)
    t, view, near_id = d["t"], d["view"], d["near_id"]
    kp, foot, names = d["kp"], d["foot"], [str(s) for s in d["names"]]
    fps = float(d["fps"])
    if a.changeover is not None:
        ks = d["kp_slot"] if "kp_slot" in d else kp       # eski dosyalarda P sirasi = slot
        fs = d["foot_slot"] if "foot_slot" in d else foot
        bs = d["box_slot"] if "box_slot" in d else d["box"]
        active = view & np.isfinite(fs[:, 0, 0]) & np.isfinite(fs[:, 1, 0])
        at = t[active]
        cand = [float(at[i + 1]) for i in np.where(np.diff(at) > a.changeover)[0]] if len(at) > 1 else []
        brk = confirm_changeovers(cand, t, active, ks, str(d["video"]))
        near_id = np.zeros(len(t), int)
        for b in brk:
            near_id[t >= b] = 1 - near_id[t >= b]
        rows_ = np.arange(len(t))
        order = np.stack([near_id, 1 - near_id], 1)
        kp = np.stack([ks[rows_, order[:, 0]], ks[rows_, order[:, 1]]], 1)
        foot = np.stack([fs[rows_, order[:, 0]], fs[rows_, order[:, 1]]], 1)
        box_override = np.stack([bs[rows_, order[:, 0]], bs[rows_, order[:, 1]]], 1)
        print(f"Degisim molalari (sn): {[round(b) for b in brk]}")
    else:
        box_override = None
    hand = [1 if a.hand1.upper() == "R" else -1, 1 if a.hand2.upper() == "R" else -1]
    t0, dur = float(t[0]), float(t[-1] - t[0]) + 1.0
    base = os.path.splitext(os.path.basename(str(d["video"])))[0]

    # 1) ses tepeleri
    print("Ses cozuluyor...")
    cands = [(t0 + tt, s) for tt, s in onsets(load_audio(a.audio, t0, dur))]
    rel, speed, overhead = body_features(kp)

    # yalniz kort gorunumu + en az bir oyuncu bilegi hareketli olanlar
    ev = []
    for tc, s in cands:
        w = window(t, tc, -0.25, 0.25)
        if len(w) == 0 or view[w].mean() < 0.5:
            continue
        sp = speed[w].max(0)
        ev.append({"t": tc, "audio": s, "sp": sp})
    if not ev:
        raise SystemExit("Vurus adayi bulunamadi.")
    thr = 0.35 * np.median([e["sp"].max() for e in ev])
    ev = [e for e in ev if e["sp"].max() >= thr]
    # sekme / yanki: 0.6 sn icindeki zayif adayi at
    ev.sort(key=lambda e: -e["audio"] * (e["sp"].max() + 1e-3))
    kept = []
    for e in ev:
        if all(abs(e["t"] - k["t"]) >= MIN_HIT_GAP for k in kept):
            kept.append(e)
    ev = sorted(kept, key=lambda e: e["t"])
    print(f"{len(cands)} ses tepesi -> {len(ev)} vurus adayi")

    # 2) rallilere bol + Viterbi ile kim vurdu
    rallies, cur = [], [ev[0]]
    for e in ev[1:]:
        gap_view = view[window(t, cur[-1]["t"], 0, e["t"] - cur[-1]["t"])]
        if e["t"] - cur[-1]["t"] > RALLY_GAP or (len(gap_view) and gap_view.mean() < 0.6):
            rallies.append(cur)
            cur = []
        cur.append(e)
    rallies.append(cur)

    rows = []
    for r_i, rally in enumerate(rallies):
        em = []
        for e in rally:
            p = (e["sp"] + 0.05) / (e["sp"].sum() + 0.1)
            em.append(np.log(np.clip(p, 0.05, 0.95)))
        # ilk vurus: kolunu kaldiran / dip cizgi arkasindaki oyuncu servis atar
        w = window(t, rally[0]["t"], -0.8, 0.1)
        srv = np.zeros(2)
        for i in range(2):
            srv[i] += 1.5 * overhead[w, i].mean() if len(w) else 0
            y = np.nanmean(foot[w, i, 1]) if len(w) else np.nan
            if np.isfinite(y) and (y < 0.8 or y > COURT_L - 0.8):
                srv[i] += 0.5
        em[0] = em[0] + np.log(np.clip((srv + 0.2) / (srv.sum() + 0.4), 0.05, 0.95))
        T_alt, T_same = np.log(0.9), np.log(0.1)
        cost, back = em[0].copy(), []
        for k in range(1, len(rally)):
            new, bk = np.zeros(2), np.zeros(2, int)
            for s in range(2):
                c = [cost[s2] + (T_same if s2 == s else T_alt) for s2 in range(2)]
                bk[s] = int(np.argmax(c))
                new[s] = max(c) + em[k][s]
            cost, back = new, back + [bk]
        path = [int(np.argmax(cost))]
        for bk in reversed(back):
            path.append(int(bk[path[-1]]))
        path = path[::-1]

        # ayni oyuncuya arka arkaya iki vurus dusduyse zayif olani at (sekme/yanki)
        keep = [0]
        for k in range(1, len(rally)):
            if path[k] == path[keep[-1]]:
                a_, b_ = rally[keep[-1]], rally[k]
                if b_["audio"] * b_["sp"].max() > a_["audio"] * a_["sp"].max() and keep[-1] != 0:
                    keep[-1] = k
                continue
            keep.append(k)
        rally = [rally[k] for k in keep]
        path = [path[k] for k in keep]

        # 3) tur
        for k, (e, pl) in enumerate(zip(rally, path)):
            w = window(t, e["t"], -0.3, 0.05)
            near = (near_id[w] == pl).mean() > 0.5 if len(w) else True
            side = 1 if near else -1                      # uzak oyuncu kameraya donuk
            ov = overhead[w, pl].mean() if len(w) else 0
            # salinim yonu: temastan once -> sonra bileklerin yatay hareketi.
            # Sag elli, arkasi donuk (yakin) oyuncuda forehand saga->sola (dx < 0) gider;
            # kameraya donuk (uzak) oyuncuda ve solaklarda yon tersine doner.
            wb, wa = window(t, e["t"], -0.3, -0.08), window(t, e["t"], 0.0, 0.2)
            xb = np.nanmean(rel[wb, pl, :, 0]) if len(wb) else np.nan
            xa = np.nanmean(rel[wa, pl, :, 0]) if len(wa) else np.nan
            lat = np.nanmean(rel[w, pl, :, 0]) if len(w) else np.nan
            dx = xa - xb
            if k == 0 and (ov > 0.2 or srv[pl] >= 0.5):
                typ, conf = "serve", min(1.0, 0.6 + ov)
            elif np.isfinite(dx) or np.isfinite(lat):
                sc = side * hand[pl] * (-np.nan_to_num(dx) + 0.4 * np.nan_to_num(lat))
                typ = "forehand" if sc > 0 else "backhand"
                conf = float(1 / (1 + np.exp(-4 * abs(sc))))
            else:
                typ, conf = "forehand", 0.5
            fy = np.nanmean(foot[w, pl], axis=0) if len(w) else [np.nan, np.nan]
            rows.append({"time": round(e["t"], 2), "rally": r_i + 1, "shot": k + 1,
                         "player": names[pl], "pid": pl, "type": typ,
                         "conf": round(conf, 2), "court_x": round(float(fy[0]), 2),
                         "court_y": round(float(fy[1]), 2), "near": int(near),
                         "dx": round(float(np.nan_to_num(dx)), 3),
                         "lat": round(float(np.nan_to_num(lat)), 3)})

    # ---- ogrenilmis tur modeli (varsa): servis disindaki vuruslarin FH/BH karari
    os.makedirs(a.output_dir, exist_ok=True)
    if a.type_model:
        import pickle
        from type_features import shot_features
        mdl = pickle.load(open(a.type_model, "rb"))
        for r in rows:
            if r["type"] == "serve":
                continue
            f = shot_features(t, kp, r["pid"], r["time"], bool(r["near"]), hand[r["pid"]])
            p = mdl.predict_proba(f[None])[0]
            r["type"] = ["forehand", "backhand"][int(np.argmax(p))]
            r["conf"] = round(float(p.max()), 2)
        print(f"Ogrenilmis tur modeli kullanildi: {a.type_model}")
    np.savez_compressed(os.path.join(a.output_dir, f"{base}_pose.npz"),
                        t=t, kp=kp, near_id=near_id, hand=np.array(hand), names=np.array(names))

    # ---- ciktilar
    csv_path = os.path.join(a.output_dir, f"{base}_shots.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    lines = [f"Analiz: {t0 / 60:.1f}-{(t0 + dur) / 60:.1f}. dakika", f"Ralli: {len(rallies)}",
             f"Toplam vurus: {len(rows)}"]
    rl = [len(r) for r in rallies]
    lines.append(f"Ralli uzunlugu: ort {np.mean(rl):.1f}, medyan {np.median(rl):.0f}, "
                 f"en uzun {max(rl)}")
    for pl in range(2):
        c = Counter(r["type"] for r in rows if r["pid"] == pl)
        tot = sum(c.values())
        fb = c["forehand"] + c["backhand"]
        lines.append(f"\n{names[pl]}: {tot} vurus  |  servis {c['serve']}, forehand "
                     f"{c['forehand']}, backhand {c['backhand']}"
                     + (f"  |  FH/BH %{100 * c['forehand'] / fb:.0f}/%{100 * c['backhand'] / fb:.0f}"
                        if fb else ""))
    summary = "\n".join(lines)
    with open(os.path.join(a.output_dir, f"{base}_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print("\n" + summary + f"\n\nCSV -> {csv_path}")

    # Reuse the player order selected by confirm_changeovers, not the initial tracking order.
    boxes = d["box"] if box_override is None else box_override
    overlay = {
        "fps": fps,
        "changes": [[round(float(t[i]), 3), int(near_id[i])]
                    for i in range(1, len(t)) if near_id[i] != near_id[i-1]],
        "frames": [[round(float(sec), 3)] +
                   [[int(round(float(v))) for v in box] if view[i] and np.isfinite(box).all() else None
                    for box in boxes[i]] for i, sec in enumerate(t)]
    }
    with open(os.path.join(a.output_dir, base + "_overlay.json"), "w", encoding="utf-8") as fh:
        json.dump(overlay, fh, separators=(",", ":"), allow_nan=False)

    if not a.video:
        return
    # ---- etiketli video (takip kareleri uzerine)
    out = os.path.join(a.output_dir, f"{base}_shots.mp4")
    cap = cv2.VideoCapture(str(d["video"]))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    colors = [(0, 220, 255), (255, 120, 0)]
    box = d["box"] if box_override is None else box_override
    counts = [Counter(), Counter()]
    ri = 0
    for n in range(len(t)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t[n] * vfps)))
        ok, frame = cap.read()
        if not ok:
            break
        while ri < len(rows) and rows[ri]["time"] <= t[n]:
            counts[rows[ri]["pid"]][rows[ri]["type"]] += 1
            ri += 1
        recent = [r for r in rows if 0 <= t[n] - r["time"] < 1.0]
        for i in range(2):
            if view[n] and np.isfinite(box[n, i, 0]):
                x0, y0, x1, y1 = box[n, i].astype(int)
                cv2.rectangle(frame, (x0, y0), (x1, y1), colors[i], 2)
                lab = names[i]
                hit = [r for r in recent if r["pid"] == i]
                if hit:
                    lab += f": {hit[-1]['type'].upper()}"
                cv2.putText(frame, lab, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8 if hit else 0.6, colors[i], 2, cv2.LINE_AA)
        cv2.rectangle(frame, (10, 10), (430, 75), (0, 0, 0), -1)
        for i in range(2):
            c = counts[i]
            cv2.putText(frame, f"{names[i][:12]}  S {c['serve']}  FH {c['forehand']}  "
                        f"BH {c['backhand']}", (20, 35 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, colors[i], 2, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    print(f"Video -> {out}")


if __name__ == "__main__":
    main()
