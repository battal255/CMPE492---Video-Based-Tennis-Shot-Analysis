"""
type_features.py - Vurus turu siniflandiricisi icin poz ozellikleri (ortak modul).

Vurus anindan 0.5 sn once -> 0.4 sn sonrasina kadar, oyuncunun omuz-dirsek-bilek
eklemlerinin govdeye gore normalize konumlari (10 zaman adimi). Uzak oyuncu ve
solaklar icin x ekseni aynalanir; boylece tum ornekler "arkasi donuk sag elli"
oyuncunun bakis acisina cevrilir.
"""
import numpy as np

JOINTS = [5, 6, 7, 8, 9, 10]          # omuzlar, dirsekler, bilekler
STEPS = np.linspace(-0.5, 0.4, 10)
N_FEAT = len(STEPS) * len(JOINTS) * 2 + len(STEPS)


def shot_features(t, kp, pl, te, near, hand):
    """t: (N,), kp: (N,2,17,3) P sirasinda, pl: oyuncu indeksi, te: vurus zamani,
    near: oyuncu yakinda mi, hand: +1 sag / -1 sol."""
    k = kp[:, pl]
    hip = np.nanmean(k[:, [11, 12], :2], axis=1)
    sh = np.nanmean(k[:, [5, 6], :2], axis=1)
    torso = np.linalg.norm(sh - hip, axis=1)
    torso = np.where(torso > 1, torso, np.nan)
    rel = (k[:, JOINTS, :2] - hip[:, None]) / torso[:, None, None]      # (N,6,2)
    mirror = (1 if near else -1) * hand
    rel[..., 0] *= mirror
    if mirror < 0:                       # sol/sag eklem etiketlerini de degistir
        rel = rel[:, [1, 0, 3, 2, 5, 4]]
    out, miss = [], []
    for s in STEPS:
        tt = te + s
        j = np.searchsorted(t, tt)
        cand = [i for i in (j - 1, j) if 0 <= i < len(t) and abs(t[i] - tt) <= 0.11]
        v = None
        for i in sorted(cand, key=lambda i: abs(t[i] - tt)):
            if np.isfinite(rel[i]).all():
                v = rel[i]
                break
        miss.append(0.0 if v is not None else 1.0)
        out.append(np.zeros((len(JOINTS), 2)) if v is None else np.clip(v, -4, 4))
    return np.concatenate([np.concatenate(out).ravel(), miss]).astype(np.float32)
