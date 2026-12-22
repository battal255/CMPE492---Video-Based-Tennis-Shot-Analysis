r"""
eval_mcp.py - Modelin vurus tahminlerini Match Charting Project referansiyla olcer.

Videodaki zaman bilgisi referansta yok; bu yuzden iki asamali hizalama yapilir:
  1) Ralli hizalama (Smith-Waterman): tespit edilen her ralli, referanstaki puan
     segmentleriyle ilk vurucu (servisci) ve uzunluk benzerligine gore eslestirilir.
     Analiz edilen bolum maçin bir parcasi olabilir; yerel hizalama bunu bulur.
  2) Vurus hizalama (Needleman-Wunsch): eslesen rallilerin icinde vuruslar
     oyuncu + tur benzerligine gore eslestirilir.

Kullanim:
  python eval_mcp.py outputs\shots\match_shots.csv data\mcp_reference.csv
     (oyuncu adlari track_players.py'deki --p1/--p2 ile ayni olmali:
      "Casper Ruud" ve "Stefanos Tsitsipas")
Cikti: ekrana ozet + outputs\shots\<video>_eval.txt
"""
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

TYPES = ["serve", "forehand", "backhand"]
MIN_SEC = 20.0      # iki puanin baslangici arasindaki en kisa sure (sn)


def load_detected(path):
    rallies = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        rallies[int(r["rally"])].append((r["player"], r["type"], float(r["time"])))
    return [rallies[k] for k in sorted(rallies)]


def load_reference(path):
    segs = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        segs[(int(r["point"]), int(r["seg"]))].append((r["player"], r["type"]))
    keys = sorted(segs)
    return keys, [segs[k] for k in keys]


def seg_score(d, r):
    """Iki rallinin benzerligi: icindeki vuruslarin oyuncu+tur eslesmesi."""
    pairs = align_shots(d, r)
    s = sum(1 + (d[a][0] == r[b][0]) + (d[a][1] == r[b][1]) for a, b in pairs)
    return s - 0.7 * (len(d) + len(r) - 2 * len(pairs)) - 2.0


def align_segments(D, R, keys, sec_per_point=40.0, gap_d=-1.5, gap_r=-0.2):
    """Zaman tutarli hizalama. Iki ardisik eslesme arasindaki gercek sure, aradaki
    puan sayisiyla uyumlu olmali (bir puan ~30-45 sn; ayni puanin 2. servisi ~12 sn).
    best[i][j] = D[i] ile R[j] eslestiginde, o ana kadarki en iyi skor."""
    n, m = len(D), len(R)
    S = np.array([[seg_score(D[i], R[j]) for j in range(m)] for i in range(n)])
    best = np.full((n, m), -1e9)
    back = {}
    t_anchor = D[0][0][2] - 5.0                      # analiz baslangici ~ ilk tespit
    p_first = keys[0][0]
    for i in range(n):
        ti = D[i][0][2]
        for j in range(m):
            # baslangic: ilk eslesmenin zamani, --first-point'ten itibaren gecen puanlarla uyumlu
            dp0 = keys[j][0] - p_first
            dt0 = ti - t_anchor
            if dp0 > 0 and dt0 < MIN_SEC * dp0 - 15:
                start = -1e9
            else:
                start = gap_d * i - 4.0 * abs(np.log((dt0 + 5) / (sec_per_point * dp0 + 5)))
            cand = [(start, None)]
            for i2 in range(i):
                tj = D[i2][0][2]
                dt = ti - tj
                for j2 in range(j):
                    if best[i2, j2] < -1e8:
                        continue
                    dp = keys[j][0] - keys[j2][0]
                    # fiziksel sinir: bir puan (servisten sonraki servise) en az ~20 sn surer
                    if dp > 0 and dt < MIN_SEC * dp - 15:
                        continue
                    exp_dt = 12.0 if dp == 0 else sec_per_point * dp
                    tpen = -4.0 * abs(np.log((dt + 5) / (exp_dt + 5)))
                    v = best[i2, j2] + gap_d * (i - i2 - 1) + gap_r * (j - j2 - 1) + tpen
                    cand.append((v, (i2, j2)))
            v, bk = max(cand, key=lambda x: x[0])
            best[i, j] = v + S[i, j]
            back[(i, j)] = bk
    # sondaki eslesmeyen tespitler icin ceza
    final = best + gap_d * (n - 1 - np.arange(n))[:, None]
    i, j = np.unravel_index(np.argmax(final), final.shape)
    pairs = []
    while (i, j) is not None:
        pairs.append((i, j))
        nxt = back[(i, j)]
        if nxt is None:
            break
        i, j = nxt
    pairs = pairs[::-1]
    return pairs, (pairs[0][1], pairs[-1][1] + 1)


def align_shots(d, r):
    n, m = len(d), len(r)
    S = np.zeros((n + 1, m + 1))
    B = np.zeros((n + 1, m + 1), int)
    for i in range(1, n + 1):
        S[i, 0], B[i, 0] = 0, 2
    for j in range(1, m + 1):
        S[0, j], B[0, j] = 0, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = 1 + (d[i - 1][0] == r[j - 1][0]) + (d[i - 1][1] == r[j - 1][1])
            opts = [S[i - 1, j - 1] + sc, S[i - 1, j], S[i, j - 1]]
            k = int(np.argmax(opts))
            B[i, j], S[i, j] = k + 1, opts[k]
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if B[i, j] == 1:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif B[i, j] == 2:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("shots")
    ap.add_argument("ref")
    ap.add_argument("--sec-per-point", type=float, default=40.0,
                    help="iki puan arasi ortalama sure (sn); varsayilan 40")
    ap.add_argument("--first-point", type=int, default=None,
                    help="analizin basladigi referans puan numarasi (or. 1)")
    a = ap.parse_args()
    det_path, ref_path = a.shots, a.ref
    D = load_detected(det_path)
    keys, R = load_reference(ref_path)
    if not D or not keys:
        raise SystemExit("No shots to align.")
    if a.first_point is not None and a.first_point > keys[-1][0]:
        raise SystemExit("First point is outside the chart.")
    if a.first_point is not None:               # aramayi bu puandan sonrasiyla sinirla
        lo = next(i for i, k in enumerate(keys) if k[0] >= a.first_point)
        hi = min(len(keys), lo + 2 * len(D) + 6)
        keys, R = keys[lo:hi], R[lo:hi]
    pairs, (r_lo, r_hi) = align_segments(D, R, keys, a.sec_per_point)
    if not pairs:
        raise SystemExit("Hizalama bulunamadi: oyuncu adlari referansla ayni mi?")
    d_lo, d_hi = 0, len(D)

    ref_shots = sum(len(R[j]) for j in range(r_lo, r_hi))
    det_shots = sum(len(D[i]) for i in range(d_lo, d_hi))
    matched, player_ok, type_ok, both_ok, type_n = 0, 0, 0, 0, 0
    conf = Counter()
    cnt_det, cnt_ref = Counter(), Counter()
    for j in range(r_lo, r_hi):
        for p, t in R[j]:
            cnt_ref[(p, t)] += 1
    for i in range(d_lo, d_hi):
        for p, t, _ in D[i]:
            cnt_det[(p, t)] += 1
    for i, j in pairs:
        for a, b in align_shots(D[i], R[j]):
            (dp, dt, _), (rp, rt) = D[i][a], R[j][b]
            matched += 1
            player_ok += dp == rp
            if rt in TYPES:
                type_n += 1
                type_ok += dt == rt
                both_ok += (dt == rt) and (dp == rp)
                conf[(rt, dt)] += 1

    p0, p1 = keys[r_lo][0], keys[r_hi - 1][0]
    lines = [f"Hizalanan bolum: referans puan {p0}-{p1} "
             f"({r_hi - r_lo} segment), tespit rallisi {d_lo + 1}-{d_hi} ({d_hi - d_lo})",
             f"Eslesen ralli: {len(pairs)}",
             "",
             f"Vurus tespiti : duyarlilik {matched}/{ref_shots} = %{100 * matched / max(1, ref_shots):.1f}"
             f"   kesinlik {matched}/{det_shots} = %{100 * matched / max(1, det_shots):.1f}",
             f"Detection F1  = %{200 * matched / max(1, ref_shots + det_shots):.1f}",
             f"Oyuncu dogru  : {player_ok}/{matched} = %{100 * player_ok / max(1, matched):.1f}",
             f"Tur dogru     : {type_ok}/{type_n} = %{100 * type_ok / max(1, type_n):.1f}"
             f"   (smas haric)",
             f"Oyuncu + tur  : {both_ok}/{type_n} = %{100 * both_ok / max(1, type_n):.1f}",
             "", "Karisiklik matrisi (satir = gercek, sutun = tahmin):",
             "            " + "".join(f"{t:>10s}" for t in TYPES)]
    for rt in TYPES:
        lines.append(f"{rt:>10s}  " + "".join(f"{conf[(rt, dt)]:10d}" for dt in TYPES))
    lines += ["", "Oyuncu bazinda sayilar (tahmin / gercek):"]
    for name in sorted({k[0] for k in cnt_ref}):
        lines.append(f"  {name:20s} " + "  ".join(
            f"{t} {cnt_det[(name, t)]}/{cnt_ref[(name, t)]}" for t in TYPES))
    lines += ["", "Ralli eslesmeleri (tespit -> referans puan.segment, uzunluklar):"]
    for i, j in pairs:
        lines.append(f"  ralli {i + 1:3d} ({len(D[i]):2d} vurus, {D[i][0][2]:7.1f} sn) -> "
                     f"puan {keys[j][0]}.{keys[j][1]} ({len(R[j]):2d} vurus)")
    text = "\n".join(lines)
    print(text)
    out = os.path.splitext(det_path)[0].replace("_shots", "") + "_eval.txt"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
