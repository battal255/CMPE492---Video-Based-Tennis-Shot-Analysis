r"""
mcp_charting.py - Match Charting Project ham verisinden (GitHub CSV) vurus vurus
referans tablo uretir. mcp_reference.py ile ayni cikti bicimi.

Kullanim:
  python mcp_charting.py <match_id> <points_csv> <cikti.csv>
  ornek:
  python mcp_charting.py 20260901-W-US_Open-R128-Coco_Gauff-Zeynep_Sonmez ^
         charting-w-points-2020s.csv data\mcp_women.csv

Ham CSV: github.com/JeffSackmann/tennis_MatchChartingProject
  charting-m-points-2020s.csv (erkekler), charting-w-points-2020s.csv (kadinlar)
Kodlama (ozet): servis 4/5/6 (+ hata: n w d x g e !), vuruslar:
  forehand: f r(slice) v(vole) u(drop) l(lob) h(yarim vole) j(swing vole)
  backhand: b s z y m i k        smas/overhead: o p        diger: t q
"""
import csv
import sys
from collections import Counter

FH, BH, OH = set("frvulhj"), set("bszymik"), set("op")
SHOT = FH | BH | OH | set("tq")
FAULT = set("nwdxge!V")


def parse_rally(code):
    code = code.lstrip("c")                     # let tekrarlari
    shots, cur = [], ""
    for ch in code:
        if ch in SHOT:
            shots.append(cur)
            cur = ch
        else:
            cur += ch
    shots.append(cur)
    serve, rest = shots[0], shots[1:]
    fault = not rest and any(c in FAULT for c in serve) and "*" not in serve and "#" not in serve
    last = shots[-1]
    if fault:
        outcome = "fault"
    elif "*" in last:
        outcome = "ace" if not rest else "winner"
    elif "#" in last:
        outcome = "service winner" if not rest else "forced error"
    elif "@" in last:
        outcome = "unforced error"
    else:
        outcome = ""
    types = ["serve"] + ["forehand" if s[0] in FH else "backhand" if s[0] in BH
                         else "overhead" if s[0] in OH else "unknown" for s in rest]
    return types, fault, outcome


def main():
    mid, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    names = [n.replace("_", " ") for n in mid.split("-")[-2:]]
    rows, point = [], 0
    for r in csv.DictReader(open(src, encoding="utf-8", errors="ignore")):
        if r["match_id"] != mid:
            continue
        point += 1
        server = names[int(r["Svr"]) - 1]
        other = names[2 - int(r["Svr"])]
        segs = [r["1st"]] + ([r["2nd"]] if r["2nd"] else [])
        for seg, code in enumerate(segs, 1):
            types, fault, outcome = parse_rally(code)
            if fault and seg == 2:
                outcome = "double fault"
            for k, typ in enumerate(types):
                rows.append({"point": point, "server": server, "seg": seg, "shot": k + 1,
                             "player": server if k % 2 == 0 else other, "type": typ,
                             "outcome": outcome if k == len(types) - 1 else "",
                             "fault": int(fault and k == 0)})
    if not rows:
        raise SystemExit(f"Bu maç bulunamadi: {mid}")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{point} puan, {len(rows)} vurus -> {out}")
    for n in names:
        c = Counter(x["type"] for x in rows if x["player"] == n)
        print(f"  {n:20s} servis {c['serve']:3d}  forehand {c['forehand']:3d}  "
              f"backhand {c['backhand']:3d}  smas {c['overhead']:2d}")
    first = next(x for x in rows if x["point"] == 1)
    print(f"  Ilk servisi atan: {first['server']}")


if __name__ == "__main__":
    main()
