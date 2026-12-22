r"""
mcp_reference.py - Tennis Abstract "Point-by-point description" metnini vurus vurus
referans tabloya cevirir (Match Charting Project etiketleri).

Kullanim:  python mcp_reference.py data\mcp_barcelona2024_final.txt
Cikti   :  data\mcp_reference.csv  (point, server, seg, shot, player, type, outcome)
           seg: bir puan icindeki servis denemesi (1. servis hatasi ayri segmenttir,
           cunku videoda ayri, tek vuruslu bir "ralli" olarak gorunur)
"""
import csv
import re
import sys
from collections import Counter


def stroke_type(s):
    s = s.strip().lower()
    if "smash" in s or "overhead" in s:
        return "overhead"
    if s.startswith("forehand"):
        return "forehand"
    if s.startswith("backhand"):
        return "backhand"
    return "unknown"


def parse(path):
    rows, point = [], 0
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5 or "serve" not in parts[4]:
            continue
        server = parts[0].strip()
        desc = re.sub(r"\(\d+-shot rally\)", "", parts[4]).strip()
        point += 1
        attempts = re.split(r"(?=2nd serve)", desc)
        for seg, att in enumerate(attempts, 1):
            items = [x.strip() for x in att.split(";") if x.strip()]
            fault = ", fault" in items[0] or "double fault" in items[0]
            outcome = ""
            m = re.search(r",\s*(winner|forced error|unforced error|ace|service winner|"
                          r"double fault|fault)", items[-1])
            if m:
                outcome = m.group(1)
            if fault and seg == 2:
                outcome = "double fault"
            seq = [("serve", items[0])] + [(stroke_type(x), x) for x in items[1:]]
            players = []
            for k, (typ, _) in enumerate(seq):
                hitter = server if k % 2 == 0 else "OTHER"
                players.append(hitter)
                rows.append({"point": point, "server": server, "seg": seg, "shot": k + 1,
                             "player": hitter, "type": typ,
                             "outcome": outcome if k == len(seq) - 1 else "",
                             "fault": int(fault and k == 0)})
    names = sorted({r["server"] for r in rows})
    for r in rows:
        if r["player"] == "OTHER":
            r["player"] = [n for n in names if n != r["server"]][0]
    return rows


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/mcp_barcelona2024_final.txt"
    rows = parse(src)
    out = "data/mcp_reference.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    pts = max(r["point"] for r in rows)
    print(f"{pts} puan, {len(rows)} vurus -> {out}")
    for n in sorted({r["player"] for r in rows}):
        c = Counter(r["type"] for r in rows if r["player"] == n)
        print(f"  {n:20s} servis {c['serve']:3d}  forehand {c['forehand']:3d}  "
              f"backhand {c['backhand']:3d}  smas {c['overhead']:2d}  (toplam {sum(c.values())})")
    segs = Counter((r["point"], r["seg"]) for r in rows)
    lens = list(segs.values())
    print(f"  Videoda gorulecek ralli/segment sayisi: {len(lens)}  "
          f"(ort. uzunluk {sum(lens) / len(lens):.1f} vurus)")


if __name__ == "__main__":
    main()
