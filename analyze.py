r"""
analyze.py - Karar destek raporu: oyuncu profilleri, ralli yapisi, hata profili
ve kural tabanli taktik oneriler.

Girdi:
  --shots  outputs\shots\<video>_shots.csv   (sistemin video analizinden tahminleri)
  --ref    data\mcp_*.csv                     (istege bagli: mac kaydi; hata profili icin)
  --eval   outputs\shots\<video>_eval.txt     (istege bagli: dogruluk grafigi icin)
Cikti (outputs\analysis\<video>\):
  shot_mix.png, rally_length.png, court_positions.png, error_profile.png,
  accuracy.png, report.html  (tek sayfalik ozet + taktik oneriler)

Kullanim:
  python analyze.py --shots outputs\shots\match_shots.csv --ref data\mcp_reference.csv ^
                    --eval outputs\shots\match_eval.txt
"""
from insights import profiles
from html import escape
import argparse
import csv
import os
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COURT_W, COURT_L = 10.97, 23.77
C_FH, C_BH, C_SV = "#2a9d8f", "#e76f51", "#264653"
PCOL = ["#e9a03b", "#3b7ddd"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def bucket(n):
    return "1-3" if n <= 3 else "4-6" if n <= 6 else "7-9" if n <= 9 else "10+"


# ------------------------------------------------------------------ grafikler
def fig_shot_mix(shots, names, out):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, n in enumerate(names):
        c = Counter(r["type"] for r in shots if r["player"] == n)
        left = 0
        for typ, col in (("serve", C_SV), ("forehand", C_FH), ("backhand", C_BH)):
            ax.barh(i, c[typ], left=left, color=col, label=typ if i == 0 else None)
            if c[typ]:
                ax.text(left + c[typ] / 2, i, str(c[typ]), ha="center", va="center",
                        color="white", fontsize=10, fontweight="bold")
            left += c[typ]
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Detected shots")
    ax.set_title("Shot mix per player (video analysis)")
    ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02))
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def fig_rally_length(shots, ref, out):
    det = Counter(int(r["rally"]) for r in shots)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    longest = max(Counter((r["point"], r["seg"]) for r in ref or []).values(), default=0)
    bins = np.arange(1, max(20, longest, max(det.values(), default=0))+2) - 0.5
    ax.hist(list(det.values()), bins=bins, alpha=0.8, color=C_SV, label="System (video)",
            density=True)
    if ref:
        segs = Counter((r["point"], r["seg"]) for r in ref)
        ax.hist(list(segs.values()), bins=bins, histtype="step", lw=2, color=C_BH,
                label="Match chart (full match)", density=True)
    ax.set_xlabel("Shots per rally")
    ax.set_ylabel("Share of rallies")
    ax.set_title("Rally length distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def draw_half(ax):
    """Kendi yarisina katlanmis kort: file ustte (y=0), dip cizgi altta (y=11.885)."""
    L = COURT_L / 2
    ax.add_patch(plt.Rectangle((0, 0), COURT_W, L, fill=False, lw=1.5, color="0.3"))
    for x in (1.37, COURT_W - 1.37):
        ax.plot([x, x], [0, L], color="0.3", lw=1)
    ax.plot([1.37, COURT_W - 1.37], [6.4, 6.4], color="0.3", lw=1)
    ax.plot([COURT_W / 2, COURT_W / 2], [0, 6.4], color="0.3", lw=1)
    ax.plot([-1, COURT_W + 1], [0, 0], color="0.1", lw=3)
    ax.set_xlim(-2.5, COURT_W + 2.5)
    ax.set_ylim(L + 5, -1)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_positions(shots, names, out):
    fig, axes = plt.subplots(1, len(names), figsize=(7, 4.6))
    for ax, n in zip(np.atleast_1d(axes), names):
        draw_half(ax)
        for typ, col in (("forehand", C_FH), ("backhand", C_BH), ("serve", C_SV)):
            xs, ys = [], []
            for r in shots:
                if r["player"] != n or r["type"] != typ:
                    continue
                try:
                    x, y = float(r["court_x"]), float(r["court_y"])
                except ValueError:
                    continue
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                d = abs(y - COURT_L / 2)                 # fileden uzaklik
                xx = x if y > COURT_L / 2 else COURT_W - x   # uzak oyuncuyu ayni yone cevir
                xs.append(xx)
                ys.append(d)
            ax.scatter(xs, ys, s=18, color=col, alpha=0.75, label=typ)
        ax.set_title(n, fontsize=11)
    np.atleast_1d(axes)[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("Hitting positions (own half, net at top)")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


# ------------------------------------------------------------------ hata profili
def error_profile(ref, names):
    """MCP kaydindan: her oyuncunun vurus turu ve ralli uzunluguna gore hata oranlari."""
    segs = defaultdict(list)
    for r in ref:
        segs[(int(r["point"]), int(r["seg"]))].append(r)
    prof = {n: {"shots": Counter(), "err": Counter(), "ue": Counter(), "win": Counter(),
                "len_pts": Counter(), "len_err": Counter(), "first_in": [0, 0], "df": 0}
            for n in names}
    points = defaultdict(list)
    for (p, s), seq in segs.items():
        points[p].append((s, seq))
    for p, lst in points.items():
        lst.sort()
        server = lst[0][1][0]["player"]
        prof[server]["first_in"][1] += 1
        if lst[0][1][0]["fault"] != "1":
            prof[server]["first_in"][0] += 1
        seq = lst[-1][1]
        last = seq[-1]
        L = bucket(len(seq))
        for n in names:
            prof[n]["len_pts"][L] += 1
        for r in seq:
            if r["type"] in ("forehand", "backhand"):
                prof[r["player"]]["shots"][r["type"]] += 1
        o, who, typ = last["outcome"], last["player"], last["type"]
        if o in ("forced error", "unforced error") and typ in ("forehand", "backhand"):
            prof[who]["err"][typ] += 1
            prof[who]["len_err"][L] += 1
            if o == "unforced error":
                prof[who]["ue"][typ] += 1
        elif o == "winner" and typ in ("forehand", "backhand"):
            prof[who]["win"][typ] += 1
        elif o == "double fault":
            prof[who]["df"] += 1
    return prof


def fig_errors(prof, names, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    w = 0.38
    for i, n in enumerate(names):
        p = prof[n]
        rates = [100 * p["err"][t] / max(1, p["shots"][t]) for t in ("forehand", "backhand")]
        axes[0].bar(np.arange(2) + (i - 0.5) * w, rates, w, color=PCOL[i], label=n)
        for x, v in zip(np.arange(2) + (i - 0.5) * w, rates):
            axes[0].text(x, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)
        Ls = ["1-3", "4-6", "7-9", "10+"]
        lr = [100 * p["len_err"][L] / max(1, p["len_pts"][L]) for L in Ls]
        axes[1].plot(Ls, lr, "o-", color=PCOL[i], label=n, lw=2)
    axes[0].set_xticks(range(2), ["Forehand", "Backhand"])
    axes[0].set_ylabel("Errors per shot (%)")
    axes[0].set_title("Error rate by wing")
    axes[1].set_xlabel("Rally length (shots)")
    axes[1].set_ylabel("Points lost by error (%)")
    axes[1].set_title("Errors vs. rally length")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.3)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def tactics(prof, names):
    """Her oyuncu icin RAKIBINE verilecek kural tabanli taktik oneriler."""
    recs = {}
    for i, n in enumerate(names):
        opp = names[1 - i]
        p = prof[n]
        out = []
        fh = p["err"]["forehand"] / max(1, p["shots"]["forehand"])
        bh = p["err"]["backhand"] / max(1, p["shots"]["backhand"])
        if max(fh, bh) > 0:
            weak, strong = ("backhand", "forehand") if bh > fh else ("forehand", "backhand")
            ratio = max(fh, bh) / max(1e-6, min(fh, bh))
            if ratio > 1.3:
                out.append(f"Target the {weak}: {n} makes errors on {100 * max(fh, bh):.1f}% of "
                           f"{weak}s vs {100 * min(fh, bh):.1f}% of {strong}s ({ratio:.1f}x).")
        Ls = ["1-3", "4-6", "7-9", "10+"]
        lr = {L: p["len_err"][L] / max(1, p["len_pts"][L]) for L in Ls}
        short, long_ = lr["1-3"], max(lr["7-9"], lr["10+"])
        if long_ > 1.3 * short and long_ > 0:
            out.append(f"Extend the rallies: {n}'s error share rises from {100 * short:.0f}% in "
                       f"short rallies to {100 * long_:.0f}% in 7+ shot rallies.")
        elif short > 1.3 * long_ and short > 0:
            out.append(f"Pressure early: {n} errs most in short rallies "
                       f"({100 * short:.0f}% of 1-3 shot points); attack the return / first ball.")
        fi = p["first_in"]
        if fi[1]:
            pct = 100 * fi[0] / fi[1]
            if pct < 65:
                out.append(f"Attack the second serve: {n} lands only {pct:.0f}% of first serves "
                           f"({p['df']} double faults).")
        ue = sum(p["ue"].values())
        if ue:
            top = p["ue"].most_common(1)[0]
            out.append(f"Be patient: {ue} unforced errors by {n}, {top[1]} of them on the {top[0]}.")
        recs[opp] = (n, out or ["No clear weakness found in this sample."])
    return recs


def fig_accuracy(eval_txt, out):
    t = open(eval_txt, encoding="utf-8").read()
    pat = {"Shot detection\nrecall": r"duyarlilik \d+/\d+ = %([\d.]+)",
           "Shot detection\nprecision": r"kesinlik \d+/\d+ = %([\d.]+)",
           "Hitter\n(who hit)": r"Oyuncu dogru\s*: \d+/\d+ = %([\d.]+)",
           "Shot type": r"Tur dogru\s*: \d+/\d+ = %([\d.]+)"}
    vals = {k: float(re.search(v, t).group(1)) for k, v in pat.items() if re.search(v, t)}
    m = re.search(r"serve\s+(\d+)\s+(\d+)\s+(\d+)", t)
    if m:
        a, b, c = map(int, m.groups())
        vals["Serve\nrecognition"] = 100 * a / max(1, a + b + c)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cols = [C_SV, C_SV, PCOL[1], C_BH, C_FH][:len(vals)]
    bars = ax.bar(range(len(vals)), list(vals.values()), color=cols)
    for b_, v in zip(bars, vals.values()):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_xticks(range(len(vals)), list(vals.keys()), fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Accuracy vs. Match Charting Project ground truth")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return vals


# ------------------------------------------------------------------ ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs=2)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--eval", default=None)
    a = ap.parse_args()

    base = os.path.splitext(os.path.basename(a.shots))[0].replace("_shots", "")
    od = os.path.join("outputs", "analysis", base)
    os.makedirs(od, exist_ok=True)
    shots = read_csv(a.shots)
    names = a.players or list(dict.fromkeys(r["player"] for r in shots))
    cards = profiles(shots, names)
    ref = read_csv(a.ref) if a.ref else None

    fig_shot_mix(shots, names, os.path.join(od, "shot_mix.png"))
    fig_rally_length(shots, ref, os.path.join(od, "rally_length.png"))
    fig_positions(shots, names, os.path.join(od, "court_positions.png"))
    imgs = ["shot_mix.png", "rally_length.png", "court_positions.png"]
    acc = None
    if a.eval:
        acc = fig_accuracy(a.eval, os.path.join(od, "accuracy.png"))
        imgs.insert(0, "accuracy.png")
    recs = {}
    if ref:
        rnames = list(dict.fromkeys(r["player"] for r in ref))
        prof = error_profile(ref, rnames)
        fig_errors(prof, rnames, os.path.join(od, "error_profile.png"))
        imgs.append("error_profile.png")
        recs = tactics(prof, rnames)

    rl = Counter(int(r["rally"]) for r in shots)
    lines = [f"# Tennis shot analysis: {base}", "",
             f"Detected rallies: {len(rl)}, shots: {len(shots)}, "
             f"mean rally length: {np.mean(list(rl.values())):.1f}"]
    for n in names:
        c = Counter(r["type"] for r in shots if r["player"] == n)
        lines.append(f"- {n}: serve {c['serve']}, forehand {c['forehand']}, backhand {c['backhand']}")
    lines += ["", "## Video scouting notes (analysed segment)"]
    for card in cards:
        lines += ["Against " + card["name"]] + ["- " + x for x in card["notes"]]
    if recs:
        lines += ["", "## Tactical recommendations"]
        for me, (opp, out) in recs.items():
            lines.append(f"\nPlaying against {opp} (advice for {me}):")
            lines += [f"  - {x}" for x in out]
    text = "\n".join(lines)
    open(os.path.join(od, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)

    html = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Tennis analysis</title>",
            "<style>body{font-family:system-ui;max-width:980px;margin:30px auto;color:#1d2b2a}"
            "img{max-width:100%;border:1px solid #e3e8e6;border-radius:8px;margin:8px 0}"
            "li{margin:4px 0}.box{background:#f2f6f4;padding:14px 18px;border-radius:10px}</style>"
            "</head><body>", f"<h1>Tennis shot analysis: {escape(base)}</h1>",
            "<div class='box'><pre>" + escape("\n".join(lines[2:2 + 1 + len(names)])) + "</pre></div>"]
    html.append("<h2>Video scouting notes</h2><p>Segment estimates only. These patterns do not determine errors or winners.</p>")
    for card in cards:
        html.append("<h3>Against " + escape(card["name"]) + "</h3><ul>" +
                    "".join("<li>" + escape(x) + "</li>" for x in card["notes"]) + "</ul>")
    if recs:
        html.append("<h2>Tactical recommendations from the full MCP chart</h2>")
        for me, (opp, out) in recs.items():
            html.append(f"<h3>Against {escape(opp)}</h3><ul>" + "".join(f"<li>{escape(x)}</li>" for x in out)
                        + "</ul>")
    for im in imgs:
        html.append(f"<img src='{im}'>")
    html.append("</body></html>")
    open(os.path.join(od, "report.html"), "w", encoding="utf-8").write("\n".join(html))
    print(f"\nCiktilar -> {od}\\  (report.html'i tarayicida ac)")


if __name__ == "__main__":
    main()
