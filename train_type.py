r"""
train_type.py - Forehand/backhand siniflandiricisini Match Charting Project
etiketleriyle egitir ve durustce olcer.

1) Her veri seti icin tahmin edilen vuruslar MCP referansiyla (eval_mcp ile ayni,
   zaman tutarli yontemle) hizalanir; eslesen her FH/BH vurusunun GERCEK etiketi alinir.
2) Ozellik: vurus aninin -0.5 ... +0.4 sn civarinda omuz-dirsek-bilek hareketi
   (type_features.py). Uzak oyuncu / solak icin aynalanmis.
3) Olcum: ralliye gore gruplu 5 katli capraz dogrulama (model, test edildigi
   rallileri egitimde hic gormez). Kural tabanli yontemle ayni orneklerde kiyas.
4) --test ile verilen mac egitimde hic kullanilmaz: maclar arasi genelleme testi.

Kullanim:
  python train_type.py --data outputs\shots\match_shots.csv outputs\shots\match_pose.npz data\mcp_reference.csv 1
       [--data ... baska mac ...] [--test women_shots.csv women_pose.npz data\mcp_women.csv 1]
Cikti: weights\type_clf.pkl  (shots_2p.py --type-model ile kullanilir)
"""
import argparse
import csv
import os
import pickle
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval_mcp import align_segments, align_shots, load_reference
from type_features import shot_features

LAB = {"forehand": 0, "backhand": 1}


def collect(shots_csv, pose_npz, ref_csv, first_point, tag):
    rows = defaultdict(list)
    for r in csv.DictReader(open(shots_csv)):
        rows[int(r["rally"])].append(r)
    rallies = [rows[k] for k in sorted(rows)]
    D = [[(r["player"], r["type"], float(r["time"])) for r in ral] for ral in rallies]
    keys, R = load_reference(ref_csv)
    lo = next(i for i, k in enumerate(keys) if k[0] >= first_point)
    keys, R = keys[lo:lo + 2 * len(D) + 6], R[lo:lo + 2 * len(D) + 6]
    pairs, _ = align_segments(D, R, keys)
    P = np.load(pose_npz, allow_pickle=True)
    t, kp, hand = P["t"], P["kp"], P["hand"]
    X, y, rule, groups = [], [], [], []
    for i, j in pairs:
        for a, b in align_shots(D[i], R[j]):
            r, (rp, rt) = rallies[i][a], R[j][b]
            if rt not in LAB or r["type"] == "serve" or r["player"] != rp:
                continue
            pid = int(r["pid"])
            X.append(shot_features(t, kp, pid, float(r["time"]), r["near"] == "1", int(hand[pid])))
            y.append(LAB[rt])
            rule.append(LAB.get(r["type"], 0))
            groups.append(f"{tag}:{i}")
    print(f"  {tag}: {len(y)} etiketli FH/BH vurusu (FH {y.count(0)}, BH {y.count(1)})")
    return np.array(X), np.array(y), np.array(rule), np.array(groups)


def models():
    return {
        "Lojistik regresyon": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
        "MLP (64-32)": make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=0.05,
                                                                     max_iter=3000, random_state=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs=4, action="append", required=True,
                    metavar=("SHOTS", "POSE", "REF", "FIRST"))
    ap.add_argument("--test", nargs=4, default=None, metavar=("SHOTS", "POSE", "REF", "FIRST"))
    ap.add_argument("--out", default=os.path.join("weights", "type_clf.pkl"))
    a = ap.parse_args()

    print("Egitim verisi toplaniyor...")
    parts = [collect(s, p, r, int(f), os.path.basename(s)) for s, p, r, f in a.data]
    X = np.concatenate([q[0] for q in parts])
    y = np.concatenate([q[1] for q in parts])
    rule = np.concatenate([q[2] for q in parts])
    g = np.concatenate([q[3] for q in parts])

    lines = [f"Ornek: {len(y)} (FH {int((y == 0).sum())}, BH {int((y == 1).sum())})",
             f"Kural tabanli (salinim yonu) dogruluk: %{100 * (rule == y).mean():.1f}"]
    k = min(5, len(set(g)))
    best, best_acc = None, -1
    for name, m in models().items():
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(k).split(X, y, g):
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        acc = (pred == y).mean()
        lines.append(f"{name:20s} {k}-katli ralli-gruplu CV dogruluk: %{100 * acc:.1f}")
        if acc > best_acc:
            best, best_acc = name, acc
    final = models()[best].fit(X, y)
    lines.append(f"Secilen model: {best}")

    if a.test:
        Xt, yt, rt, _ = collect(*a.test[:3], int(a.test[3]), "TEST:" + os.path.basename(a.test[0]))
        if len(yt):
            lines.append(f"\nMaclar arasi test ({os.path.basename(a.test[0])}, egitimde hic yok):")
            lines.append(f"  kural tabanli: %{100 * (rt == yt).mean():.1f}   "
                         f"ogrenilmis model: %{100 * (final.predict(Xt) == yt).mean():.1f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump(final, open(a.out, "wb"))
    text = "\n".join(lines)
    print("\n" + text + f"\n\nModel -> {a.out}")
    with open(os.path.join("outputs", "shots", "type_model_report.txt"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
