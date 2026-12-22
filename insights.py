"""Descriptive, video-only indicators. Never infer an error from a rally ending."""
import math
from collections import Counter

REVIEW_THRESHOLD = 0.65

def profiles(rows, names):
    lengths = Counter(int(r["rally"]) for r in rows)
    result = []
    for i, name in enumerate(names):
        own = [r for r in rows if r["player"] == name]
        counts = Counter(r["type"] for r in own)
        rallies = {int(r["rally"]) for r in own}
        long = sum(lengths[k] >= 5 for k in rallies)
        ground = [r for r in own if r["type"] in ("forehand", "backhand")]
        distances = []
        for r in ground:
            try:
                y = float(r["court_y"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(y) and -7 <= y <= 30.77:
                distances.append(abs(y - 23.77 / 2))
        deep = sum(d >= 23.77 / 2 for d in distances)
        notes = []
        n = len(ground)
        if n >= 10:
            heavy = max(("forehand", "backhand"), key=lambda k: counts[k])
            other = "backhand" if heavy == "forehand" else "forehand"
            if counts[heavy] >= 0.60*n:
                notes.append(f"{counts[heavy]}/{n} non-serve shots were classified as {heavy}s. "
                             f"Try deep returns to the {other} and check whether the pattern changes.")
            else:
                notes.append(f"Fairly even mix ({counts['forehand']} forehands, {counts['backhand']} backhands). "
                             "Alternate deep returns and compare the replies before choosing a target.")
        if len(distances) >= 8:
            if deep >= .6*len(distances):
                notes.append(f"At or behind the baseline on {deep}/{len(distances)} tracked non-serves. "
                             "After pushing the opponent deep, try a shorter angle.")
            elif deep <= .3*len(distances):
                notes.append(f"Inside the baseline on {len(distances)-deep}/{len(distances)} tracked non-serves. "
                             "Aim deeper to limit early contact.")
        if len(rallies) >= 5:
            notes.append(f"{long}/{len(rallies)} rallies involving this player reached five shots. " +
                         ("Build the point with cross-court depth before changing direction."
                          if long*2 >= len(rallies) else "Prioritise a deep return and prepare for the next ball."))
        if not notes:
            notes.append("Small sample. Review the detected contacts or analyse a longer segment before choosing a tactic.")
        result.append(dict(pid=i,name=name,total=len(own),serve=counts["serve"],forehand=counts["forehand"],
                           backhand=counts["backhand"],review=sum(float(r["conf"]) < REVIEW_THRESHOLD for r in own),
                           rallies=len(rallies),notes=notes))
    return result
