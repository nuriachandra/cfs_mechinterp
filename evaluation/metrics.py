"""Benchmark- and method-agnostic scoring of a predicted node set / node scores against a ground-truth node set."""
import numpy as np


def node_auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    """Probability that a random in-circuit player outscores a random other one (ties count half)."""
    pos, neg = scores[positives], scores[~positives]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def confusion(pred: set, gt: set, players) -> dict:
    tp = len(pred & gt); fp = len(pred - gt); fn = len(gt - pred); tn = len(set(players) - pred - gt)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                precision=tp / (tp + fp) if tp + fp else float("nan"),
                recall=tp / (tp + fn) if tp + fn else float("nan"),
                FPR=fp / (fp + tn) if fp + tn else float("nan"),
                accuracy=(tp + tn) / len(players))


# --- Pessimistic ROC for threshold-swept methods (ACDC).
# Verbatim from the InterpBench authors' pessimistic_roc.py
# (origin/cybershiptrooper/new_experiments:interp_utils/circuit_discovery/pessimistic_roc.py). ---
def make_monotonically_increasing(xs, ys):
    for i in range(len(ys)):
        if ys[i] == "N/A":
            ys[i] = 0
        if xs[i] == "N/A":
            xs[i] = 0
    i = np.lexsort((ys, xs))
    xs = np.array(xs, dtype=np.float64)[i]
    ys = np.array(ys, dtype=np.float64)[i]
    to_remove_indices = []
    removed_xs = []
    removed_ys = []
    for i in range(1, len(ys)):
        if ys[i] < ys[i - 1]:
            to_remove_indices.append(i)
            removed_xs.append(xs[i])
            removed_ys.append(ys[i])
    new_xs = []
    new_ys = []
    for i in range(len(ys)):
        if i not in to_remove_indices:
            new_xs.append(xs[i])
            new_ys.append(ys[i])
    assert np.all(np.diff(new_xs) >= 0), "not sorted"
    assert np.all(np.diff(new_ys) >= 0), "not sorted"
    return np.array(new_xs), np.array(new_ys), np.array(removed_xs), np.array(removed_ys)


def pessimistic_auc(xs, ys):
    i = np.lexsort((ys, xs))
    xs = np.array(xs, dtype=np.float64)[i]
    ys = np.array(ys, dtype=np.float64)[i]
    xs = np.concatenate([[0], xs])
    ys = np.concatenate([[0], ys])
    dys = np.diff(ys)
    assert np.all(np.diff(xs) >= 0), "not sorted"
    xs, ys, _, _ = make_monotonically_increasing(xs, ys)
    return float(np.sum((1 - xs)[1:] * dys))
# --- end verbatim ---


def roc_points(fpr, tpr):
    """Monotone ROC points with endpoints (0,0) and (1,1) appended, as the authors' comparison notebook does."""
    xs, ys, rx, ry = make_monotonically_increasing(list(fpr), list(tpr))
    return np.concatenate([[0], xs, [1]]), np.concatenate([[0], ys, [1]]), rx, ry


# --- ACDC's ROC procedure (Conmy et al. 2023): keep the Pareto-optimal (FPR, TPR) points, then the pessimistic
# (staircase) area. Verbatim from github.com/ArthurConmy/Automatic-Circuit-Discovery at 78560d7 (MIT licence,
# Copyright 2023 Arthur Conmy, Adrià Garriga-Alonso): notebooks/make_plotly_plots.py and acdc/acdc_graphics.py. ---
def discard_non_pareto_optimal(points, auxiliary, cmp="gt"):
    ret = []
    for (x, y), aux in zip(points, auxiliary):
        for x1, y1 in points:
            if x1 < x and getattr(y1, f"__{cmp}__")(y) and (x1, y1) != (x, y):
                break
        else:
            ret.append(((x, y), aux))
    return list(sorted(ret))


def acdc_pessimistic_auc(xs, ys):
    i = np.lexsort((ys, xs))
    xs = np.array(xs, dtype=np.float64)[i]
    ys = np.array(ys, dtype=np.float64)[i]
    dys = np.diff(ys)
    assert np.all(np.diff(xs) >= 0), "not sorted"
    assert np.all(dys >= 0), "not monotonically increasing"
    return np.sum((1 - xs)[1:] * dys)
# --- end of ACDC code ---


def roc_auc_acdc_style(fpr, tpr):
    """ACDC's ROC area for a list of (FPR, TPR) points: add (0, 0) and (1, 1), keep the Pareto-optimal points,
    take the pessimistic area. Returns (area, the kept points)."""
    pts = sorted(set([(float(x), float(y)) for x, y in zip(fpr, tpr)] + [(0.0, 0.0), (1.0, 1.0)]))
    monotone = all(y1 <= y2 for (_, y1), (_, y2) in zip(pts, pts[1:]))
    # A monotone curve (e.g. from a ranking) has no dominated points; skip the quadratic filter.
    kept = pts if monotone else sorted({p for p, _ in discard_non_pareto_optimal(pts, [None] * len(pts))})
    xs, ys = zip(*kept)
    return float(acdc_pessimistic_auc(xs, ys)), kept


def ranking_roc_points(scores, positives):
    """(FPR, TPR) of 'score >= s' for every distinct score s: the ROC of a method that ranks components."""
    scores, positives = np.asarray(scores, dtype=float), np.asarray(positives, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    s, pos = scores[order], positives[order]
    tp, fp = np.cumsum(pos), np.cumsum(~pos)
    last = np.r_[s[1:] != s[:-1], True]            # last item of each run of equal scores
    return list(fp[last] / (~positives).sum()), list(tp[last] / positives.sum())
