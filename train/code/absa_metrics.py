import json
import numpy as np

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
SUBS = ["nhac", "khen", "che"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in SUBS]
SCORED = [j for j, c in enumerate(COLS) if not c.endswith("_nhac")]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def f1_weighted(y, p, w_pos=1.0, w_neg=1.0):
    tp = w_pos * ((y == 1) & p).sum(); fn = w_pos * ((y == 1) & ~p).sum(); fp = w_neg * ((y == 0) & p).sum()
    d = 2 * tp + fp + fn
    return np.nan if d == 0 else 2 * tp / d


def absa_f1(Y, P):
    return float(np.nanmean([f1_weighted(Y[:, j], P[:, j] == 1) for j in SCORED]))


def enforce_nhac(P):
    P = P.copy()
    for k in range(7):
        P[:, 3 * k] = np.maximum.reduce([P[:, 3 * k], P[:, 3 * k + 1], P[:, 3 * k + 2]])
    return P


GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_thresholds(Y, prob, w_pos=None, w_neg=None, smooth_tol=0.0):
    th = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        wp = 1.0 if w_pos is None else w_pos[j]
        wn = 1.0 if w_neg is None else w_neg[j]
        sc = np.array([f1_weighted(Y[:, j], prob[:, j] >= g, wp, wn) for g in GRID], dtype=float)
        sc = np.nan_to_num(sc, nan=-1)
        b = int(np.argmax(sc))
        if smooth_tol > 0:
            lo = hi = b
            while lo > 0 and sc[lo - 1] >= sc[b] - smooth_tol:
                lo -= 1
            while hi < len(GRID) - 1 and sc[hi + 1] >= sc[b] - smooth_tol:
                hi += 1
            b = (lo + hi) // 2
        th[j] = GRID[b]
    return th


def score_with_tuned(Y, prob, smooth_tol=0.0):
    return absa_f1(Y, enforce_nhac((prob >= best_thresholds(Y, prob, smooth_tol=smooth_tol)).astype(int)))


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
