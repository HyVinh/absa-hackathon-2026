import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from absa_metrics import COLS, SCORED, SUBS, absa_f1, best_thresholds, enforce_nhac, f1_weighted, save_json, sigmoid


def score_tuned(Y, prob, tol):
    return absa_f1(Y, enforce_nhac((prob >= best_thresholds(Y, prob, smooth_tol=tol)).astype(int)))


def fit_temperature(z, y, *, check=False):
    def nll(T):
        p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    result = minimize_scalar(nll, bounds=(0.05, 20), method="bounded")
    if check and (not result.success or not np.isfinite(result.x)):
        raise RuntimeError("Temperature scaling không hội tụ")
    return float(result.x)


def fit_bcts(z, y, *, check=False):
    from scipy.optimize import minimize

    def nll(w):
        p = np.clip(sigmoid(z / np.exp(w[0]) + w[1:]), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    r = minimize(nll, np.zeros(1 + z.shape[1]), method="L-BFGS-B")
    temperature = float(np.exp(r.x[0]))
    if check and (not r.success or not np.isfinite(temperature)
                  or temperature <= 0 or not np.isfinite(r.x).all()):
        raise RuntimeError(f"BCTS không hội tụ: {r.message}")
    return temperature, r.x[1:]


def greedy_ensemble(Y, oofs, tol, n_iter=20):
    names, counts, cur, hist = list(oofs), {n: 0 for n in oofs}, None, []
    for _ in range(n_iter):
        k = sum(counts.values())
        cand = [(score_tuned(Y, oofs[n] if cur is None else (cur * k + oofs[n]) / (k + 1), tol), n) for n in names]
        s, n = max(cand)
        if hist and s <= hist[-1] + 1e-5:
            break
        cur = oofs[n] if cur is None else (cur * k + oofs[n]) / (k + 1)
        counts[n] += 1; hist.append(s)
    tot = sum(counts.values())
    return {n: c / tot for n, c in counts.items() if c}, hist
