import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dung_submission as D
from absa_metrics import COLS, SCORED, absa_f1, enforce_nhac, f1_weighted
from oof_ensemble import calibrate_predictions

NHOM = [
    ("CafeBERT", "Chỉ train.csv", "doi_chung/cafebert_v2_s44"),
    ("CafeBERT", "+ 8.282 câu viết lại", "doi_chung/cafebert_v2_aug_s44"),
    ("CafeBERT", "+ chuẩn hoá nhãn + 11.298 câu (bản nộp)", "logits/cafe_quyuoc_ae73724498cd_lr1_w25"),
    ("Qwen3.5-9B", "Chỉ train.csv", "doi_chung/qwen35_9b_lora"),
    ("Qwen3.5-9B", "+ 8.282 câu viết lại", "doi_chung/qwen35_9b_aug_s42"),
    ("Qwen3.5-9B", "+ chuẩn hoá nhãn + 11.298 câu (bản nộp)", "logits/qwen35_quyuoc_ae73724498cd_lr1_w25"),
]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--ket-qua", default=os.path.join(here, "..", "ket_qua"))
    ap.add_argument("--data", default=os.path.join(here, "..", "data"))
    ap.add_argument("--out", default=os.path.join(here, "..", "bao_cao", "HIEU_QUA_DU_LIEU.md"))
    a = ap.parse_args()
    tr = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
    y = tr[COLS].to_numpy(int)
    fo = pd.read_csv(os.path.join(a.data, "folds.csv"), dtype={"id": str}).set_index("id").loc[tr.id, "fold"].to_numpy()
    rng = np.random.default_rng(42)
    B = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    L = ["# Hiệu quả dữ liệu thêm", "", "| Model | Dữ liệu train | ABSA-F1 | F1 khen | F1 chê | Δ so với chỉ train.csv | P(Δ > 0) |", "|---|---|---|---|---|---|---|"]
    goc = {}
    for model, ten, duong in NHOM:
        z = np.load(os.path.join(a.ket_qua, duong.replace("doi_chung/", "logits_doi_chung/"), "oof_logits.npy")).astype(np.float64)
        P = np.zeros_like(y)
        for f in range(5):
            o = fo == f; i = ~o
            pi, po, _ = calibrate_predictions(z[i], y[i], z[o], "bcts")
            P[o] = enforce_nhac((po >= D.mid_th(y[i], pi)).astype(int))
        s = absa_f1(y, P)
        kh = float(np.nanmean([f1_weighted(y[:, j], P[:, j] == 1) for j in range(1, 21, 3)]))
        ch = float(np.nanmean([f1_weighted(y[:, j], P[:, j] == 1) for j in range(2, 21, 3)]))
        if model not in goc:
            goc[model] = P
            L.append(f"| {model} | {ten} | {s:.4f} | {kh:.4f} | {ch:.4f} | — | — |")
        else:
            d = np.array([absa_f1(y[b], P[b]) - absa_f1(y[b], goc[model][b]) for b in B])
            L.append(f"| {model} | {ten} | {s:.4f} | {kh:.4f} | {ch:.4f} | {s - absa_f1(y, goc[model]):+.4f} | {(d > 0).mean():.3f} |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
