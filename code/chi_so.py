import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dung_submission as D
from absa_metrics import COLS, SCORED, absa_f1, enforce_nhac
from oof_ensemble import calibrate_predictions

TEN = {"Gem2": "Gemma-2-9B-it + LoRA", "Q35": "Qwen3.5-9B-Base + LoRA", "CafeOld": "CafeBERT (aspect-attention)",
       "CafePro": "CafeBERT-Pro (max_len 384, nhãn mềm)"}
DRAWS, SEED = 2000, 42


def du_doan_ensemble(cal_i, cal_o, y_i, kho_i, kho_o, hier=True, gated=True):
    mix = lambda c, W: sum(w * c[m] for m, w in W.items())
    f = D.hier_min if hier else (lambda p: p)
    if gated:
        pi = f(np.where(kho_i[:, None], mix(cal_i, D.W_KHO), mix(cal_i, D.W_THUONG)))
        po = f(np.where(kho_o[:, None], mix(cal_o, D.W_KHO), mix(cal_o, D.W_THUONG)))
    else:
        pi, po = f(mix(cal_i, D.W_THUONG)), f(mix(cal_o, D.W_THUONG))
    th = D.mid_th(y_i, pi)
    return enforce_nhac((po >= th).astype(int)), po, th


def chi_so(y, p):
    ys, ps = y[:, SCORED], p[:, SCORED]
    tp = ((ys == 1) & (ps == 1)).sum(0); fp = ((ys == 0) & (ps == 1)).sum(0); fn = ((ys == 1) & (ps == 0)).sum(0)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
    khen = [k for k, j in enumerate(SCORED) if COLS[j].endswith("_khen")]
    che = [k for k, j in enumerate(SCORED) if COLS[j].endswith("_che")]
    f1 = np.array([2 * a / (2 * a + b + c) if 2 * a + b + c else np.nan for a, b, c in zip(tp, fp, fn)])
    return {"absa_f1": absa_f1(y, p), "precision": float(prec.mean()), "recall": float(np.nanmean(rec)),
            "accuracy": float((ys == ps).mean()),
            "kappa": float(np.mean([cohen_kappa_score(ys[:, k], ps[:, k]) for k in range(len(SCORED))])),
            "mcc": float(np.mean([matthews_corrcoef(ys[:, k], ps[:, k]) for k in range(len(SCORED))])),
            "balanced_acc": float(np.mean([balanced_accuracy_score(ys[:, k], ps[:, k]) for k in range(len(SCORED))])),
            "f1_khen": float(np.nanmean(f1[khen])), "f1_che": float(np.nanmean(f1[che])),
            "exact_match": float((ys == ps).all(1).mean())}


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--logits", default=os.path.join(here, "..", "ket_qua", "logits"))
    ap.add_argument("--data", default=os.path.join(here, "..", "data"))
    ap.add_argument("--them", default=os.path.join(here, "..", "du_lieu_them.csv"))
    ap.add_argument("--out", default=os.path.join(here, "..", "bao_cao"))
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    tr = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
    y = tr[COLS].to_numpy(int)
    fo = pd.read_csv(os.path.join(a.data, "folds.csv"), dtype={"id": str}).set_index("id").loc[tr.id, "fold"].to_numpy()
    Z = {k: np.load(os.path.join(a.logits, r, "oof_logits.npy")).astype(np.float64) for k, r in D.MODELS.items()}
    kho = D.cau_kho(tr["text"])
    v1 = D.nhan_chuan_hoa(tr, a.them)
    cau_hinh = json.load(open(D.CAU_HINH, encoding="utf-8"))

    NNOP = "Bản nộp: công thức riêng từng nhãn (FILE ĐƯỢC CHẤM)"
    ten_cau_hinh = {f"{k} riêng": None for k in D.MODELS}
    ten_cau_hinh.update({"Ensemble 3 model, không định tuyến, không HierMin": ("flat", False),
                         "Một công thức chung: định tuyến câu khó, không HierMin": ("gated", False),
                         "Một công thức chung: định tuyến câu khó + HierMin": ("gated", True),
                         NNOP: ("nop", True)})
    pred = {n: np.zeros_like(y) for n in ten_cau_hinh}
    prob_nop, th_nop = np.zeros(y.shape), np.zeros(y.shape)
    for f in range(5):
        o = fo == f; i = ~o
        ci, co = {}, {}
        for k in D.MODELS:
            ci[k], co[k], _ = calibrate_predictions(Z[k][i], y[i], Z[k][o], "bcts")
            th = D.mid_th(y[i], ci[k])
            pred[f"{k} riêng"][o] = enforce_nhac((co[k] >= th).astype(int))
        for n, cfg in ten_cau_hinh.items():
            if cfg is None:
                continue
            if cfg[0] == "nop":
                pred[n][o], prob_nop[o], th_nop[o] = D.du_doan({k: Z[k][i] for k in Z}, {k: Z[k][o] for k in Z}, y[i], v1[i],
                                                               tr["text"][i], tr["text"][o], cau_hinh, fit_nguong=True)
                continue
            pred[n][o], _, _ = du_doan_ensemble(ci, co, y[i], kho[i], kho[o], hier=cfg[1], gated=cfg[0] == "gated")
        print(f"fold {f} xong ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    B = [rng.integers(0, len(y), len(y)) for _ in range(DRAWS)]
    bang = {}
    for n, p in pred.items():
        s = chi_so(y, p)
        bs = np.array([absa_f1(y[b], p[b]) for b in B])
        s["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        if n != NNOP:
            d = np.array([absa_f1(y[b], pred[NNOP][b]) - absa_f1(y[b], p[b]) for b in B])
            s["delta_nop"] = float(absa_f1(y, pred[NNOP]) - s["absa_f1"]); s["p_nop_hon"] = float((d > 0).mean())
        bang[n] = s
    fold_f1 = [absa_f1(y[fo == f], pred[NNOP][fo == f]) for f in range(5)]

    nhan = []
    for j in SCORED:
        yt, pp = y[:, j], pred[NNOP][:, j]
        tp = int(((yt == 1) & (pp == 1)).sum()); fp = int(((yt == 0) & (pp == 1)).sum()); fn = int(((yt == 1) & (pp == 0)).sum())
        nhan.append({"nhan": COLS[j], "so_duong": int(yt.sum()), "tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
                     "kappa": float(cohen_kappa_score(yt, pp)), "mcc": float(matthews_corrcoef(yt, pp))})

    loi = []
    for j in SCORED:
        for i in np.flatnonzero(y[:, j] != pred[NNOP][:, j]):
            loi.append({"id": tr.id.iloc[i], "fold": int(fo[i]), "nhan": COLS[j], "loai": "FN (bỏ sót)" if y[i, j] else "FP (báo thừa)",
                        "xac_suat": round(float(prob_nop[i, j]), 4), "nguong": round(float(th_nop[i, j]), 4),
                        "cau_kho": bool(kho[i]), "so_tu": len(str(tr.text.iloc[i]).split()), "text": tr.text.iloc[i]})
    loi = pd.DataFrame(loi)
    loi["do_tu_tin"] = (loi.xac_suat - loi.nguong).abs()
    loi.sort_values(["do_tu_tin"], ascending=False).to_csv(os.path.join(a.out, "loi_oof.csv"), index=False, encoding="utf-8")

    oof = pd.DataFrame(pred[NNOP], columns=COLS)
    oof.insert(0, "id", tr.id.values)
    oof.to_csv(os.path.join(a.out, "oof_ban_nop.csv"), index=False)

    json.dump({"bang": bang, "fold_f1_nop": fold_f1, "theo_nhan_nop": nhan, "so_o_sai": len(loi), "draws": DRAWS, "seed": SEED,
               "cau_kho_train": int(kho.sum())}, open(os.path.join(a.out, "chi_so.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    L = ["# Chỉ số độ tin cậy, so sánh mô hình và phân tích lỗi – file nộp", "",
         "Sinh tự động bởi `code/chi_so.py` (CPU). Validation = OOF 5 fold cố định của 4.688 review train (`data/folds.csv`), "
         "nhãn `train.csv` gốc của đề. Chấm **lồng**: hiệu chỉnh từng model và ngưỡng fit OOF chỉ fit trên 4 fold, dự đoán fold còn lại. "
         "Trọng số ensemble, định tuyến và ngưỡng chọn trên lưới cố định như bản nộp (`code/cau_hinh_nop.json`). Macro trên 14 nhãn khen/chê; kappa, MCC, balanced accuracy tính nhị phân từng nhãn rồi lấy "
         f"trung bình. CI95 = phân vị 2,5–97,5% của {DRAWS} lần bootstrap theo review (seed {SEED}). "
         "P(bản nộp hơn) = tỷ lệ lượt bootstrap ghép cặp mà bản nộp có ABSA-F1 cao hơn.", "",
         "## 1. So sánh mô hình (OOF lồng 5 fold)", "",
         "| Cấu hình | ABSA-F1 | CI95 | P | R | Acc | Kappa | MCC | Bal. acc | F1 khen | F1 chê | Δ so bản nộp | P(bản nộp hơn) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, s in bang.items():
        ten = n
        for k, v in TEN.items():
            ten = ten.replace(f"{k} riêng", f"{v} (riêng)")
        L.append(f"| {ten} | **{s['absa_f1']:.4f}** | [{s['ci95'][0]:.4f}; {s['ci95'][1]:.4f}] | {s['precision']:.4f} | "
                 f"{s['recall']:.4f} | {s['accuracy']:.4f} | {s['kappa']:.4f} | {s['mcc']:.4f} | {s['balanced_acc']:.4f} | "
                 f"{s['f1_khen']:.4f} | {s['f1_che']:.4f} | "
                 + (f"{-s['delta_nop']:+.4f} | {s['p_nop_hon']:.3f} |" if "delta_nop" in s else "— | — |"))
    L += ["", f"ABSA-F1 của bản nộp theo từng fold: {', '.join(f'{v:.4f}' for v in fold_f1)} "
          f"(độ lệch chuẩn {np.std(fold_f1):.4f}).", "",
          "Điểm công khai của file nộp (220 mẫu): **0,9604**; F1 khen 0,979 / chê 0,942; P 0,957, R 0,966, Acc 0,989, kappa 0,953. "
          "Công thức từng nhãn được chọn từ một lưới cố định, có xét F1 từng nhãn của các lần nộp công khai, nên điểm công khai cao hơn "
          "mức kỳ vọng trên dữ liệu mới; con số OOF lồng ở bảng trên là ước lượng trung thực hơn.", "",
          "## 2. Theo từng nhãn (bản nộp, OOF lồng)", "",
          "| Nhãn | Số dương | TP | FP | FN | P | R | F1 | Kappa | MCC |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in nhan:
        L.append(f"| {r['nhan']} | {r['so_duong']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.3f} | "
                 f"{r['recall']:.3f} | {r['f1']:.3f} | {r['kappa']:.3f} | {r['mcc']:.3f} |")
    L += ["", "## 3. Phân tích lỗi", "",
          f"Tổng {len(loi)} ô sai trên 14 nhãn khen/chê ({(loi.loai.str.startswith('FN')).sum()} bỏ sót, "
          f"{(loi.loai.str.startswith('FP')).sum()} báo thừa) trên {loi.id.nunique()} review. Toàn bộ ở `bao_cao/loi_oof.csv`.", "",
          "Số ô sai theo nhãn: " + ", ".join(f"{k} {v}" for k, v in loi.nhan.value_counts().items()) + ".", "",
          f"Câu khó (>150 từ hoặc không dấu, {int(kho.sum())} review train): tỷ lệ review có lỗi "
          f"{loi[loi.cau_kho].id.nunique() / max(int(kho.sum()), 1):.1%} so với "
          f"{loi[~loi.cau_kho].id.nunique() / int((~kho).sum()):.1%} ở câu thường.", "",
          "### Các lỗi mô hình tự tin nhất (xác suất xa ngưỡng nhất)", "",
          "| id | Nhãn | Loại | Xác suất / ngưỡng | Văn bản (cắt 300 ký tự) |", "|---|---|---|---|---|"]
    for _, r in loi.sort_values("do_tu_tin", ascending=False).head(12).iterrows():
        t = str(r.text).replace("|", "/").replace("\n", " ")
        L.append(f"| {r.id} | {r.nhan} | {r.loai} | {r.xac_suat:.3f} / {r.nguong:.3f} | {t[:300]}{'…' if len(t) > 300 else ''} |")
    L += ["", f"_Thời gian chạy: {time.time() - t0:.0f} giây trên CPU._"]
    open(os.path.join(a.out, "CHI_SO.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"bản nộp nested ABSA-F1 {bang[NNOP]['absa_f1']:.5f} CI95 {bang[NNOP]['ci95']} | {len(loi)} ô sai | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
