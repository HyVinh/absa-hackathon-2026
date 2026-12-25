import argparse
import ast
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from absa_metrics import COLS, best_thresholds, enforce_nhac
from oof_ensemble import calibrate_predictions

MODELS = {"Gem2": "gemma2_9b_it_chuan_hoa", "Q35": "qwen35_quyuoc_ae73724498cd_lr1_w25",
          "CafeOld": "cafe_quyuoc_ae73724498cd_lr1_w25", "CafePro": "cafe_pro_v4_chuan_hoa"}
W_THUONG = {"Gem2": 0.55, "Q35": 0.30, "CafeOld": 0.15}
W_KHO = {"Gem2": 0.70, "Q35": 0.15, "CafePro": 0.15}
BO_HIERMIN = ("tien_nghi_khen",)
M3 = ("Gem2", "Q35", "CafePro")
KHEN_CHE = [j for j in range(21) if j % 3]
CAU_HINH = os.path.join(HERE, "cau_hinh_nop.json")


def cau_kho(texts, n=150):
    wlen = texts.fillna("").str.split().str.len().to_numpy()
    noacc = []
    for s in texts:
        letters = [c for c in str(s) if c.isalpha()]
        noacc.append(len(letters) >= 15 and sum(1 for c in letters if ord(c) > 127) / len(letters) < 0.03)
    return (wlen > n) | np.array(noacc)


def hier_min(p):
    out = p.copy()
    for a in range(7):
        for off in (1, 2):
            j = 3 * a + off
            if COLS[j] not in BO_HIERMIN:
                out[:, j] = np.minimum(out[:, j], out[:, 3 * a])
    return out


def mid_th(y, p):
    return np.array([0.5 * (best_thresholds(y[:, j:j + 1], p[:, j:j + 1])[0] + 0.5) for j in range(len(COLS))])


def nhan_chuan_hoa(train, du_lieu_them):
    d = pd.read_csv(du_lieu_them, dtype=str, keep_default_na=False)
    d = d[d["loai"] == "sua_nhan"]
    out = train.set_index("id")[COLS].copy()
    for i, c, v in zip(d["id"], d["cot"], d["moi"]):
        out.loc[i, c] = int(v)
    return out.to_numpy(int)


def khop_hieu_chinh(z_tr, ys, kieu):
    T, B = np.ones(21), np.zeros(21)
    for s in range(3):
        idx = [3 * k + s for k in range(7)]
        z, yy, bias = z_tr[:, idx], ys[:, idx], kieu == "bcts"

        def f(w):
            it = np.exp(-w[0])
            p = expit(z * it + (w[1:] if bias else 0))
            pc = np.clip(p, 1e-9, 1 - 1e-9)
            d = (p - yy) / len(z)
            g = [-np.sum(d * z * it) / len(idx)] + (list(d.sum(0) / len(idx)) if bias else [])
            return -np.mean(yy * np.log(pc) + (1 - yy) * np.log(1 - pc)), np.array(g)

        r = minimize(f, np.zeros(1 + (len(idx) if bias else 0)), jac=True, method="L-BFGS-B")
        T[idx], B[idx] = np.exp(r.x[0]), (r.x[1:] if bias else 0)
    return T, B


def hieu_chinh(z_tr, ys, z_te, kieu):
    T, B = khop_hieu_chinh(z_tr, ys, kieu)
    return expit(z_tr / T + B), expit(z_te / T + B)


def nguong_fit(y, ys, p, alpha):
    if alpha == 0:
        return mid_th(y, p)
    from absa_metrics import GRID
    th, g = np.full(21, 0.5), GRID[None, :]
    for j in range(21):
        yj = ys[:, j:j + 1]
        q = (p[:, j:j + 1] >= g).astype(float)
        tp, fn, fp = (yj * q).sum(0), (yj * (1 - q)).sum(0), ((1 - yj) * q).sum(0)
        den = 2 * tp + fp + fn
        sc = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), -1)
        th[j] = 0.5 * GRID[int(np.round(np.flatnonzero(sc >= sc.max() - 1e-12).mean()))] + 0.25
    return th


def ensemble_rieng(cal, g, kho):
    C = [cal[m] for m in M3]

    def cb(w):
        lin = sum(wi * c for wi, c in zip(w, C))
        if g["ensemble"] == "lin":
            return lin
        lo = expit(sum(wi * logit(np.clip(c, 1e-5, 1 - 1e-5)) for wi, c in zip(w, C)))
        return lo if g["ensemble"] == "logit" else 0.5 * lo + 0.5 * lin

    x = cb(g["w"])
    if kho is not None:
        x = np.where(kho[:, None], cb(g["w_kho"]), x)
    x = x.copy()
    if g["hiermin"] != "none":
        for j in KHEN_CHE:
            if g["hiermin"] == "skip" and COLS[j] in BO_HIERMIN:
                continue
            x[:, j] = np.minimum(x[:, j], x[:, j - j % 3])
    return x


def du_doan(Z_tr, Z_te, y, v1, txt_tr, txt_te, cau_hinh, fit_nguong=False):
    ctr, cte = {}, {}
    for k in MODELS:
        ctr[k], cte[k], _ = calibrate_predictions(Z_tr[k], y, Z_te[k], "bcts")

    def ensemble(c, kh):
        return hier_min(np.where(kh[:, None], sum(w * c[k] for k, w in W_KHO.items()), sum(w * c[k] for k, w in W_THUONG.items())))

    p_tr, p_te = ensemble(ctr, cau_kho(txt_tr)), ensemble(cte, cau_kho(txt_te))
    th = mid_th(y, p_tr) if fit_nguong else np.array([cau_hinh["nguong_nen"][c] for c in COLS])
    P, X, TH = (p_te >= th).astype(int), p_te.copy(), th.copy()
    cache = {}
    for c, g in cau_hinh["nhan"].items():
        j = COLS.index(c)
        key = (g["alpha"], g["hieu_chinh"])
        if key not in cache:
            ys = (1 - g["alpha"]) * y + g["alpha"] * v1
            cache[key] = ys, {m: hieu_chinh(Z_tr[m], ys, Z_te[m], g["hieu_chinh"]) for m in M3}
        ys, cal = cache[key]
        n = g["dinh_tuyen"]
        x = ensemble_rieng({m: cal[m][1] for m in M3}, g, cau_kho(txt_te, n) if n else None)
        t = g["nguong"]
        if fit_nguong and g["kieu_nguong"] == "fit_oof":
            xtr = ensemble_rieng({m: cal[m][0] for m in M3}, g, cau_kho(txt_tr, n) if n else None)
            t = nguong_fit(y, ys, xtr, g["alpha"])[j]
        P[:, j], X[:, j], TH[j] = (x[:, j] >= t).astype(int), x[:, j], t
    return enforce_nhac(P), X, TH


def doc(logits_dir, train_csv, du_lieu_them):
    tr = pd.read_csv(train_csv, dtype={"id": str})
    y = tr[COLS].to_numpy(int)
    Z = {k: np.load(os.path.join(logits_dir, r, "oof_logits.npy")).astype(np.float64) for k, r in MODELS.items()}
    for k, z in Z.items():
        assert z.shape == (len(tr), 21), (k, z.shape)
    return tr, y, nhan_chuan_hoa(tr, du_lieu_them), Z


def in_nguong(logits_dir, train_csv, du_lieu_them, cau_hinh):
    tr, y, v1, Z = doc(logits_dir, train_csv, du_lieu_them)
    _, _, th = du_doan(Z, Z, y, v1, tr["text"], tr["text"], cau_hinh, fit_nguong=True)
    for j, c in enumerate(COLS):
        g = cau_hinh["nhan"].get(c)
        if g is None:
            print(f"{c:16s} nền      fit {th[j]:.6f}  khoá {cau_hinh['nguong_nen'][c]:.6f}")
        else:
            print(f"{c:16s} {g['kieu_nguong']:8s} " + (f"fit {th[j]:.6f}  " if g["kieu_nguong"] == "fit_oof" else "               ") + f"khoá {g['nguong']:.6f}")


def so_hang_so(logits_dir, train_csv, du_lieu_them, file_py):
    tr, y, v1, Z = doc(logits_dir, train_csv, du_lieu_them)
    cay = ast.parse(open(file_py, encoding="utf-8").read())
    H = {n.targets[0].id: ast.literal_eval(n.value) for n in cay.body
         if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id.startswith("HIEU_CHINH_")}
    ten = {"Gem2": "gemma", "Q35": "qwen", "CafeOld": "cafe", "CafePro": "cafe_pro"}
    print("Hiệu chỉnh p = sigmoid(logit / T + b): khớp lại trên OOF so với KPW2.11.py")
    for k in MODELS:
        _, _, cfg = calibrate_predictions(Z[k], y, Z[k][:2], "bcts")
        T = np.array([cfg[s]["temperature"] for s in ("nhac", "khen", "che")])
        B = np.zeros(21)
        for s in ("nhac", "khen", "che"):
            B[cfg[s]["columns"]] = cfg[s]["bias"]
        T0, B0 = H["HIEU_CHINH_NEN"][ten[k]]
        print(f"  nền   {ten[k]:9s}           T {np.round(T, 4).tolist()}  lệch T {np.abs(T - T0).max():.1e}  lệch b {np.abs(B - B0).max():.1e}")
    for (alpha, kieu), nhom in H["HIEU_CHINH_RIENG"].items():
        ys = (1 - alpha) * y + alpha * v1
        for k in M3:
            T, B = khop_hieu_chinh(Z[k], ys, kieu)
            T0, B0 = nhom[ten[k]]
            lech_b = np.abs(B - (0 if B0 is None else np.array(B0))).max()
            print(f"  riêng {ten[k]:9s} {alpha:.1f} {kieu:5s} T {np.round(T[:3], 4).tolist()}  lệch T {np.abs(T[:3] - T0).max():.1e}  lệch b {lech_b:.1e}")


def main():
    ap = argparse.ArgumentParser()
    goc = os.path.join(HERE, "..")
    ap.add_argument("--logits", default=os.path.join(goc, "ket_qua", "logits"))
    ap.add_argument("--train", default=os.path.join(goc, "data", "train.csv"))
    ap.add_argument("--them", default=os.path.join(goc, "du_lieu_them.csv"))
    ap.add_argument("--cau-hinh", default=CAU_HINH)
    ap.add_argument("--py", default=os.path.join(goc, "KPW2.11.py"))
    a = ap.parse_args()
    so_hang_so(a.logits, a.train, a.them, a.py)
    print("Ngưỡng:")
    in_nguong(a.logits, a.train, a.them, json.load(open(a.cau_hinh, encoding="utf-8")))


if __name__ == "__main__":
    main()
