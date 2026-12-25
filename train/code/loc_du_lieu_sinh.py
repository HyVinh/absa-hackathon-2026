import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse, json, re, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from absa_lib import build_model, encode, load_checkpoint, predict, preprocess, seed_everything
from absa_metrics import COLS, SCORED, sigmoid

TOKEN = re.compile(r"(\[(?:TEN|SO|EMAIL|URL)\])")


def typo_word(w, rng):
    if len(w) < 3 or not w.isalpha():
        return w
    i = int(rng.integers(1, len(w) - 1))
    k = rng.integers(3)
    if k == 0:
        return w[:i] + w[i + 1:]
    if k == 1:
        return w[:i] + w[i] + w[i:]
    return w[:i - 1] + w[i] + w[i - 1] + w[i + 1:]


def add_noise(text, rng, p_row=0.4, p_word=0.04, p_lower=0.3, p_glue=0.3):
    if rng.random() >= p_row:
        return text
    parts = TOKEN.split(text)
    out = []
    for part in parts:
        if TOKEN.fullmatch(part):
            out.append(part); continue
        words = part.split(" ")
        words = [typo_word(w, rng) if rng.random() < p_word else w for w in words]
        part = " ".join(words)
        if rng.random() < p_glue:
            part = re.sub(r"([,.!?]) (?=\w)", r"\1", part)
        out.append(part)
    text = "".join(out)
    if rng.random() < p_lower:
        text = TOKEN.sub(lambda m: m.group(0).lower(), text).lower()
        text = re.sub(r"\[(ten|so|email|url)\]", lambda m: f"[{m.group(1).upper()}]", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", required=True, help="thư mục run tham chiếu có config.json + model_fold*.pt")
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--thr-flip", type=float, default=0.9,
                    help="cặp tối thiểu (kieu D3_*): ô nhãn bị đảo chỉ loại khi model lệch nhãn mới > ngưỡng này")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-noise", action="store_true")
    a = ap.parse_args()
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = pd.read_csv(os.path.join(a.data, "train.csv")).set_index("id")
    ex = pd.read_csv(a.extra)
    y = ex[COLS].values
    y_src = train.loc[ex["src_id"], COLS].values
    pair = ex["kieu"].astype(str).str.startswith("D3").values
    assert (y[~pair] == y_src[~pair]).all(), "nhãn bản viết lại phải trùng câu nguồn"
    flip = (y != y_src)
    assert (flip.reshape(len(y), 7, 3).any(2).sum(1)[pair] == 1).all(), "mỗi cặp tối thiểu chỉ đảo đúng 1 khía cạnh"
    cfg = json.load(open(os.path.join(a.ref, "config.json"), encoding="utf-8"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    kw = dict(normalize=cfg["normalize"], segment=cfg["segment"])
    enc_ex = encode(tok, preprocess(ex["text"], **kw), cfg["max_len"], cfg["head_len"])
    enc_src = encode(tok, preprocess(train.loc[ex["src_id"], "text"], **kw), cfg["max_len"], cfg["head_len"])
    model = build_model(cfg, device, pretrained=False)
    sc = np.array(SCORED)
    rep = {"thr": a.thr, "ref": a.ref, "folds": {}}
    p_all = np.zeros((5,) + y.shape, np.float32)
    for g in range(5):
        load_checkpoint(model, os.path.join(a.ref, f"model_fold{g}.pt"), device)
        p_ex = sigmoid(predict(model, enc_ex, tok.pad_token_id, device, aux_blend=cfg.get("aux_blend", 0.0)))
        p_src = sigmoid(predict(model, enc_src, tok.pad_token_id, device, aux_blend=cfg.get("aux_blend", 0.0)))
        p_all[g] = p_ex
        know_src = np.abs(p_src[:, sc] - y_src[:, sc]) < 0.5
        thr = np.where(flip[:, sc], a.thr_flip, a.thr)
        bad = (np.abs(p_ex[:, sc] - y[:, sc]) > thr) & know_src
        drop = bad.any(1)
        use = ex["src_fold"].values != g
        ex[f"keep_f{g}"] = (~drop).astype(int)
        per = {COLS[j]: int(bad[use, k].sum()) for k, j in enumerate(sc) if bad[use, k].sum()}
        rep["folds"][g] = {"dung_duoc": int(use.sum()), "bi_loai": int((drop & use).sum()), "theo_nhan": per}
        print(f"fold {g}: loại {int((drop & use).sum())}/{int(use.sum())} | {per}", flush=True)
    np.save(a.out.replace(".csv", "_prob.npy"), p_all)

    if not a.no_noise:
        rng = np.random.default_rng(a.seed)
        noisy = [add_noise(t, rng) for t in ex["text"]]
        rep["so_dong_co_nhieu"] = int(sum(n != t for n, t in zip(noisy, ex["text"])))
        ex["text_goc"] = ex["text"]; ex["text"] = noisy
    ex.to_csv(a.out, index=False, encoding="utf-8")
    json.dump(rep, open(a.out.replace(".csv", "_baocao.json"), "w"), ensure_ascii=False, indent=1)
    print("Đã lưu:", a.out, "| dòng có nhiễu:", rep.get("so_dong_co_nhieu"))


if __name__ == "__main__":
    main()
