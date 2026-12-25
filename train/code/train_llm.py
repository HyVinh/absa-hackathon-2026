import argparse
import gc
import os as _os
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_qwen as L
from absa_lib import aux_targets, preprocess, remove_diacritics
from absa_metrics import COLS, SCORED, absa_f1, best_thresholds, enforce_nhac, sigmoid

BO4 = ["cafebert_v2_aug_s44", "cafebert_v2_aug2_s44", "bamibert_v2_aug_s44", "bamibert_v2_aug2_s44"]
T0 = time.time()
TRAIN_SHAPE = (4688, len(COLS))


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace")
    ap.add_argument("--run", default=None, help="mặc định theo model (biến môi trường ABSA_LLM)")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--nhac-w", type=float, default=0.5)
    ap.add_argument("--weak-w", type=float, default=1.0,
                    help="trọng số loss cho 4 nhãn yếu nhất (vi_tri_che, gia_tri_che, tien_nghi_khen/che; 1.0 = tắt, giữ nguyên Bayes optimum)")
    ap.add_argument("--min-disk-gb", type=float, default=25.0,
                    help="dung lượng đĩa tối thiểu trước khi chạy (Kaggle tải base trước rồi truyền 5)")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--infer-dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--train-dtype", default="bf16", choices=["bf16", "fp16"],
                    help="bf16 (4090/A100, mặc định) | fp16 + GradScaler (T4/Kaggle: T4 không có bf16)")
    ap.add_argument("--infer-bs", type=int, default=8)
    ap.add_argument("--gpu-price", type=float, default=0.45, help="USD/giờ của máy đang thuê")
    ap.add_argument("--max-usd", type=float, default=6.0, help="trần chi: vượt thì dừng")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-fix", type=int, default=12, help="smoke: số bước học thuộc 1 batch cố định (16 review dài nhất)")
    ap.add_argument("--smoke-steps", type=int, default=25, help="smoke: số bước batch ngẫu nhiên để đo tốc độ")
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--bo4-dir", default=None, help="thư mục chứa <run>/oof_logits.npy của bộ 4 (mặc định <data>/outputs)")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--require-hf-success", action="store_true",
                    help="Chỉ thoát mã 0 nếu đủ 5 fold và mọi lượt đồng bộ HF thành công sau retry.")
    ap.add_argument("--stop-at-end", action="store_true", help="vastai stop máy khi xong hoặc khi trượt cổng")
    ap.add_argument("--infer-oof", type=int, default=None, help="(nội bộ) tiến trình mới: nạp lại fold và tính OOF")
    ap.add_argument("--fake", action="store_true", help="kiểm logic trên CPU với backbone giả")
    ap.add_argument("--tok", default=None, help="đường dẫn tokenizer (mặc định tải Qwen3.5 từ HF)")
    ap.add_argument("--guideline-file", default=None, help="File UTF-8 thêm vào prompt trước review")
    ap.add_argument("--label-smoothing", type=float, default=0.0, metavar="EPS",
                    help="Kéo target của 14 nhãn khen/chê về 0,5 theo tỷ lệ EPS.")
    ap.add_argument("--soft-labels", metavar="PATH", help="File .npy hoặc thư mục nhan_mem_fold{f}.npy.")
    ap.add_argument("--soft-alpha", type=float, metavar="A",
                    help="Tỷ lệ nhãn mềm (mặc định 0,2 khi có --soft-labels).")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--extra", default=None, metavar="CSV",
                    help="Dữ liệu sinh (vd data/du_lieu_them_loc.csv): text + 21 nhãn + src_fold + keep_f0..4. "
                         "Chỉ cộng vào phần train của fold; bỏ câu có src_fold = fold và câu keep_f{fold} = 0.")
    ap.add_argument("--va-nhan", default=None, metavar="CSV",
                    help="file vá nhãn train theo quy ước đề (id,cot,cu,moi,ly_do; code/va_nhan.py). Áp cho cả train lẫn chấm OOF")
    ap.add_argument("--holdout-ids", help="CSV cột id, loại khỏi mọi fold train và dữ liệu sinh có nguồn tương ứng")
    ap.add_argument("--va-md5", default=None, help="MD5 bắt buộc của file --va-nhan (chặn chạy nhầm phiên bản)")
    ap.add_argument("--extra-w", type=float, default=0.5, help="trọng số loss của câu sinh (câu thật = 1)")
    ap.add_argument("--extra-epochs", type=int, default=1,
                    help="số epoch ĐẦU có dữ liệu sinh; các epoch sau chỉ học dữ liệu thật (như train_v2.py)")
    ap.add_argument("--extra-text", default="text", choices=["text", "text_goc", "goc"],
                    help="văn bản của mỗi dòng sinh: text = bản viết lại có nhiễu gõ phím (như CafeBERT aug); "
                         "text_goc = bản viết lại trước khi chèn nhiễu; goc = ĐỐI CHỨNG: thay bằng chính review nguồn "
                         "(cùng src_id, cùng vị trí, trọng số, số bước, seed) để tách tác dụng của bản viết lại khỏi số bước tăng")
    ap.add_argument("--no-futility", action="store_true",
                    help="tắt cổng vô vọng cũ (bộ 4 + Qwen so với bộ 4, fit BCTS trên fold validation); giữ các cổng hỏng kỹ thuật")
    ap.add_argument("--no-test", action="store_true",
                    help="tiến trình OOF KHÔNG BAO GIỜ đọc test_blind.csv (dù file có nằm trong --data)")
    ap.add_argument("--min-f1-fold0", type=float, default=0.0,
                    help="cổng hỏng nặng: dừng nếu F1 val fold 0 (ngưỡng tối ưu, theo dõi) thấp hơn mức này (0 = tắt)")
    ap.add_argument("--noaccent-p", type=float, default=0.0,
                    help="xác suất bỏ dấu ngẫu nhiên review thật lúc train (0 = tắt, vd 0.06 cho 131 review không dấu)")
    ap.add_argument("--noisy-cells", default=None, metavar="CSV",
                    help="csv src_id,nhan (vd data/o_nhan_nhieu.csv): giảm trọng số loss ô nhãn nghi nhiễu lúc train")
    ap.add_argument("--noisy-w", type=float, default=0.0, help="trọng số loss của ô trong --noisy-cells")
    ap.add_argument("--rdrop-alpha", type=float, default=0.0,
                    help="R-Drop (Liang et al. 2021): trọng số KL đối xứng giữa 2 lượt forward dropout khác nhau (0 = tắt)")
    ap.add_argument("--awp-lr", type=float, default=0.0,
                    help="AWP lên tham số LoRA+head (0 = tắt, vd 5e-5)")
    ap.add_argument("--awp-eps", type=float, default=1e-2)
    ap.add_argument("--awp-start-epoch", type=int, default=1, help="epoch (từ 0) bắt đầu bật AWP (1 = từ epoch 2)")
    ap.add_argument("--swa-steps", type=int, default=0,
                    help="SWA: trung bình đều trọng số LoRA+head tại K mốc cuối trong nửa sau epoch cuối (0 = tắt, +0ms infer)")
    ap.add_argument("--two-pass", action="store_true",
                    help="2-Pass Aspect Readout: lặp danh sách 7 khía cạnh lần 2 để chữa mù khía cạnh một chiều")
    ap.add_argument("--aux-w", type=float, default=0.0,
                    help="trọng số CE cho head phụ 5 trạng thái/khía cạnh (0 = tắt, vd 0.3)")
    ap.add_argument("--aux-blend", type=float, default=0.0,
                    help="tỷ lệ kết hợp xác suất head phụ lúc suy luận (vd 0.3 khi --aux-w > 0)")
    ap.add_argument("--exclude-folds", nargs=2, type=int, default=None, metavar=("F", "G"),
                    help="Chế độ nested 3-fold teacher sạch: loại cả 2 fold F, G khỏi train và suy luận OOF cho F, G")
    ap.add_argument("--no-merge-oof", action="store_true",
                    help="không tự gộp oof_logits.npy khi xong (dùng khi chạy song song 2 GPU để launcher gộp an toàn sau wait)")
    a = ap.parse_args()
    if a.soft_alpha is None:
        a.soft_alpha = 0.2 if a.soft_labels else 0.0
    if not 0 <= a.soft_alpha <= 1 or not 0 <= a.label_smoothing <= 1:
        ap.error("--soft-alpha và --label-smoothing phải thuộc [0, 1].")
    if a.aux_w < 0 or not 0 <= a.aux_blend <= 1:
        ap.error("--aux-w phải >= 0 và --aux-blend thuộc [0, 1].")
    if a.aux_blend > 0 and a.aux_w == 0:
        ap.error("--aux-blend > 0 cần --aux-w > 0.")
    if a.soft_alpha and not a.soft_labels:
        ap.error("--soft-alpha dương cần --soft-labels.")
    if a.require_hf_success and (not a.hf_repo or a.fake or a.smoke or a.stop_at_end):
        ap.error("--require-hf-success cần --hf-repo trong run chính và giao việc tắt máy cho launcher.")
    if a.require_hf_success and sorted(a.folds) != list(range(5)):
        ap.error("--require-hf-success cần đúng 5 fold 0–4.")
    a.run = a.run or L.PRESET["run"]
    a.out = os.path.join(a.data, "outputs", a.run + ("_smoke" if a.smoke else "") + ("_fake" if a.fake else ""))
    a.bo4_dir = a.bo4_dir or os.path.join(a.data, "outputs")
    assert a.bs % a.micro == 0
    return a


def log(*x):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}p]", *x, flush=True)


class FakeBackbone(nn.Module):

    def __init__(self, vocab, hidden=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.config = types.SimpleNamespace(hidden_size=hidden)

    def forward(self, input_ids, attention_mask, use_cache=False):
        m = attention_mask.unsqueeze(-1).float()
        h = (self.emb(input_ids) * m).cumsum(1) / m.cumsum(1).clamp(min=1)
        return types.SimpleNamespace(last_hidden_state=torch.tanh(self.proj(h)))


def device(a):
    return torch.device("cpu" if a.fake else "cuda")


def build_train_model(a, tok):
    use_aux = a.aux_w > 0
    if a.fake:
        torch.manual_seed(a.seed)
        bb = FakeBackbone(len(tok))
        return L.QwenABSA(bb, 32, use_aux=use_aux, aux_blend=a.aux_blend), {"class": "FakeBackbone"}
    bb, info = L.load_backbone(torch.float16 if a.train_dtype == "fp16" else torch.bfloat16)
    bb = L.add_lora(bb, a.r, a.alpha, a.dropout)
    model = L.QwenABSA(bb, bb.config.hidden_size, use_aux=use_aux, aux_blend=a.aux_blend)
    model.head.to("cuda")
    return model, info


def save_fold(a, model, d, extra):
    if a.fake:
        os.makedirs(d, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(d, "fake.pt"))
        head_meta = {"use_aux": True, "aux_blend": float(model.head.aux_blend)} if getattr(model.head, "use_aux", False) else {}
        json.dump({**head_meta, **(extra or {})}, open(os.path.join(d, "absa_meta.json"), "w"))
    else:
        L.save_model(model, d, extra)


def load_infer(a, tok, d):
    if a.fake:
        mp = os.path.join(d, "absa_meta.json")
        meta = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else {}
        model = L.QwenABSA(FakeBackbone(len(tok)), 32,
                           use_aux=bool(meta.get("use_aux", False)), aux_blend=float(meta.get("aux_blend", 0.0)))
        model.load_state_dict(torch.load(os.path.join(d, "fake.pt"), weights_only=True))
        return model.eval()
    model, info = L.load_for_inference(d, {"fp32": torch.float32, "fp16": torch.float16}[a.infer_dtype])
    assert not info.get("missing_keys"), info.get("missing_keys")
    return model


def enforce(a):
    return not a.no_gates and not a.fake


def amp(a):
    return torch.autocast("cpu" if a.fake else "cuda", dtype=torch.float16 if (a.train_dtype == "fp16" and not a.fake) else torch.bfloat16)


def infer_amp(a):
    return None if (a.fake or a.infer_dtype == "fp32") else torch.float16


def load_data(a, adapter_dir=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok) if a.tok else L.load_tokenizer()
    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    if getattr(a, "va_nhan", None):
        from va_nhan import ap_va
        train = ap_va(train, a.va_nhan, md5=a.va_md5)
    folds = pd.read_csv(os.path.join(a.data, "folds.csv"))
    fold_of = folds.set_index("id").loc[train["id"], "fold"].to_numpy().astype(int)
    assert [c for c in train.columns if c.endswith(("_nhac", "_khen", "_che"))] == COLS
    rows = np.arange(len(train))
    if a.max_train:
        rows = np.sort(np.random.default_rng(0).choice(len(train), a.max_train, replace=False))
        train, fold_of = train.iloc[rows].reset_index(drop=True), fold_of[rows]
    if adapter_dir is not None:
        E = L.Encoder.from_adapter(tok, adapter_dir)
    else:
        guideline = L.read_guideline(a.guideline_file) if a.guideline_file else None
        E = L.Encoder(tok, guideline=guideline, two_pass=a.two_pass)
    items = E(preprocess(train["text"], normalize="unicode"))
    Y = train[COLS].values.astype(np.float32)
    return tok, E, items, Y, fold_of, rows


def load_extra(a, E):
    if not a.extra:
        return None
    ex = pd.read_csv(a.extra)
    text_col = getattr(a, "extra_text", "text")
    need = ["src_id", "src_fold", *COLS, *[f"keep_f{f}" for f in range(5)], "text" if text_col == "goc" else text_col]
    miss = [c for c in need if c not in ex.columns]
    assert not miss, f"{a.extra} thiếu cột {miss}"
    if getattr(a, "holdout_ids", None):
        from va_nhan import doc_id_holdout
        train_ids = pd.read_csv(os.path.join(a.data, "train.csv"), usecols=["id"])["id"]
        ex = ex.loc[~ex.src_id.isin(doc_id_holdout(a.holdout_ids, train_ids))].reset_index(drop=True)
    y = ex[COLS].values.astype(np.float32)
    assert np.isin(y, (0, 1)).all(), "nhãn dữ liệu sinh phải 0/1"
    assert ex["src_fold"].notna().all(), "có dòng thiếu src_fold"
    fmap = pd.read_csv(os.path.join(a.data, "folds.csv")).set_index("id")["fold"]
    src = ex["src_fold"].astype(int).to_numpy()
    co_nguon = src != -1
    assert (ex["src_id"].astype(str).str.startswith("doi_chung") == ~co_nguon).all(), "src_fold=-1 chỉ dành cho câu đối chứng"
    assert ex.loc[co_nguon, "src_id"].isin(fmap.index).all(), "có src_id không nằm trong folds.csv"
    assert (src[co_nguon] == fmap.loc[ex.loc[co_nguon, "src_id"]].to_numpy()).all(), "src_fold khác fold của câu nguồn trong folds.csv"
    keep = ex[[f"keep_f{f}" for f in range(5)]].to_numpy()
    assert np.isin(keep, (0, 1)).all(), "keep_f phải 0/1"
    keep = keep.astype(int)
    if text_col == "goc":
        tr = pd.read_csv(os.path.join(a.data, "train.csv")).set_index("id")["text"]
        texts = tr.loc[ex["src_id"]].reset_index(drop=True)
    else:
        texts = ex[text_col]
    items = E(preprocess(texts, normalize="unicode"))
    log(f"dữ liệu sinh {os.path.basename(a.extra)} (văn bản: {text_col}): {len(ex)} câu, w={a.extra_w}, {a.extra_epochs} epoch đầu; "
        + ", ".join(f"fold {f} dùng {int(((src != f) & (keep[:, f] == 1)).sum())}" for f in range(5)))
    return {"items": items, "Y": y, "src_fold": src, "keep": keep, "src_id": ex["src_id"].astype(str).to_numpy()}


def load_noaccent_items(a, E, rows):
    if not a.noaccent_p:
        return None
    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    if a.max_train:
        train = train.iloc[rows].reset_index(drop=True)
    return E([remove_diacritics(t) for t in preprocess(train["text"], normalize="unicode")])


def build_cell_weights(a, rows, extra, n_real):
    if not a.noisy_cells:
        return None
    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    if a.max_train:
        train = train.iloc[rows].reset_index(drop=True)
    n_tot = n_real + (len(extra["Y"]) if extra is not None else 0)
    cw = np.ones((n_tot, len(COLS)), dtype=np.float32)
    nc = pd.read_csv(a.noisy_cells)
    pos = {str(i): k for k, i in enumerate(train["id"])}
    col = {c: j for j, c in enumerate(COLS)}
    n_set = 0
    for sid, lab in zip(nc["src_id"].astype(str), nc["nhan"]):
        if sid in pos and lab in col:
            j = col[lab]
            cw[pos[sid], j] = a.noisy_w; n_set += 1
            if extra is not None and "src_id" in extra:
                m = (extra["src_id"] == sid) & (extra["Y"][:, j] == float(train[lab].values[pos[sid]]))
                cw[n_real + np.where(m)[0], j] = a.noisy_w; n_set += int(m.sum())
    log(f"ô nhãn nghi nhiễu ({os.path.basename(a.noisy_cells)}): {len(nc)} ô gốc -> {n_set} ô (gồm bản viết lại) w={a.noisy_w}")
    return cw


def epoch_sets(tr, n_real, extra, f, epochs, extra_epochs, exclude_pair=None):
    if extra is None:
        return [tr] * epochs
    if exclude_pair is not None:
        f0, f1 = exclude_pair
        ex = n_real + np.flatnonzero((extra["src_fold"] != f0) & (extra["src_fold"] != f1))
    else:
        ex = n_real + extra_rows(extra, f)
    return [np.concatenate([tr, ex]) if ep < extra_epochs else tr for ep in range(epochs)]


def extra_rows(extra, f):
    return np.flatnonzero((extra["src_fold"] != f) & (extra["keep"][:, f] == 1))


def target_metadata(a, fold):
    meta = {"label_smoothing": a.label_smoothing, "soft_labels": None, "soft_alpha": a.soft_alpha,
            "lr": a.lr, "head_lr": a.head_lr, "warmup": a.warmup, "epochs": a.epochs}
    if a.noaccent_p:
        meta["noaccent_p"] = a.noaccent_p
    if a.rdrop_alpha:
        meta["rdrop_alpha"] = a.rdrop_alpha
    if a.awp_lr:
        meta.update(awp_lr=a.awp_lr, awp_eps=a.awp_eps, awp_start_epoch=a.awp_start_epoch)
    if a.swa_steps:
        meta["swa_steps"] = a.swa_steps
    if a.two_pass:
        meta["two_pass"] = True
    if a.aux_w:
        meta.update(aux_w=a.aux_w, aux_blend=a.aux_blend)
    if a.weak_w != 1.0:
        meta["weak_w"] = a.weak_w
    if a.r != 16:
        meta["r"] = a.r
    if a.dropout != 0.05:
        meta["dropout"] = a.dropout
    if a.noisy_cells:
        meta.update(noisy_cells=os.path.basename(a.noisy_cells),
                    noisy_cells_sha256=hashlib.sha256(Path(a.noisy_cells).read_bytes()).hexdigest(),
                    noisy_w=a.noisy_w)
    if a.exclude_folds:
        meta["exclude_folds"] = sorted(a.exclude_folds)
    if getattr(a, "holdout_ids", None):
        meta["holdout_sha256"] = hashlib.sha256(Path(a.holdout_ids).read_bytes()).hexdigest()
    if getattr(a, "va_nhan", None):
        meta["patch_md5"] = a.va_md5
    if a.extra:
        meta.update(extra=os.path.basename(a.extra), extra_sha256=hashlib.sha256(Path(a.extra).read_bytes()).hexdigest(),
                    extra_w=a.extra_w, extra_epochs=a.extra_epochs, extra_text=a.extra_text)
    if not a.soft_labels:
        return meta
    source = Path(a.soft_labels).resolve()
    path = source / f"nhan_mem_fold{fold}.npy" if source.is_dir() else source
    meta.update(soft_labels=path.name, soft_labels_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest_path = path.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") == "absa-soft-labels-v1":
            file_info = manifest["folds"][str(fold)]
            if (file_info["file"] != path.name or file_info["sha256"] != meta["soft_labels_sha256"]
                    or any(hashlib.sha256((Path(a.data) / name).read_bytes()).hexdigest() != digest
                           for name, digest in manifest["inputs"].items() if name in ("train.csv", "folds.csv"))):
                raise ValueError(f"Nhãn mềm, fold hoặc thứ tự train không khớp manifest: {path}")
            meta["soft_labels_mode"] = manifest["mode"]
    return meta


def make_training_targets(gold, fold_of, original_rows, fold, metadata, soft_source=None):
    alpha, eps = metadata["soft_alpha"], metadata["label_smoothing"]
    path = None
    if soft_source:
        src = Path(soft_source).resolve()
        path = src / f"nhan_mem_fold{fold}.npy" if src.is_dir() else src
    elif metadata["soft_labels"] is not None:
        path = Path(metadata["soft_labels"])
    if path is None and eps == 0:
        return gold
    train_rows = np.flatnonzero(fold_of != fold)
    target = gold.copy()
    if path is not None:
        soft = np.load(path, allow_pickle=False, mmap_mode="r")
        if not isinstance(soft, np.ndarray) or soft.shape != TRAIN_SHAPE or soft.dtype.kind not in "fiu":
            raise ValueError(f"{path}: cần mảng xác suất số thực có shape {TRAIN_SHAPE}.")
        prob = soft[original_rows[train_rows]]
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError(f"{path}: xác suất trên hàng train fold {fold} phải hữu hạn và thuộc [0,1].")
        if alpha:
            target[train_rows] = (1 - alpha) * gold[train_rows] + alpha * prob.astype(np.float32)
    if eps:
        scored = np.ix_(train_rows, SCORED)
        target[scored] = (1 - eps) * target[scored] + eps / 2
    return target


def f1_tuned(y, logits):
    p = sigmoid(logits)
    return absa_f1(y, enforce_nhac((p >= best_thresholds(y, p)).astype(int)))


def futility(a, y_va, va_rows, qwen_lg):
    import oof_ensemble
    from oof_ensemble import fit_predict
    z = []
    for m in BO4:
        z.append(np.load(os.path.join(a.bo4_dir, m, "oof_logits.npy"))[va_rows])
    z4 = np.stack(z, 1).astype(np.float64)
    z5 = np.concatenate([z4, qwen_lg[:, None, :].astype(np.float64)], 1)
    yi = y_va.astype(int)
    out = {}
    for name, zz, ms in [("bo4", z4, BO4), ("bo4_qwen", z5, BO4 + ["qwen"])]:
        oof_ensemble.FIXED_WEIGHTS = {m: 1 / len(ms) for m in ms}
        p, _ = fit_predict(zz, yi, zz, ms, "greedy", None, "bcts", 0.002)
        out[name] = absa_f1(yi, enforce_nhac((p >= best_thresholds(yi, p)).astype(int)))
    out["delta"] = out["bo4_qwen"] - out["bo4"]
    return out


def cost(a):
    return (time.time() - T0) / 3600 * a.gpu_price


HF_FAIL = []


def stop_machine(a, why):
    log(f"DỪNG: {why}")
    if HF_FAIL:
        log(f"KHÔNG tắt máy: có {len(HF_FAIL)} lần đẩy HF lỗi, kết quả chỉ còn trên máy này -> tải về trước đã")
        return
    if a.stop_at_end and os.environ.get("CONTAINER_ID"):
        time.sleep(5)
        os.system(f"vastai stop instance {os.environ['CONTAINER_ID']} --api-key {os.environ.get('CONTAINER_API_KEY', '')}")


def save_npy_atomic(path, arr):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def push_hf(a, msg, only_fold=None, allow_patterns=None):
    if not a.hf_repo:
        return
    from huggingface_hub import HfApi
    allow = allow_patterns
    if allow is None and only_fold is not None:
        allow = [f"fold{only_fold}/*", f"oof_logits_fold{only_fold}.npy", f"oof_logits_fold{only_fold}_bi_chan.npy",
                 f"log_fold{only_fold}.json", f"CHAN_fold{only_fold}.json", "config.json"]
    for k in range(3):
        try:
            HfApi().upload_folder(repo_id=a.hf_repo, folder_path=a.out, path_in_repo=f"outputs/{os.path.basename(a.out)}",
                                  revision=os.getenv("ABSA_HF_BRANCH"), commit_message=msg, allow_patterns=allow, ignore_patterns=["*.tmp", "*.tmp.*"])
            log(f"đã đẩy HF: {msg}")
            return True
        except Exception as e:
            log(f"đẩy HF lỗi lần {k + 1}: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(15 + 10 * k + (os.getpid() % 7))
    HF_FAIL.append(msg)
    if os.getenv("ABSA_HF_BRANCH"):
        raise RuntimeError(f"Không thể sao lưu HF: {msg}")
    return False


def check_hf(a):
    if not a.hf_repo or a.fake:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    who = api.whoami()["name"]
    for k in range(3):
        try:
            api.upload_file(path_or_fileobj=os.path.join(a.out, "config.json"), repo_id=a.hf_repo,
                            path_in_repo=f"outputs/{os.path.basename(a.out)}/config.json", revision=os.getenv("ABSA_HF_BRANCH"), commit_message=f"{a.run}: bắt đầu")
            log(f"HF ok (tài khoản {who}), đường dẫn outputs/{os.path.basename(a.out)}")
            return
        except Exception as e:
            if k == 2:
                raise
            log(f"check_hf thử lần {k + 1} lỗi: {type(e).__name__}: {str(e)[:150]}")
            time.sleep(10 + 10 * k + (os.getpid() % 5))


def write_json(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def chan_fold(a, f, hist, why, nhan):
    p = os.path.join(a.out, f"oof_logits_fold{f}.npy")
    if os.path.exists(p):
        os.replace(p, os.path.join(a.out, f"oof_logits_fold{f}_bi_chan.npy"))
    hist["bi_chan"] = why
    write_json(hist, os.path.join(a.out, f"log_fold{f}.json"))
    write_json({"fold": f, "ly_do": why}, os.path.join(a.out, f"CHAN_fold{f}.json"))
    push_hf(a, f"{a.run}: fold {f} DỪNG ({nhan})", only_fold=f)
    stop_machine(a, why)


def infer_oof(a):
    f = a.infer_oof
    d = os.path.join(a.out, f"fold{f}")
    tok, E, items, _, fold_of, _ = load_data(a, adapter_dir=d)
    if a.guideline_file and L.read_guideline(a.guideline_file) != E.guideline:
        raise ValueError("--guideline-file không khớp nội dung trong adapter.")
    va = np.where(fold_of == f)[0]
    t0 = time.time()
    model = load_infer(a, tok, d)
    t_load = time.time() - t0
    if not a.fake:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lg = L.predict(model, [items[i] for i in va], tok.pad_token_id, bs=a.infer_bs, amp_dtype=infer_amp(a))
    t_pred = time.time() - t0
    save_npy_atomic(os.path.join(a.out, f"oof_logits_fold{f}.npy"), lg)
    t_test = None
    tp = os.path.join(a.data, "test_blind.csv")
    if os.path.exists(tp) and not a.smoke and not a.fake and not a.no_test:
        te = E(preprocess(pd.read_csv(tp)["text"], normalize="unicode"))
        t0 = time.time()
        save_npy_atomic(os.path.join(a.out, f"test_logits_fold{f}.npy"),
                        L.predict(model, te, tok.pad_token_id, bs=a.infer_bs, amp_dtype=infer_amp(a)))
        t_test = round(time.time() - t0)
    import resource
    info = {"fold": f, "n_val": int(len(va)), "infer_dtype": a.infer_dtype, "giay_nap": round(t_load), "giay_suy_luan": round(t_pred), "giay_test_4090": t_test,
            "huu_han": bool(np.isfinite(lg).all()), "ram_cpu_dinh_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), 2),
            "vram_dinh_gb": None if a.fake else round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    print("INFER_JSON " + json.dumps(info), flush=True)


def run_infer_subprocess(a, f):
    cmd = [sys.executable, os.path.abspath(__file__), "--infer-oof", str(f), "--data", a.data, "--run", a.run,
           "--infer-dtype", a.infer_dtype, "--infer-bs", str(a.infer_bs)]
    cmd += (["--smoke"] if a.smoke else []) + (["--fake"] if a.fake else []) + (["--tok", a.tok] if a.tok else []) + \
           (["--max-train", str(a.max_train)] if a.max_train else []) + (["--no-test"] if a.no_test else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("INFER_JSON ")]
    if r.returncode != 0 or not lines:
        raise RuntimeError("nạp lại/suy luận OOF lỗi:\n" + r.stderr[-3000:])
    return json.loads(lines[-1][len("INFER_JSON "):])


def bernoulli_sym_kl(lg1, lg2):
    p1 = torch.sigmoid(lg1)
    p2 = torch.sigmoid(lg2)
    lp1, lnp1 = torch.nn.functional.logsigmoid(lg1), torch.nn.functional.logsigmoid(-lg1)
    lp2, lnp2 = torch.nn.functional.logsigmoid(lg2), torch.nn.functional.logsigmoid(-lg2)
    kl12 = p1 * (lp1 - lp2) + (1.0 - p1) * (lnp1 - lnp2)
    kl21 = p2 * (lp2 - lp1) + (1.0 - p2) * (lnp2 - lnp1)
    return 0.5 * (kl12 + kl21)


class LoRAAWP:

    def __init__(self, model, adv_lr=5e-5, adv_eps=1e-2):
        self.model, self.adv_lr, self.adv_eps, self.backup = model, adv_lr, adv_eps, {}

    @torch.no_grad()
    def perturb(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None and p.ndim >= 2:
                g = p.grad.norm()
                if g == 0 or not torch.isfinite(g):
                    continue
                self.backup[n] = p.detach().clone()
                p.add_(self.adv_lr * p.grad / (g + 1e-6) * (p.norm() + 1e-6))
                b = self.backup[n]
                e = self.adv_eps * b.abs().clamp_min(1e-6)
                p.copy_(torch.minimum(torch.maximum(p, b - e), b + e))

    @torch.no_grad()
    def restore(self):
        for n, p in self.model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


def train_fold(a, tok, items, Y, fold_of, f, targets=None, extra=None, items_na=None, cw_all=None, exclude_pair=None, holdout=None):
    dev = device(a)
    t_fold = time.time()
    seed_off = (exclude_pair[0] * 10 + exclude_pair[1]) if exclude_pair is not None else f
    torch.manual_seed(a.seed + seed_off); np.random.seed(a.seed + seed_off)
    if exclude_pair is not None:
        f0, f1 = exclude_pair
        tr = np.where((fold_of != f0) & (fold_of != f1))[0]
        va = np.where((fold_of == f0) | (fold_of == f1))[0]
    else:
        tr = np.where(fold_of != f)[0]
        va = np.where(fold_of == f)[0]
    if holdout is not None:
        tr = tr[~holdout[tr]]
        va = va[~holdout[va]]
    n_real = len(items)
    targets = Y if targets is None else targets
    hard_Y = Y
    sw = None
    ep_sets = [tr] * a.epochs
    if extra is not None:
        n = len(items)
        items = list(items) + list(extra["items"])
        targets = np.concatenate([targets, extra["Y"]]).astype(np.float32)
        hard_Y = np.concatenate([Y, extra["Y"]]).astype(np.float32)
        sw = np.concatenate([np.ones(n, np.float32), np.full(len(extra["Y"]), a.extra_w, np.float32)])
        ep_sets = epoch_sets(tr, n, extra, f, a.epochs, a.extra_epochs, exclude_pair=exclude_pair)
    model, info = build_train_model(a, tok)
    aux_prior = None
    if getattr(model.head, "use_aux", False):
        st = aux_targets(torch.from_numpy(Y[tr])).numpy()
        aux_prior = np.array([[(st[:, k] == c).mean() for c in range(5)] for k in range(7)], dtype=np.float64)
    model.head.init_bias(Y[tr].mean(0), aux_prior=aux_prior)
    model.head.to(dev)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr, "weight_decay": 0.0},
                             {"params": list(model.head.parameters()), "lr": a.head_lr, "weight_decay": 0.01}])
    spe = len(ep_sets[0]) // a.bs
    steps_per_ep = [len(s) // a.bs for s in ep_sets]
    total = a.smoke_fix + a.smoke_steps if a.smoke else sum(steps_per_ep)
    from transformers import get_cosine_schedule_with_warmup
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(a.warmup * total)), total)
    WEAK4 = {"vi_tri_che", "gia_tri_che", "tien_nghi_khen", "tien_nghi_che"}
    w = torch.tensor([a.nhac_w if c.endswith("_nhac") else (a.weak_w if c in WEAK4 else 1.0) for c in COLS], device=dev)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(a.seed + 1000 + seed_off)
    lens = np.array([len(items[i][0]) for i in range(len(items))])
    tag_name = f"exclude_{exclude_pair[0]}_{exclude_pair[1]}" if exclude_pair is not None else f"fold {f}"
    hist = {"fold": f if exclude_pair is None else list(exclude_pair), "n_train": int(len(tr)), "n_val": int(len(va)),
            "steps_per_epoch": spe, "total_steps": total, "n_extra": int(len(ep_sets[0]) - len(tr)),
            "steps_moi_epoch": steps_per_ep,
            "load_info": {k: (v[:20] if isinstance(v, list) else v) for k, v in info.items()},
            "n_lora_params": int(sum(p.numel() for p in lora)), "loss": [], "gates": {}}
    log(f"{tag_name}: train {len(tr)} + sinh {hist['n_extra']}, val {len(va)}, bước/epoch {steps_per_ep}, tổng {total} bước, LoRA {hist['n_lora_params']:,} tham số")
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.0) if (a.train_dtype == "fp16" and not a.fake) else None
    awp = LoRAAWP(model, a.awp_lr, a.awp_eps) if a.awp_lr > 0 else None
    swa_marks, swa_sum, swa_n = set(), None, 0
    if a.swa_steps > 0 and not a.smoke and steps_per_ep[-1] >= 2:
        last_start = total - steps_per_ep[-1]
        win_start = last_start + steps_per_ep[-1] // 2
        swa_marks = {total} if a.swa_steps == 1 else set(int(x) for x in np.linspace(win_start, total, a.swa_steps))
        log(f"{tag_name}: bật SWA tại {len(swa_marks)} mốc bước cuối {sorted(swa_marks)}")

    def mb_loss(mb, ids, mask, pos, w_sum, batch_len, use_rdrop=True):
        use_aux = getattr(model.head, "use_aux", False) and a.aux_w > 0
        with amp(a):
            if use_aux:
                out, aux = model(ids, mask, pos, return_aux=True)
            else:
                out, aux = model(ids, mask, pos), None
        y_t = torch.from_numpy(targets[mb]).to(dev)
        cw_t = torch.from_numpy(cw_all[mb]).to(dev) if cw_all is not None else None
        l_mat = bce(out.float(), y_t) * w
        if cw_t is not None:
            l_mat = l_mat * cw_t
        if use_aux:
            y_aux = aux_targets(torch.from_numpy(hard_Y[mb]).to(dev))
            l_aux = torch.nn.functional.cross_entropy(
                aux.float().reshape(-1, 5), y_aux.reshape(-1), reduction="none",
                label_smoothing=a.label_smoothing).view(-1, 7).mean(1)
        if use_rdrop and a.rdrop_alpha > 0:
            with amp(a):
                if use_aux:
                    out2, aux2 = model(ids, mask, pos, return_aux=True)
                else:
                    out2, aux2 = model(ids, mask, pos), None
            l_mat2 = bce(out2.float(), y_t) * w
            if cw_t is not None:
                l_mat2 = l_mat2 * cw_t
            kl = bernoulli_sym_kl(out.float(), out2.float()) * w
            if cw_t is not None:
                kl = kl * cw_t
            l_row = 0.5 * (l_mat.mean(1) + l_mat2.mean(1)) + a.rdrop_alpha * kl.mean(1)
            if use_aux:
                l_aux2 = torch.nn.functional.cross_entropy(
                    aux2.float().reshape(-1, 5), y_aux.reshape(-1), reduction="none",
                    label_smoothing=a.label_smoothing).view(-1, 7).mean(1)
                l_row = l_row + a.aux_w * 0.5 * (l_aux + l_aux2)
        else:
            l_row = l_mat.mean(1) + (a.aux_w * l_aux if use_aux else 0.0)
        if sw is None:
            return l_row.sum() / batch_len
        return (l_row * torch.from_numpy(sw[mb]).to(dev)).sum() / w_sum

    def one_step(b, ep_idx=0):
        b = b[np.argsort(-lens[b], kind="stable")]
        tot = 0.0
        w_sum = float(sw[b].sum()) if sw is not None else None
        cached = []
        for k in range(0, len(b), a.micro):
            mb = b[k:k + a.micro]
            batch_items = [items_na[i] if (items_na is not None and i < n_real and rng.random() < a.noaccent_p) else items[i] for i in mb]
            ids, mask, pos = [t.to(dev) for t in L.collate(batch_items, tok.pad_token_id)]
            lb = mb_loss(mb, ids, mask, pos, w_sum, len(b), use_rdrop=True)
            (scaler.scale(lb) if scaler is not None else lb).backward()
            tot += float(lb.detach())
            if awp is not None and ep_idx >= a.awp_start_epoch:
                cached.append((mb, ids, mask, pos))
        if np.isfinite(tot):
            if awp is not None and ep_idx >= a.awp_start_epoch:
                grads_ok = all(torch.isfinite(p.grad).all() for g in opt.param_groups for p in g["params"] if p.grad is not None)
                if grads_ok:
                    awp.perturb()
                    for mb, ids, mask, pos in cached:
                        lb_adv = mb_loss(mb, ids, mask, pos, w_sum, len(b), use_rdrop=False)
                        (scaler.scale(lb_adv) if scaler is not None else lb_adv).backward()
                    awp.restore()
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            if scaler is not None:
                scale_before = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= scale_before:
                    sch.step()
            else:
                opt.step(); sch.step()
        opt.zero_grad(set_to_none=True)
        if not a.fake:
            torch.cuda.synchronize()
        return tot

    model.train()
    if a.smoke:
        longest = tr[np.argsort(-lens[tr], kind="stable")[:a.bs]]
        rand = rng.permutation(tr)
        fixed, t_rand = [], []
        for st in range(total):
            b = longest if st < a.smoke_fix else rand[(st - a.smoke_fix) * a.bs:(st - a.smoke_fix + 1) * a.bs]
            ts = time.time()
            tot = one_step(b, ep_idx=0)
            if not np.isfinite(tot):
                return model, hist, f"loss NaN/Inf ở bước smoke {st + 1}"
            if st < a.smoke_fix:
                fixed.append(tot)
            else:
                t_rand.append(time.time() - ts)
            vr = "" if a.fake else f" | VRAM đỉnh {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB"
            log(f"smoke bước {st + 1}/{total} ({'1 batch cố định' if st < a.smoke_fix else 'ngẫu nhiên'}) loss {tot:.4f} "
                f"| {time.time() - ts:.2f}s{vr}")
        hist["smoke_loss_batch_co_dinh"] = [round(x, 4) for x in fixed]
        hist["sec_per_step"] = round(float(np.mean(t_rand[2:] if len(t_rand) > 2 else t_rand)), 3)
        if fixed[-1] >= 0.7 * fixed[0]:
            return model, hist, f"không học thuộc được 1 batch: loss {fixed[0]:.4f} -> {fixed[-1]:.4f}"
        return model, hist, None
    step, recent, t_steps = 0, [], []
    q_mark = max(1, spe // 4)
    loss_q = None
    for ep in range(a.epochs):
        perm = rng.permutation(ep_sets[ep])
        for s in range(len(ep_sets[ep]) // a.bs):
            if step >= total:
                break
            ts = time.time()
            tot = one_step(perm[s * a.bs:(s + 1) * a.bs], ep_idx=ep)
            if not np.isfinite(tot):
                hist["gates"]["nan"] = step
                return model, hist, "loss NaN/Inf"
            step += 1
            if step in swa_marks:
                if swa_sum is None:
                    swa_sum = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
                else:
                    for n, p in model.named_parameters():
                        if p.requires_grad:
                            swa_sum[n].add_(p.detach().float().cpu())
                swa_n += 1
            recent.append(tot); recent = recent[-20:]
            t_steps.append(time.time() - ts)
            if step % 10 == 0 or step == total:
                hist["loss"].append([step, round(float(np.mean(recent)), 4)])
                spd = np.mean(t_steps[3:]) if len(t_steps) > 3 else np.mean(t_steps)
                vr = "" if a.fake else f" | VRAM đỉnh {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB"
                log(f"{tag_name} ep {ep + 1} bước {step}/{total} | loss {np.mean(recent):.4f} | {spd:.2f}s/bước{vr} | đã tiêu ~{cost(a):.2f} USD")
            if cost(a) > a.max_usd:
                return model, hist, f"vượt trần chi {a.max_usd} USD"
            if step == q_mark:
                loss_q = float(np.mean(recent))
        hist["sec_per_step"] = round(float(np.mean(t_steps[3:] if len(t_steps) > 3 else t_steps)), 3)
        if ep == 0:
            loss_e1 = float(np.mean(recent))
            hist["gates"]["loss_quarter"], hist["gates"]["loss_epoch1"] = loss_q, loss_e1
            lg = L.predict(model, [items[i] for i in va], tok.pad_token_id, bs=a.infer_bs, amp_dtype=None if a.fake else (torch.float16 if a.train_dtype == "fp16" else torch.bfloat16))
            f1 = f1_tuned(Y[va], lg)
            hist["gates"]["f1_val_epoch1_theo_doi"] = round(f1, 4)
            log(f"{tag_name} hết epoch 1: loss 1/4 epoch {loss_q:.4f} -> {loss_e1:.4f} | F1 val (ngưỡng tối ưu, chỉ theo dõi) {f1:.4f}")
            model.train()
            if enforce(a) and exclude_pair is None and f == a.folds[0] and loss_q is not None and loss_e1 >= loss_q:
                return model, hist, "loss cuối epoch 1 không giảm so với 1/4 epoch"
            if enforce(a) and exclude_pair is None and f == a.folds[0] and f1 < 0.80:
                return model, hist, f"F1 val cuối epoch 1 = {f1:.4f} < 0,80"
    if swa_n > 0:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in swa_sum:
                    p.copy_((swa_sum[n] / swa_n).to(device=p.device, dtype=p.dtype))
        hist["swa_n"] = swa_n
        log(f"{tag_name}: đã nạp trọng số SWA trung bình từ {swa_n} mốc cuối")
    hist["train_minutes"] = round((time.time() - t_fold) / 60, 1)
    return model, hist, None


def main():
    a = get_args()
    if a.infer_oof is not None:
        return infer_oof(a)
    os.makedirs(a.out, exist_ok=True)
    import transformers
    env = {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0]}
    if not a.fake:
        import peft, bitsandbytes
        env.update(peft=peft.__version__, bitsandbytes=bitsandbytes.__version__, gpu=torch.cuda.get_device_name(0))
        free = os.statvfs(a.data).f_bavail * os.statvfs(a.data).f_frsize / 2 ** 30
        env["disk_free_gb"] = round(free, 1)
        assert free >= a.min_disk_gb, f"ổ đĩa còn {free:.1f}GB < {a.min_disk_gb}GB"
    log("môi trường", json.dumps(env, ensure_ascii=False))
    if not a.no_gates and not a.smoke and not a.no_futility:
        miss = [m for m in BO4 if not os.path.exists(os.path.join(a.bo4_dir, m, "oof_logits.npy"))]
        assert not miss, f"thiếu OOF bộ 4 trong {a.bo4_dir}: {miss}"
    tok, E, items, Y, fold_of, rows = load_data(a)
    holdout = np.zeros(len(rows), dtype=bool)
    if a.holdout_ids:
        from va_nhan import doc_id_holdout
        train_ids = pd.read_csv(os.path.join(a.data, "train.csv"), usecols=["id"])["id"]
        holdout = train_ids.isin(doc_id_holdout(a.holdout_ids, train_ids)).to_numpy()[rows]
    extra = load_extra(a, E)
    items_na = load_noaccent_items(a, E, rows)
    cw_all = build_cell_weights(a, rows, extra, len(items))
    if a.exclude_folds is not None:
        f0, f1 = sorted(a.exclude_folds)
        assert f0 != f1 and 0 <= f0 < f1 <= 4, f"--exclude-folds không hợp lệ: {a.exclude_folds}"
        pair_dir = os.path.join(a.out, f"exclude_{f0}_{f1}")
        oof_pair_path = os.path.join(pair_dir, "oof_logits.npy")
        os.makedirs(pair_dir, exist_ok=True)
        if os.path.exists(oof_pair_path):
            log(f"exclude_{f0}_{f1} đã có OOF, bỏ qua")
            return
        model, hist, fail = train_fold(a, tok, items, Y, fold_of, f0, Y, extra, items_na, cw_all, exclude_pair=(f0, f1), holdout=holdout)
        if fail:
            write_json(hist, os.path.join(pair_dir, "log.json"))
            log(f"DỪNG exclude_{f0}_{f1}: {fail}"); sys.exit(2)
        va = np.where((fold_of == f0) | (fold_of == f1))[0]
        lg = L.predict(model, [items[i] for i in va], tok.pad_token_id, bs=a.infer_bs,
                       amp_dtype=None if a.fake else (torch.float16 if a.train_dtype == "fp16" else torch.bfloat16))
        oof_pair = np.full(Y.shape, np.nan, dtype=np.float32)
        oof_pair[va] = lg
        assert np.isfinite(oof_pair[va]).all()
        save_npy_atomic(oof_pair_path, oof_pair)
        hist["f1_val_pair_theo_doi"] = round(f1_tuned(Y[va][~holdout[va]], lg[~holdout[va]]), 4)
        write_json(hist, os.path.join(pair_dir, "log.json"))
        log(f"exclude_{f0}_{f1} xong | F1 val cặp ({len(va)} mẫu): {hist['f1_val_pair_theo_doi']}")
        if a.hf_repo and not a.fake:
            from huggingface_hub import HfApi
            for k in range(3):
                try:
                    HfApi().upload_folder(repo_id=a.hf_repo, folder_path=pair_dir,
                                          path_in_repo=f"outputs/{os.path.basename(a.out)}/exclude_{f0}_{f1}",
                                          commit_message=f"{a.run}: exclude_{f0}_{f1} xong", ignore_patterns=["*.tmp", "*.tmp.*"])
                    log(f"đã đẩy HF: outputs/{os.path.basename(a.out)}/exclude_{f0}_{f1}")
                    break
                except Exception as e:
                    log(f"đẩy HF exclude_{f0}_{f1} lỗi lần {k + 1}: {type(e).__name__}: {str(e)[:150]}")
                    time.sleep(15 + 10 * k + (os.getpid() % 7))
        return
    folds = [a.folds[0]] if a.smoke else a.folds
    guideline_meta = E.guideline_metadata()
    target_configs = {f: target_metadata(a, f) for f in folds}
    target_arrays = {f: make_training_targets(Y, fold_of, rows, f, settings, soft_source=a.soft_labels)
                     for f, settings in target_configs.items()}
    if not a.smoke:
        chan = sorted(Path(a.out).glob("CHAN_fold*.json"))
        if chan:
            raise SystemExit(f"Run {a.run} đã bị cổng chặn ({', '.join(p.name for p in chan)}): không chạy tiếp. Chọn --run khác.")
        for f in range(5):
            if os.path.exists(os.path.join(a.out, f"oof_logits_fold{f}.npy")):
                folder = Path(a.out) / f"fold{f}"
                adapter = L.Encoder.from_adapter(tok, folder)
                if adapter.guideline_metadata() != guideline_meta:
                    raise ValueError(f"Prompt của fold {f} khác run hiện tại. Chọn --run khác.")
                path = folder / "absa_meta.json"
                saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                current = target_configs[f] if f in target_configs else target_metadata(a, f)
                if ("training_targets" in saved and saved["training_targets"] != current
                        or "training_targets" not in saved and (a.soft_labels or a.label_smoothing)):
                    raise ValueError(f"Cấu hình target hoặc lịch train của fold {f} khác run hiện tại. Chọn --run khác.")
    cfg_path = os.path.join(a.out, "config.json")
    if 0 in folds or not os.path.exists(cfg_path):
        write_json({"args": vars(a), "env": env, "encoder": E.describe(), "lora_targets": L.LORA_TARGETS,
                    "skip_quant": L.SKIP_QUANT, "model": L.PRESET, "training_targets": target_configs}, cfg_path)
    check_hf(a)
    summary = {}
    for f in folds:
        if not a.smoke and list(Path(a.out).glob("CHAN_fold*.json")):
            log(f"fold {f}: phát hiện dấu chặn CHAN_fold*.json từ tiến trình khác -> dừng sớm tiết kiệm GPU")
            sys.exit(4)
        if os.path.exists(os.path.join(a.out, f"oof_logits_fold{f}.npy")) and not a.smoke:
            if os.getenv("ABSA_HF_BRANCH"):
                push_hf(a, f"{a.run}: xác nhận lại fold {f}", only_fold=f)
            log(f"fold {f} đã có OOF, bỏ qua"); continue
        settings = target_configs[f]
        model, hist, fail = train_fold(a, tok, items, Y, fold_of, f, target_arrays[f], extra, items_na, cw_all, holdout=holdout)
        d = os.path.join(a.out, f"fold{f}")
        if fail:
            write_json(hist, os.path.join(a.out, f"log_fold{f}.json"))
            push_hf(a, f"{a.run}: fold {f} DỪNG ({fail})", only_fold=f)
            if not a.smoke:
                stop_machine(a, fail)
            log(f"DỪNG: {fail}")
            sys.exit(2)
        save_fold(a, model, d, {"fold": f, "seed": a.seed, "epochs": a.epochs, **guideline_meta,
                                "training_targets": settings})
        del model
        gc.collect()
        if not a.fake:
            torch.cuda.empty_cache()
        inf = run_infer_subprocess(a, f)
        hist["infer"] = inf
        va = np.where(fold_of == f)[0]
        lg = np.load(os.path.join(a.out, f"oof_logits_fold{f}.npy"))
        hist["f1_val_theo_doi"] = round(f1_tuned(Y[va][~holdout[va]], lg[~holdout[va]]), 4) if np.isfinite(lg).all() else None
        log(f"fold {f}: nạp lại {inf['infer_dtype']} xong ({inf['giay_nap']}s nạp, {inf['giay_suy_luan']}s suy luận, "
            f"RAM CPU đỉnh {inf['ram_cpu_dinh_gb']}GB) | F1 val (ngưỡng tối ưu, theo dõi) {hist['f1_val_theo_doi']}")
        if a.smoke:
            per_fold_min = sum(hist["steps_moi_epoch"]) * hist["sec_per_step"] / 60 + (inf["giay_nap"] + 3 * inf["giay_suy_luan"]) / 60 + 4
            est = {"giay_moi_buoc": hist["sec_per_step"], "phut_moi_fold": round(per_fold_min, 1),
                   "gio_5_fold": round(per_fold_min * 5 / 60, 2), "usd_5_fold": round(per_fold_min * 5 / 60 * a.gpu_price, 2),
                   "vram_dinh_gb": None if a.fake else round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
            hist["uoc_tinh"] = est
            write_json(hist, os.path.join(a.out, "smoke.json"))
            log("SMOKE_OK " + json.dumps(est, ensure_ascii=False))
            push_hf(a, f"{a.run}: smoke 4090")
            return
        if f == 0 and a.min_f1_fold0 and hist["f1_val_theo_doi"] is not None and hist["f1_val_theo_doi"] < a.min_f1_fold0 \
                and enforce(a):
            chan_fold(a, f, hist, f"F1 fold 0 = {hist['f1_val_theo_doi']:.4f} < {a.min_f1_fold0}", "cắt lỗ")
            sys.exit(4)
        if f == a.folds[0] and not a.no_gates and not a.no_futility:
            fu = futility(a, Y[va][~holdout[va]], rows[va][~holdout[va]], lg[~holdout[va]])
            hist["gates"]["vo_vong"] = {k: round(v, 5) for k, v in fu.items()}
            log(f"fold {f} cổng vô vọng: bộ 4 {fu['bo4']:.4f} | bộ 4 + Qwen {fu['bo4_qwen']:.4f} | Δ {fu['delta']:+.4f}")
            if fu["delta"] <= -0.002 and enforce(a):
                chan_fold(a, f, hist, f"vô vọng: Δ = {fu['delta']:+.4f} ≤ -0,002", "vô vọng")
                sys.exit(3)
        write_json(hist, os.path.join(a.out, f"log_fold{f}.json"))
        summary[f] = hist["f1_val_theo_doi"]
        push_hf(a, f"{a.run}: fold {f} xong", only_fold=f)
    paths = [os.path.join(a.out, f"oof_logits_fold{f}.npy") for f in range(5)]
    if not a.no_merge_oof and all(os.path.exists(p) for p in paths):
        oof = np.zeros(Y.shape, np.float32)
        for f in range(5):
            oof[fold_of == f] = np.load(paths[f])
        save_npy_atomic(os.path.join(a.out, "oof_logits.npy"), oof)
        log(f"OOF 5 fold: F1 (ngưỡng tối ưu, theo dõi) {f1_tuned(Y[~holdout], oof[~holdout]):.4f}")
        push_hf(a, f"{a.run}: đủ 5 fold", allow_patterns=["oof_logits.npy", "config.json"])
    if a.require_hf_success and (HF_FAIL or not all(os.path.exists(p) for p in paths)):
        raise SystemExit("Run chưa đủ 5 fold hoặc có lượt đẩy HF thất bại. Máy vẫn chạy.")
    stop_machine(a, "xong")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:
        import traceback
        traceback.print_exc()
        a_ = get_args()
        if a_.infer_oof is None:
            os.makedirs(a_.out, exist_ok=True)
            with open(os.path.join(a_.out, "LOI.txt"), "w", encoding="utf-8") as f_:
                f_.write(traceback.format_exc())
            push_hf(a_, f"{a_.run}: LỖI {type(e).__name__}", allow_patterns=["LOI.txt"])
            log(f"LỖI {type(e).__name__}: KHÔNG tắt máy; sửa rồi chạy lại (fold đã xong sẽ được bỏ qua)")
        sys.exit(1)
