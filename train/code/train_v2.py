import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, json, math, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from absa_lib import (COLS, AWP, EMA, absa_f1, aux_targets, best_thresholds, build_model, collate_ids, encode,
                      enforce_nhac, llrd_param_groups, load_checkpoint, predict, preprocess, remove_diacritics,
                      save_checkpoint, save_json, seed_everything, sigmoid)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace")
    ap.add_argument("--model", default="uitnlp/CafeBERT")
    ap.add_argument("--run", required=True, help="tên thư mục đầu ra, nên kèm seed: cafebert_v2_s42")
    ap.add_argument("--arch", default="v2", choices=["v1", "v2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"], help="số fold và/hoặc 'full'")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--llrd", type=float, default=0.9, help="1 = tắt")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1, help="tích lũy gradient (vd --bs 8 --grad-accum 2 = batch hiệu dụng 16, tiết kiệm VRAM T4)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--head-len", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--nhac-w", type=float, default=0.5)
    ap.add_argument("--weak-w", type=float, default=1.0,
                    help="trọng số loss cho 4 nhãn yếu nhất (vi_tri_che, gia_tri_che, tien_nghi_khen/che; 1.0 = tắt)")
    ap.add_argument("--ema", type=float, default=0.995, help="0 = tắt")
    ap.add_argument("--ema-start", type=int, default=1, help="epoch (từ 0) bắt đầu EMA")
    ap.add_argument("--awp-lr", type=float, default=1e-4, help="0 = tắt")
    ap.add_argument("--awp-eps", type=float, default=1e-2)
    ap.add_argument("--awp-start", type=int, default=1)
    ap.add_argument("--msd", type=int, default=5, help="số mẫu dropout, 1 = tắt")
    ap.add_argument("--aux-w", type=float, default=0.3, help="trọng số loss head 5 trạng thái, 0 = tắt")
    ap.add_argument("--aux-blend", type=float, default=0.3, help="kết hợp xác suất head phụ vào đầu ra")
    ap.add_argument("--noaccent-p", type=float, default=0.1)
    ap.add_argument("--normalize", default="unicode", choices=["none", "unicode", "full"],
                    help="unicode: chỉ chuẩn hoá chính tả (an toàn); full: + teencode")
    ap.add_argument("--reinit-layers", type=int, default=0, help="khởi tạo lại k lớp trên cùng (Zhang 2021)")
    ap.add_argument("--lora-r", type=int, default=0, help=">0: đóng băng encoder, chỉ train LoRA (model rất lớn, vd XLM-R-XL)")
    ap.add_argument("--lora-alpha", type=int, default=0, help="0 = 2*r")
    ap.add_argument("--base-dtype", default=None, choices=[None, "bf16", "fp32"], help="dtype nạp encoder gốc (LoRA: bf16)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing để vừa VRAM")
    ap.add_argument("--soft-labels", default=None, help="file .npy (n_train, 21) xác suất OOF của ensemble -> tự chưng cất")
    ap.add_argument("--soft-alpha", type=float, default=0.3, help="nhãn = (1-a)*gold + a*soft")
    ap.add_argument("--segment", nargs="?", const="underthesea", default=False,
                    help="tách từ cho PhoBERT: --segment (underthesea) hoặc --segment vncorenlp (RDRSegmenter, như lúc pretrain)")
    ap.add_argument("--layer-mix", action="store_true")
    ap.add_argument("--cross-aspect", action="store_true", help="lớp tự chú ý giữa 7 khía cạnh (Tran & Tran 2026)")
    ap.add_argument("--no-desc-init", action="store_true")
    ap.add_argument("--extra", default=None, help="du_lieu_them.csv (chỉ cộng vào phần train)")
    ap.add_argument("--va-nhan", default=None, help="file vá nhãn train theo quy ước đề (code/va_nhan.py); áp cho train lẫn OOF")
    ap.add_argument("--holdout-ids", help="CSV cột id, loại khỏi mọi fold train và dữ liệu sinh có nguồn tương ứng")
    ap.add_argument("--va-md5", default=None, help="MD5 bắt buộc của file --va-nhan")
    ap.add_argument("--extra-w", type=float, default=1.0, help="trọng số loss của mỗi câu dữ liệu thêm (câu thật = 1)")
    ap.add_argument("--extra-epochs", type=int, default=0,
                    help=">0: chỉ dùng dữ liệu thêm ở k epoch đầu, các epoch sau chỉ học dữ liệu thật (0 = mọi epoch)")
    ap.add_argument("--noisy-cells", default=None,
                    help="csv src_id,nhan: ô nhãn train nghi nhiễu (2 LLM độc lập cùng chỉ ra) -> nhân trọng số loss --noisy-w")
    ap.add_argument("--noisy-w", type=float, default=0.0)
    ap.add_argument("--save-models", type=int, default=1)
    ap.add_argument("--hf-repo", default=None, help="đẩy checkpoint + OOF của từng fold lên HF ngay khi xong")
    ap.add_argument("--no-merge-oof", action="store_true", help="không tự gộp oof_logits.npy (dùng khi chạy song song 2 GPU)")
    ap.add_argument("--gpu-price", type=float, default=0.465)
    ap.add_argument("--max-train", type=int, default=0, help="chỉ để chạy thử nhanh")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def main():
    a = get_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    out_dir = os.path.join(a.data, "outputs", a.run)
    os.makedirs(out_dir, exist_ok=True)
    if a.arch == "v1":
        a.msd, a.aux_w, a.aux_blend, a.layer_mix, a.no_desc_init, a.reinit_layers = 1, 0.0, 0.0, False, True, 0

    cfg = {"arch": a.arch, "model_name": a.model, "normalize": a.normalize, "segment": a.segment, "reinit_layers": a.reinit_layers,
           "lora_r": a.lora_r, "lora_alpha": a.lora_alpha or 2 * a.lora_r, "base_dtype": a.base_dtype, "grad_ckpt": a.grad_ckpt,
           "max_len": a.max_len, "head_len": a.head_len, "msd": a.msd, "layer_mix": a.layer_mix,
           "cross_aspect": a.cross_aspect, "aux_blend": a.aux_blend, "seed": a.seed, "train_args": vars(a)}
    cfg_path = os.path.join(out_dir, "config.json")
    if "0" in a.folds or not os.path.exists(cfg_path):
        tmp_cfg = f"{cfg_path}.tmp.{os.getpid()}"
        save_json(cfg, tmp_cfg)
        os.replace(tmp_cfg, cfg_path)

    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    if a.va_nhan:
        from va_nhan import ap_va
        train = ap_va(train, a.va_nhan, md5=a.va_md5)
    tp = os.path.join(a.data, "test_blind.csv")
    test = pd.read_csv(tp) if os.path.exists(tp) else None
    if test is None:
        print("KHÔNG có test_blind.csv: chỉ train + OOF, bỏ qua dự đoán test")
    folds = pd.read_csv(os.path.join(a.data, "folds.csv"))
    train = train.merge(folds, on="id", how="left")
    assert train["fold"].notna().all() and [c for c in train.columns if c.endswith(("_nhac", "_khen", "_che"))] == COLS
    held_ids = set()
    if a.holdout_ids:
        from va_nhan import doc_id_holdout
        held_ids = doc_id_holdout(a.holdout_ids, train.id)
    if a.max_train:
        train = train.iloc[:a.max_train].reset_index(drop=True)
    holdout = train.id.isin(held_ids).to_numpy()
    Y = train[COLS].values.astype(np.float32)
    extra = None
    if a.extra:
        extra = pd.read_csv(a.extra)
        assert all(c in extra.columns for c in COLS), "du_lieu_them.csv phải có text + 21 cột nhãn"
        if held_ids:
            extra = extra.loc[~extra.src_id.isin(held_ids)].reset_index(drop=True)
        print(f"Dữ liệu thêm: {len(extra)} dòng (chỉ dùng trong phần train"
              + (", lọc theo src_fold" if "src_fold" in extra.columns else "") + ")")

    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    kw = dict(normalize=a.normalize, segment=a.segment)
    tr_txt = preprocess(train["text"], **kw)
    te_txt = preprocess(test["text"], **kw) if test is not None else []
    ex_txt = preprocess(extra["text"], **kw) if extra is not None else []
    enc_tr = encode(tok, tr_txt + ex_txt, a.max_len, a.head_len)
    enc_te = encode(tok, te_txt, a.max_len, a.head_len) if te_txt else []
    enc_tr_na = encode(tok, [remove_diacritics(t) for t in tr_txt + ex_txt], a.max_len, a.head_len) if a.noaccent_p > 0 else None
    Y_tgt = Y
    soft_dir = None
    if a.soft_labels:
        if os.path.isdir(a.soft_labels):
            soft_dir = a.soft_labels
            print(f"Nhãn mềm theo thư mục sạch từng fold: {soft_dir} (alpha={a.soft_alpha})")
        else:
            soft = np.load(a.soft_labels).astype(np.float32)
            assert soft.shape == Y.shape, soft.shape
            Y_tgt = (1 - a.soft_alpha) * Y + a.soft_alpha * soft
            print(f"Nhãn mềm: alpha={a.soft_alpha}")
    Y_all = np.concatenate([Y_tgt, extra[COLS].values.astype(np.float32)]) if extra is not None else Y_tgt
    n_tr = len(train)
    lens = np.array([len(x) for x in enc_tr[:n_tr]])
    print(f"Tiền xử lý {time.time() - t0:.0f}s | token trung vị {np.median(lens):.0f}, p99 {np.percentile(lens, 99):.0f}, "
          f"> {a.max_len}: {(lens > a.max_len).mean():.2%} (head+tail)")

    WEAK4 = {"vi_tri_che", "gia_tri_che", "tien_nghi_khen", "tien_nghi_che"}
    w_col = torch.tensor([a.nhac_w if c.endswith("_nhac") else (a.weak_w if c in WEAK4 else 1.0) for c in COLS], device=device)
    bce, ce = nn.BCEWithLogitsLoss(reduction="none"), nn.CrossEntropyLoss()

    sw_all = np.ones(len(Y_all), np.float32)
    sw_all[len(train):] = a.extra_w

    cw_all = np.ones_like(Y_all, dtype=np.float32)
    if a.noisy_cells:
        nc = pd.read_csv(a.noisy_cells)
        pos = {i: k for k, i in enumerate(train["id"])}
        col = {c: j for j, c in enumerate(COLS)}
        n_set = 0
        for sid, lab in zip(nc["src_id"], nc["nhan"]):
            if sid in pos:
                cw_all[pos[sid], col[lab]] = a.noisy_w; n_set += 1
                if extra is not None and "src_id" in extra.columns:
                    m = (extra["src_id"].values == sid) & (extra[lab].values == train[lab].values[pos[sid]])
                    cw_all[n_tr + np.where(m)[0], col[lab]] = a.noisy_w; n_set += int(m.sum())
        print(f"Ô nhãn nghi nhiễu: {len(nc)} ô train -> {n_set} ô (gồm bản viết lại) trọng số {a.noisy_w}")
    use_cw = a.noisy_cells is not None

    def loss_fn(main, aux, y, sw=None, cw=None):
        l = bce(main.float(), y) * w_col
        if cw is not None:
            l = l * cw
        l_row = l.mean(1)
        if a.aux_w > 0 and aux is not None:
            l_aux = nn.functional.cross_entropy(aux.float().reshape(-1, 5), aux_targets(y).reshape(-1),
                                                reduction="none").reshape(len(y), -1)
            if cw is not None:
                l_aux = l_aux * cw.view(len(y), 7, 3).min(2).values
            l_row = l_row + a.aux_w * l_aux.mean(1)
        if sw is None:
            return l_row.mean()
        return (l_row * sw).sum() / sw.sum()

    def fold_artifacts(name):
        return [f"model_{name}.pt", f"oof_logits_{name}.npy", f"log_{name}.json", "config.json"]

    def upload(allow, message):
        from huggingface_hub import HfApi
        branch = os.getenv("ABSA_HF_BRANCH")
        for attempt in range(3):
            try:
                HfApi().upload_folder(repo_id=a.hf_repo, folder_path=out_dir, revision=branch,
                                      path_in_repo=f"outputs/{a.run}", commit_message=f"{a.run}: {message}",
                                      allow_patterns=allow, ignore_patterns=["*.tmp", "*.tmp.*"])
                return
            except Exception as error:
                print(f"HF {message}: {type(error).__name__}, lần {attempt + 1}", flush=True)
                if attempt == 2 and branch:
                    raise
                if attempt < 2:
                    time.sleep(15 + 10 * attempt)

    for tag in a.folds:
        name = "full" if tag == "full" else f"fold{tag}"
        ck = os.path.join(out_dir, f"test_logits_{name}.npy")
        done_marker = ck if test is not None else os.path.join(out_dir, f"oof_logits_{name}.npy" if tag != "full" else f"model_{name}.pt")
        if os.path.exists(done_marker) and (not a.save_models or os.path.exists(os.path.join(out_dir, f"model_{name}.pt"))):
            if a.hf_repo and os.getenv("ABSA_HF_BRANCH"):
                upload(fold_artifacts(name), f"xác nhận lại {name}")
            print(f"[{tag}] đã có, bỏ qua"); continue
        seed_everything(a.seed + (99 if tag == "full" else int(tag)))
        if tag == "full":
            tr_idx, va_idx = np.r_[np.flatnonzero(~holdout), np.arange(n_tr, len(Y_all))], None
        else:
            f = int(tag)
            ex_idx = np.arange(n_tr, len(Y_all))
            if extra is not None and "src_fold" in extra.columns:
                ex_idx = ex_idx[extra["src_fold"].fillna(-1).astype(int).values != f]
            if extra is not None and f"keep_f{f}" in extra.columns:
                ex_idx = ex_idx[extra[f"keep_f{f}"].values[ex_idx - n_tr] == 1]
            tr_idx = np.concatenate([np.flatnonzero((train["fold"].values != f) & ~holdout), ex_idx])
            if extra is not None:
                print(f"[{tag}] dùng {len(ex_idx)}/{len(extra)} câu dữ liệu thêm")
            va_idx = np.where(train["fold"].values == f)[0]

        val_dev = va_idx[~holdout[va_idx]] if va_idx is not None else None
        model = build_model(cfg, device, tok, init_queries=not a.no_desc_init)
        opt = torch.optim.AdamW(llrd_param_groups(model, a.lr, a.head_lr, a.llrd, a.wd), lr=a.lr)
        tr_real = tr_idx[tr_idx < n_tr]
        Y_fold = Y_all
        if soft_dir is not None and tag != "full":
            import hashlib
            sp = os.path.join(soft_dir, f"nhan_mem_fold{tag}.npy")
            soft_f = np.load(sp, allow_pickle=False).astype(np.float32)
            assert soft_f.shape == Y.shape and np.isfinite(soft_f[tr_real]).all(), f"Nhãn mềm lỗi shape/finite: {sp}"
            assert ((soft_f[tr_real] >= 0.0) & (soft_f[tr_real] <= 1.0)).all(), f"Nhãn mềm phải thuộc [0,1] (không phải logits): {sp}"
            assert np.isnan(soft_f[va_idx]).all(), f"CẢNH BÁO RÒ RỈ: nhãn mềm fold {tag} có giá trị khác NaN trên validation!"
            mp = os.path.join(soft_dir, "manifest.json")
            if os.path.isfile(mp):
                man = json.load(open(mp, encoding="utf-8"))
                if man.get("format") == "absa-soft-labels-v1":
                    fi = man["folds"][str(tag)]
                    sha_sp = hashlib.sha256(open(sp, "rb").read()).hexdigest()
                    assert fi["file"] == os.path.basename(sp) and fi["sha256"] == sha_sp, f"SHA-256 nhãn mềm không khớp manifest: {sp}"
                    for k_in in ("train.csv", "folds.csv"):
                        if k_in in man.get("inputs", {}):
                            assert hashlib.sha256(open(os.path.join(a.data, k_in), "rb").read()).hexdigest() == man["inputs"][k_in], f"{k_in} không khớp manifest"
            Y_fold = Y_all.copy()
            Y_fold[tr_real] = (1 - a.soft_alpha) * Y[tr_real] + a.soft_alpha * soft_f[tr_real]
        eff_bs = a.bs * a.grad_accum
        ep_idx = [tr_idx if (a.extra_epochs <= 0 or ep < a.extra_epochs) else tr_real for ep in range(a.epochs)]
        total_steps = sum(len(x) // eff_bs for x in ep_idx)
        use_sw = extra is not None and a.extra_w != 1.0
        sch = get_linear_schedule_with_warmup(opt, int(a.warmup * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not bf16)
        awp = AWP(model, a.awp_lr, a.awp_eps) if a.awp_lr > 0 else None
        ema = None
        rng = np.random.default_rng(a.seed + 1000 + (99 if tag == "full" else int(tag)))
        hist, t_start = [], time.time()

        for ep in range(a.epochs):
            if a.ema > 0 and ep == a.ema_start and ema is None:
                ema = EMA(model, a.ema)
            model.train()
            perm = rng.permutation(ep_idx[ep])
            steps_ep = len(perm) // eff_bs
            na = rng.random(len(perm)) < a.noaccent_p if enc_tr_na is not None else np.zeros(len(perm), bool)
            for s in range(steps_ep):
                cached = []
                do_awp = awp is not None and ep >= a.awp_start
                for acc in range(a.grad_accum):
                    off = s * eff_bs + acc * a.bs
                    b = perm[off:off + a.bs]
                    seqs = [enc_tr_na[i] if na[off + k] else enc_tr[i] for k, i in enumerate(b)]
                    ids, mask = collate_ids(seqs, tok.pad_token_id)
                    ids, mask, y = ids.to(device), mask.to(device), torch.from_numpy(Y_fold[b]).to(device)
                    sw = torch.from_numpy(sw_all[b]).to(device) if use_sw else None
                    cw = torch.from_numpy(cw_all[b]).to(device) if use_cw else None
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        main, aux = model(ids, mask)
                    scaler.scale(loss_fn(main, aux, y, sw, cw) / a.grad_accum).backward()
                    if do_awp:
                        cached.append((ids, mask, y, sw, cw))
                if do_awp:
                    grads_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad and p.grad is not None)
                    if grads_ok:
                        awp.perturb()
                        for ids, mask, y, sw, cw in cached:
                            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                main, aux = model(ids, mask)
                            scaler.scale(loss_fn(main, aux, y, sw, cw) / a.grad_accum).backward()
                        awp.restore()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                    sch.step()
                if ema is not None:
                    ema.update()
            el = time.time() - t_start
            msg = f"[{tag}] epoch {ep + 1}/{a.epochs} | {el:.0f}s | ~{el / 3600 * a.gpu_price:.3f} USD"
            if val_dev is not None:
                if ema is not None: ema.swap()
                pv = sigmoid(predict(model, [enc_tr[i] for i in val_dev], tok.pad_token_id, device,
                                     aux_blend=a.aux_blend, amp_dtype=amp_dtype if use_amp else None))
                if ema is not None: ema.swap()
                sc = absa_f1(Y[val_dev], enforce_nhac((pv >= best_thresholds(Y[val_dev], pv)).astype(int)))
                hist.append(round(sc, 4)); msg += f" | ABSA-F1 fold (theo dõi) {sc:.4f}"
            print(msg, flush=True)

        if ema is not None:
            ema.swap()
        name = "full" if tag == "full" else f"fold{tag}"
        ck_path = os.path.join(out_dir, f"model_{name}.pt")
        save_checkpoint(model, ck_path)
        load_checkpoint(model, ck_path, device)
        test_lg = predict(model, enc_te, tok.pad_token_id, device, aux_blend=a.aux_blend) if enc_te else None
        log = {"tag": tag, "epochs": a.epochs, "train_seconds": round(time.time() - t_start), "epoch_scores": hist}
        def _save_npy(path, arr):
            tmp = f"{path}.tmp.{os.getpid()}"
            with open(tmp, "wb") as fh:
                np.save(fh, arr)
            os.replace(tmp, path)

        if va_idx is not None:
            va_lg = predict(model, [enc_tr[i] for i in va_idx], tok.pad_token_id, device, aux_blend=a.aux_blend)
            _save_npy(os.path.join(out_dir, f"oof_logits_fold{tag}.npy"), va_lg)
            pv = sigmoid(va_lg[~holdout[va_idx]])
            log["final_absa_f1_fold"] = round(absa_f1(Y[val_dev], enforce_nhac((pv >= best_thresholds(Y[val_dev], pv)).astype(int))), 4)
            print(f"==> [{tag}] model cuối (EMA, fp32): {log['final_absa_f1_fold']:.4f}")
        if test_lg is not None:
            _save_npy(ck, test_lg)
        tmp_log = os.path.join(out_dir, f"log_{name}.json.tmp.{os.getpid()}")
        save_json(log, tmp_log)
        os.replace(tmp_log, os.path.join(out_dir, f"log_{name}.json"))
        if a.hf_repo:
            allow = fold_artifacts(name)
            if test_lg is not None:
                allow.append(f"test_logits_{name}.npy")
            upload(allow, f"{name} xong")
        if not a.save_models:
            os.remove(ck_path)
        del model, opt, awp, ema
        if device.type == "cuda":
            torch.cuda.empty_cache()

    paths = [os.path.join(out_dir, f"oof_logits_fold{f}.npy") for f in range(5)]
    if not a.no_merge_oof and all(os.path.exists(p) for p in paths):
        oof = np.zeros(Y.shape, np.float32)
        for f in range(5):
            oof[train["fold"].values == f] = np.load(paths[f])
        tmp_oof = os.path.join(out_dir, f"oof_logits.npy.tmp.{os.getpid()}")
        with open(tmp_oof, "wb") as fh:
            np.save(fh, oof)
        os.replace(tmp_oof, os.path.join(out_dir, "oof_logits.npy"))
        if a.hf_repo and os.getenv("ABSA_HF_BRANCH"):
            upload(["oof_logits.npy", "config.json"], "đủ 5 fold")
        if test is not None:
            np.save(os.path.join(out_dir, "test_logits.npy"),
                    np.mean([np.load(os.path.join(out_dir, f"test_logits_fold{f}.npy")) for f in range(5)], 0))
        gold = Y[~holdout]
        prob = sigmoid(oof[~holdout])
        th = best_thresholds(gold, prob)
        pred = enforce_nhac((prob >= th).astype(int))
        print(f"\n{a.run} | ABSA-F1 OOF 5-fold: {absa_f1(gold, pred):.4f}")
        for j, c in enumerate(COLS):
            if c.endswith("_nhac"):
                continue
            t, p = gold[:, j], pred[:, j]
            tp = ((t == 1) & (p == 1)).sum(); fp = ((t == 0) & (p == 1)).sum(); fn = ((t == 1) & (p == 0)).sum()
            print(f"  {c:<18}F1 {2 * tp / max(2 * tp + fp + fn, 1):.3f}  P {tp / max(tp + fp, 1):.3f}  "
                  f"R {tp / max(tp + fn, 1):.3f}  ngưỡng {th[j]:.2f}")


if __name__ == "__main__":
    main()
