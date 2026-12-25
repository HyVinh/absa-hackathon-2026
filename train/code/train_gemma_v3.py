import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ABSA_LLM"] = "gemma2_9b_it"
import llm_qwen as L
from absa_lib import preprocess
from absa_metrics import COLS, SCORED, absa_f1, best_thresholds, enforce_nhac
from adapt_stage2_v3 import compute_label_weights, get_trainable_state, load_trainable_state, push_hf, soft_macro_f1_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run", default="gemma2_9b_it_v3")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--extra-epochs", type=float, default=1.0)
    ap.add_argument("--extra-w", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--f1-loss-w", type=float, default=0.15)
    ap.add_argument("--rare-power", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-branch", default="quy_uoc/ae73724498cd")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    api = HfApi(token=os.environ.get("HF_TOKEN")) if a.hf_repo else None
    tr_file = "train_chuan_hoa.csv" if os.path.isfile(os.path.join(a.data, "train_chuan_hoa.csv")) else "train.csv"
    print(f"DUNG TAP TRAIN: {tr_file}", flush=True)
    train_df = pd.read_csv(os.path.join(a.data, tr_file), dtype={"id": str})
    goc_p = os.path.join(a.data, "train.csv")
    y_goc_all = pd.read_csv(goc_p, dtype={"id": str}).set_index("id").loc[train_df["id"], COLS].to_numpy(dtype=int) if os.path.isfile(goc_p) else None
    fold_df = pd.read_csv(os.path.join(a.data, "folds.csv"), dtype={"id": str})
    folds = fold_df.set_index("id").loc[train_df["id"], "fold"].to_numpy()
    y_all = train_df[COLS].to_numpy(dtype=np.float32)
    texts = preprocess(train_df["text"], normalize="unicode")

    extra_p = os.path.join(a.data, "sinh_moi.csv")
    extra_df = pd.read_csv(extra_p) if os.path.isfile(extra_p) else None
    if extra_df is not None:
        ex_texts = preprocess(extra_df["text"], normalize="unicode")
        ex_y = extra_df[COLS].to_numpy(dtype=np.float32)
        ex_fold = extra_df["src_fold"].to_numpy()

    tok = L.load_tokenizer()
    enc = L.Encoder(tok, max_len=a.max_len)
    items_tr = enc(texts)
    items_ex = enc(ex_texts) if extra_df is not None else None
    print("Gemma2 Encoder:", enc.describe(), flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    for f in a.folds:
        oof_p = os.path.join(a.out_dir, f"oof_logits_fold{f}.npy")
        if os.path.isfile(oof_p):
            print(f"[fold {f}] đã có OOF sẵn, bỏ qua", flush=True)
            continue

        t0 = time.time()
        torch.manual_seed(a.seed + f)
        np.random.seed(a.seed + f)

        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        y_tr, y_va = y_all[tr], y_all[va].astype(int)

        ex_idx = np.where(ex_fold != f)[0] if extra_df is not None else np.array([], dtype=int)

        backbone, info = L.load_backbone(torch.bfloat16, 0)
        assert not info.get("missing_keys"), info
        backbone = L.add_lora(backbone, r=16, alpha=32, dropout=0.05, grad_ckpt=True)
        model = L.QwenABSA(backbone, backbone.config.hidden_size)
        model.head.init_bias(y_tr.mean(0))
        model.head.to("cuda:0")

        lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params = list(model.head.parameters())
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": a.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": a.head_lr, "weight_decay": 0.01},
        ])

        ep1_pool = [(False, int(i), 1.0) for i in tr] + [(True, int(i), a.extra_w) for i in ex_idx]
        ep2_pool = [(False, int(i), 1.0) for i in tr]
        steps_ep1 = int(np.ceil(len(ep1_pool) / a.bs))
        steps_ep2 = int(np.ceil(len(ep2_pool) / a.bs))
        total_steps = steps_ep1 + steps_ep2
        warmup = max(1, int(0.06 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(1, total_steps - warmup))))
        )

        lw = compute_label_weights(y_tr, power=a.rare_power).to("cuda:0")
        scored_idx = torch.tensor(SCORED, dtype=torch.long, device="cuda:0")
        swa_points = {steps_ep1 + max(1, int(round(steps_ep2 * r))) for r in (0.65, 0.85, 1.0)}
        swa_acc, swa_n = None, 0

        rng = np.random.default_rng(a.seed + 200 + f)
        rng.shuffle(ep1_pool); rng.shuffle(ep2_pool)
        all_batches = [ep1_pool[i * a.bs:(i + 1) * a.bs] for i in range(steps_ep1)] + \
                      [ep2_pool[i * a.bs:(i + 1) * a.bs] for i in range(steps_ep2)]

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for step, batch in enumerate(all_batches, 1):
            batch.sort(key=lambda x: len((items_ex if x[0] else items_tr)[x[1]][0]))
            n_sub = int(np.ceil(len(batch) / a.micro))
            step_loss = 0.0
            for si in range(n_sub):
                sub = batch[si * a.micro:(si + 1) * a.micro]
                it_list = [(items_ex if is_ex else items_tr)[idx] for is_ex, idx, _ in sub]
                yt_arr = np.stack([(ex_y if is_ex else y_all)[idx] for is_ex, idx, _ in sub], 0)
                sw_arr = np.array([sw for _, _, sw in sub], dtype=np.float32)
                ids, mask, pos = L.collate(it_list, tok.pad_token_id)
                yt = torch.tensor(yt_arr, dtype=torch.float32, device="cuda:0")
                sw = torch.tensor(sw_arr, dtype=torch.float32, device="cuda:0").unsqueeze(1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(ids.to("cuda:0"), mask.to("cuda:0"), pos.to("cuda:0"))
                bce = F.binary_cross_entropy_with_logits(lg.float(), yt, reduction="none")
                loss_bce = (bce * lw * sw).mean()
                loss_f1 = soft_macro_f1_loss(lg, yt, scored_idx) if a.f1_loss_w > 0 else 0.0
                loss = (loss_bce + a.f1_loss_w * loss_f1) * (len(sub) / len(batch))
                loss.backward()
                step_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            loss_acc += step_loss
            if step % 50 == 0 or step == total_steps:
                print(f"[fold {f}] bước {step}/{total_steps} | loss={loss_acc / 50:.4f} | {(time.time()-t0)/60:.1f}p", flush=True)
                loss_acc = 0.0
            if step in swa_points:
                cur = get_trainable_state(model)
                if swa_acc is None:
                    swa_acc = cur
                else:
                    for k in swa_acc:
                        swa_acc[k] += cur[k]
                swa_n += 1

        if swa_acc is not None and swa_n > 1:
            for k in swa_acc:
                swa_acc[k] /= float(swa_n)
            load_trainable_state(model, swa_acc)
            print(f"[fold {f}] đã áp SWA trung bình {swa_n} mốc", flush=True)

        fold_out = os.path.join(a.out_dir, f"fold{f}")
        L.save_model(model, fold_out, {"max_len": a.max_len, "gemma2_v3": True, "f1_loss_w": a.f1_loss_w, "rare_power": a.rare_power})
        del model, backbone, opt, sched, swa_acc
        gc.collect(); torch.cuda.empty_cache()

        m_inf, _ = L.load_for_inference(fold_out, torch.float32, 0)
        enc_inf = L.Encoder.from_adapter(tok, fold_out)
        items_va = enc_inf([texts[i] for i in va])
        lg_va = L.predict(m_inf, items_va, tok.pad_token_id, bs=8, amp_dtype=None)
        np.save(oof_p, lg_va)
        p_va = 1.0 / (1.0 + np.exp(-lg_va))
        f1 = absa_f1(y_va, enforce_nhac((p_va >= best_thresholds(y_va, p_va)).astype(int)))
        f1_g = absa_f1(y_goc_all[va], enforce_nhac((p_va >= best_thresholds(y_goc_all[va], p_va)).astype(int))) if y_goc_all is not None else 0.0
        print(f"[fold {f}] XONG fp32 OOF | F1_chuan_hoa={f1:.5f} | F1_goc={f1_g:.5f} | tổng {(time.time()-t0)/60:.1f}p", flush=True)
        del m_inf; gc.collect(); torch.cuda.empty_cache()

        push_hf(api, a.hf_repo, a.hf_branch, a.out_dir, a.run, f"{a.run}: fold {f} xong (F1_chuan={f1:.4f}, F1_goc={f1_g:.4f})")

    if all(os.path.isfile(os.path.join(a.out_dir, f"oof_logits_fold{f}.npy")) for f in range(5)):
        oof = np.empty((len(train_df), 21), dtype=np.float32)
        for f in range(5):
            va = folds == f
            oof[va] = np.load(os.path.join(a.out_dir, f"oof_logits_fold{f}.npy"))
        np.save(os.path.join(a.out_dir, "oof_logits.npy"), oof)
        p_all = 1.0 / (1.0 + np.exp(-oof))
        f1_all = absa_f1(y_all.astype(int), enforce_nhac((p_all >= best_thresholds(y_all.astype(int), p_all)).astype(int)))
        f1_all_g = absa_f1(y_goc_all, enforce_nhac((p_all >= best_thresholds(y_goc_all, p_all)).astype(int))) if y_goc_all is not None else 0.0
        print(f"HOAN_TAT_5_FOLD_GEMMA2 {a.run} | OOF_chuan_hoa={f1_all:.5f} | OOF_goc={f1_all_g:.5f}", flush=True)
        push_hf(api, a.hf_repo, a.hf_branch, a.out_dir, a.run, f"{a.run}: đủ 5 fold OOF_chuan={f1_all:.4f} OOF_goc={f1_all_g:.4f}")


if __name__ == "__main__":
    main()
