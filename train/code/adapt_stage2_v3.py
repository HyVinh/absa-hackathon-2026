import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_qwen as L
from absa_lib import preprocess
from absa_metrics import COLS, SCORED, absa_f1, best_thresholds, enforce_nhac


def compute_label_weights(y_tr, power=0.45):
    pos = np.maximum(y_tr.sum(axis=0), 1.0)
    rates = pos / len(y_tr)
    ref = float(np.median(rates[SCORED]))
    w = np.ones(len(COLS), dtype=np.float32)
    for j in SCORED:
        w[j] = float(np.clip((ref / rates[j]) ** power, 0.75, 2.20))
    for j in range(0, len(COLS), 3):
        w[j] = 0.5
    return torch.tensor(w, dtype=torch.float32)


def soft_macro_f1_loss(logits, targets, scored_idx):
    p = torch.sigmoid(logits.float())[:, scored_idx]
    t = targets.float()[:, scored_idx]
    tp = (p * t).sum(dim=0)
    fp = (p * (1.0 - t)).sum(dim=0)
    fn = ((1.0 - p) * t).sum(dim=0)
    f1 = (2.0 * tp + 1e-4) / (2.0 * tp + fp + fn + 1e-4)
    return 1.0 - f1.mean()


def get_trainable_state(model):
    st = {k: v.detach().float().cpu().clone() for k, v in model.backbone.state_dict().items() if "lora_" in k}
    for k, v in model.head.state_dict().items():
        st[f"head.{k}"] = v.detach().float().cpu().clone()
    return st


def load_trainable_state(model, avg_state):
    b_sd = model.backbone.state_dict()
    for k, v in avg_state.items():
        if not k.startswith("head.") and k in b_sd:
            b_sd[k].copy_(v.to(b_sd[k].device, dtype=b_sd[k].dtype))
    h_sd = {k[5:]: v for k, v in avg_state.items() if k.startswith("head.")}
    model.head.load_state_dict(h_sd)


def push_hf(api, repo, branch, out_dir, run_name, msg):
    if not repo:
        return
    api.upload_folder(
        folder_path=out_dir,
        repo_id=repo,
        repo_type="model",
        revision=branch,
        path_in_repo=f"outputs/{run_name}",
        commit_message=msg,
    )
    print(f"HF_PUSH_OK: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Thư mục chứa train.csv gốc và folds.csv")
    ap.add_argument("--stage1-dir", required=True, help="Thư mục outputs/<stage1_run> chứa fold0..4")
    ap.add_argument("--out-dir", required=True, help="Thư mục outputs/<v3_run>")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1.5e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--f1-loss-w", type=float, default=0.25)
    ap.add_argument("--rare-power", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-branch", default="quy_uoc/ae73724498cd")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    api = HfApi(token=os.environ.get("HF_TOKEN")) if a.hf_repo else None
    train_df = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
    fold_df = pd.read_csv(os.path.join(a.data, "folds.csv"), dtype={"id": str})
    folds = fold_df.set_index("id").loc[train_df["id"], "fold"].to_numpy()
    y_all = train_df[COLS].to_numpy(dtype=np.float32)
    texts = preprocess(train_df["text"], normalize="unicode")

    tok = L.load_tokenizer()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    fold_scores = {}
    for f in a.folds:
        oof_p = os.path.join(a.out_dir, f"oof_logits_fold{f}.npy")
        if os.path.isfile(oof_p):
            lg_va = np.load(oof_p)
            va = np.where(folds == f)[0]
            y_va = y_all[va].astype(int)
            p_va = 1.0 / (1.0 + np.exp(-lg_va))
            f1 = absa_f1(y_va, enforce_nhac((p_va >= best_thresholds(y_va, p_va)).astype(int)))
            print(f"[fold {f}] đã có OOF sẵn -> F1_goc(theo dõi)={f1:.5f}", flush=True)
            fold_scores[f] = f1
            continue

        t0 = time.time()
        torch.manual_seed(a.seed + f)
        np.random.seed(a.seed + f)
        s1_fold = os.path.join(a.stage1_dir, f"fold{f}")
        meta1 = json.loads(Path(s1_fold, "absa_meta.json").read_text(encoding="utf-8"))
        enc = L.Encoder(tok, max_len=a.max_len, guideline=meta1.get("guideline"),
                        two_pass=bool(meta1.get("two_pass", False)))
        items = enc(texts)

        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        y_tr, y_va = y_all[tr], y_all[va].astype(int)

        backbone, _ = L.load_backbone(torch.bfloat16, 0)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone = PeftModel.from_pretrained(backbone, s1_fold, is_trainable=True)
        for p in backbone.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        model = L.QwenABSA(backbone, backbone.config.hidden_size,
                           use_aux=bool(meta1.get("use_aux", False)),
                           aux_blend=float(meta1.get("aux_blend", 0.0)))
        model.head.load_state_dict(torch.load(os.path.join(s1_fold, "head.pt"), map_location="cpu", weights_only=True))
        model.head.to("cuda:0")

        lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params = list(model.head.parameters())
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": a.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": a.head_lr, "weight_decay": 0.01},
        ])
        steps_per_ep = int(np.ceil(len(tr) / a.bs))
        total_steps = max(1, int(round(steps_per_ep * a.epochs)))
        warmup = max(1, int(0.10 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(1, total_steps - warmup))))
        )

        lw = compute_label_weights(y_tr, power=a.rare_power).to("cuda:0")
        scored_idx = torch.tensor(SCORED, dtype=torch.long, device="cuda:0")
        swa_points = {max(1, int(round(total_steps * r))) for r in (0.65, 0.85, 1.0)}
        swa_acc, swa_n = None, 0

        rng = np.random.default_rng(a.seed + 100 + f)
        order_pool = []
        while len(order_pool) < total_steps * a.bs:
            perm = tr.copy()
            rng.shuffle(perm)
            order_pool.extend(perm.tolist())

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for step in range(1, total_steps + 1):
            batch_idx = order_pool[(step - 1) * a.bs: step * a.bs]
            batch_idx.sort(key=lambda idx: len(items[idx][0]))
            n_sub = int(np.ceil(len(batch_idx) / a.micro))
            step_loss = 0.0
            for si in range(n_sub):
                sub_idx = batch_idx[si * a.micro: (si + 1) * a.micro]
                ids, mask, pos = L.collate([items[i] for i in sub_idx], tok.pad_token_id)
                yt = torch.tensor(y_all[sub_idx], dtype=torch.float32, device="cuda:0")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(ids.to("cuda:0"), mask.to("cuda:0"), pos.to("cuda:0"))
                bce = F.binary_cross_entropy_with_logits(lg.float(), yt, reduction="none")
                loss_bce = (bce * lw).mean()
                loss_f1 = soft_macro_f1_loss(lg, yt, scored_idx) if a.f1_loss_w > 0 else 0.0
                loss = (loss_bce + a.f1_loss_w * loss_f1) * (len(sub_idx) / len(batch_idx))
                loss.backward()
                step_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            loss_acc += step_loss
            if step % 25 == 0 or step == total_steps:
                print(f"[fold {f}] bước {step}/{total_steps} | loss={loss_acc / min(25, step if step % 25 == 0 else step % 25):.4f} | {(time.time()-t0)/60:.1f}p", flush=True)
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
        extra_meta = {**meta1, "max_len": a.max_len, "stage2_v3": True,
                      "f1_loss_w": a.f1_loss_w, "rare_power": a.rare_power}
        L.save_model(model, fold_out, extra_meta)

        del model, backbone, opt, sched, swa_acc
        gc.collect(); torch.cuda.empty_cache()

        m_inf, _ = L.load_for_inference(fold_out, torch.float32, 0)
        enc_inf = L.Encoder(tok, max_len=a.max_len, guideline=meta1.get("guideline"),
                            two_pass=bool(meta1.get("two_pass", False)))
        items_va = enc_inf([texts[i] for i in va])
        lg_va = L.predict(m_inf, items_va, tok.pad_token_id, bs=8, amp_dtype=None)
        np.save(oof_p, lg_va)
        p_va = 1.0 / (1.0 + np.exp(-lg_va))
        f1 = absa_f1(y_va, enforce_nhac((p_va >= best_thresholds(y_va, p_va)).astype(int)))
        fold_scores[f] = f1
        print(f"[fold {f}] XONG fp32 OOF | F1_goc(theo dõi)={f1:.5f} | tổng {(time.time()-t0)/60:.1f}p", flush=True)
        del m_inf
        gc.collect(); torch.cuda.empty_cache()

        push_hf(api, a.hf_repo, a.hf_branch, a.out_dir, a.run, f"{a.run}: fold {f} xong (F1={f1:.4f})")

    if all(os.path.isfile(os.path.join(a.out_dir, f"oof_logits_fold{f}.npy")) for f in range(5)):
        oof = np.empty((len(train_df), 21), dtype=np.float32)
        for f in range(5):
            va = folds == f
            oof[va] = np.load(os.path.join(a.out_dir, f"oof_logits_fold{f}.npy"))
        np.save(os.path.join(a.out_dir, "oof_logits.npy"), oof)
        p_all = 1.0 / (1.0 + np.exp(-oof))
        f1_all = absa_f1(y_all.astype(int), enforce_nhac((p_all >= best_thresholds(y_all.astype(int), p_all)).astype(int)))
        print(f"HOAN_TAT_5_FOLD_V3 {a.run} | OOF_goc={f1_all:.5f}", flush=True)
        push_hf(api, a.hf_repo, a.hf_branch, a.out_dir, a.run, f"{a.run}: đủ 5 fold OOF_goc={f1_all:.4f}")
    else:
        print("TAM_XONG_FOLD", a.folds, "scores=", fold_scores, flush=True)


if __name__ == "__main__":
    main()
