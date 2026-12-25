#!/usr/bin/env bash
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
D=${D:-$T/runs/ae73724498cd}
cd "$T/code"
va() { echo --va-nhan "$D/sua_nhan.csv" --va-md5 "$(cat "$D/sua_nhan.md5")"; }

chuan_bi() {
  [ -f "$T/data/du_lieu_them.csv" ] || cp "$T/../du_lieu_them.csv" "$T/data/"
  $PY chuan_bi_train_quy_uoc.py --nguon "$T/data" --out "$D"
  echo "train_chuan_hoa.csv md5 $($PY -c "import hashlib;print(hashlib.md5(open('$D/train_chuan_hoa.csv','rb').read()).hexdigest())") (mong đợi f27a693c0f5ebbed6f3228bdecdcff3d)"
}

qwen35() {
  ABSA_LLM=qwen35_9b $PY train_llm.py --data "$D" $(va) --extra "$D/sinh_moi.csv" --holdout-ids "$D/audit_ids.csv" \
    --run qwen35_quyuoc_ae73724498cd_lr1_w25 --epochs 2 --lr 1e-4 --head-lr 1e-3 --warmup 0.05 --seed 42 --bs 16 --micro 8 \
    --infer-dtype fp32 --infer-bs 8 --extra-w 0.25 --extra-epochs 1 --extra-text text --no-futility --no-test
}

cafe_old() {
  $PY train_v2.py --data "$D" $(va) --extra "$D/sinh_moi.csv" --holdout-ids "$D/audit_ids.csv" \
    --model uitnlp/CafeBERT --run cafe_quyuoc_ae73724498cd_lr1_w25 --seed 44 --epochs 6 --lr 2e-5 --head-lr 5e-4 --llrd 0.9 \
    --bs 16 --max-len 256 --head-len 128 --warmup 0.1 --ema 0.995 --awp-lr 1e-4 --msd 5 --aux-w 0.3 --aux-blend 0.3 \
    --noaccent-p 0.1 --normalize unicode --extra-w 0.25 --extra-epochs 4 --save-models 1
}

gemma() {
  $PY train_gemma_v3.py --data "$D" --out-dir "$D/outputs/gemma2_9b_it_chuan_hoa" --run gemma2_9b_it_chuan_hoa \
    --folds 0 1 2 3 4 --max-len 768 --epochs 2.0 --extra-w 0.25 --lr 1.5e-4 --head-lr 1e-3 --bs 16 --micro 4 \
    --f1-loss-w 0.0 --rare-power 0.15
}

nhan_mem() {
  $PY tao_nhan_mem_pro.py "$D/outputs" "$D/soft_clean_gem_q35.npy"
}

cafe_pro() {
  local P="$D/pro"; mkdir -p "$P"
  cp "$D/train_chuan_hoa.csv" "$P/train.csv"; cp "$D/folds.csv" "$D/sinh_moi.csv" "$P/"
  $PY train_v2.py --data "$P" --model uitnlp/CafeBERT --run cafe_pro_v4_chuan_hoa --arch v2 --folds 0 1 2 3 4 \
    --epochs 7 --lr 2e-5 --head-lr 5e-4 --bs 16 --max-len 384 --head-len 192 --weak-w 1.2 --noaccent-p 0.18 --layer-mix \
    --ema 0.995 --awp-lr 1e-4 --msd 5 --aux-w 0.3 --aux-blend 0.3 --extra "$P/sinh_moi.csv" --extra-w 0.25 --extra-epochs 1 \
    --soft-labels "$D/soft_clean_gem_q35.npy" --soft-alpha 0.25
}

case "${1:-}" in
  chuan_bi|qwen35|cafe_old|gemma|nhan_mem|cafe_pro) "$1" ;;
  tat_ca) chuan_bi; qwen35; cafe_old; gemma; nhan_mem; cafe_pro ;;
  *) echo "Dùng: bash chay_train.sh chuan_bi|qwen35|cafe_old|gemma|nhan_mem|cafe_pro|tat_ca"; exit 2 ;;
esac
