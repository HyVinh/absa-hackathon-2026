import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from va_nhan import ap_va, md5_file
from va_nhan import COLS

EXTRA_COLS = ["id", "src_id", "src_fold", "kieu", "text", *COLS, *[f"keep_f{i}" for i in range(5)]]
PATCH_COLS = ["id", "cot", "cu", "moi", "ly_do"]


def write_csv(df, path):
    df.to_csv(path, index=False, lineterminator="\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, dest):
    man = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    required = ("train.csv", "folds.csv", "du_lieu_them.csv", "audit_ids.csv")
    if man["version"] != 1 or set(man["sha256"]) != set(required):
        raise ValueError("manifest.json không đúng schema")
    for name in required:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file bắt buộc: {path}")
        if name == "du_lieu_them.csv" and md5_file(path) != man["du_lieu_them_md5"]:
            raise ValueError("MD5 du_lieu_them.csv không khớp manifest")
        if sha(path) != man["sha256"][name]:
            raise ValueError(f"SHA-256 không khớp manifest: {path}")

    original = pd.read_csv(source / "train.csv")
    folds = pd.read_csv(source / "folds.csv")
    audit = pd.read_csv(source / "audit_ids.csv")
    both = pd.read_csv(source / "du_lieu_them.csv", keep_default_na=False)
    if set(both.loai) != {"sua_nhan", "sinh_moi"}:
        raise ValueError("du_lieu_them.csv cần đúng hai loại sua_nhan và sinh_moi")
    patch = both.loc[both.loai == "sua_nhan", PATCH_COLS].copy()
    extra = both.loc[both.loai == "sinh_moi", EXTRA_COLS].copy()
    if {"train": len(original), "patch": len(patch), "extra": len(extra), "audit": len(audit)} != man["rows"]:
        raise ValueError("Số dòng không khớp manifest")
    keep_cols = [f"keep_f{f}" for f in range(5)]
    patch = patch.astype({"cu": int, "moi": int})
    extra = extra.astype(dict.fromkeys([*COLS, *keep_cols, "src_fold"], int))
    if not original.id.is_unique or not folds.id.is_unique or set(folds.id) != set(original.id) or set(folds.fold) != set(range(5)):
        raise ValueError("train.csv và folds.csv không ánh xạ 1-1")
    if not audit.id.is_unique or not audit.id.isin(original.id).all():
        raise ValueError("audit_ids.csv chứa ID thiếu hoặc trùng")
    if not extra.id.is_unique or not extra.text.str.strip().ne("").all():
        raise ValueError("Dữ liệu sinh có ID trùng hoặc review rỗng")
    if not extra[[*COLS, *keep_cols]].isin((0, 1)).all().all():
        raise ValueError("Nhãn và keep_f của dữ liệu sinh phải là 0/1")
    y = extra[COLS].to_numpy()
    if (y[:, ::3] < np.maximum(y[:, 1::3], y[:, 2::3])).any():
        raise ValueError("Dữ liệu sinh vi phạm khen/chê ⇒ nhắc")
    source_fold = extra.src_id.map(folds.set_index("id").fold)
    contrast = extra.id.str.startswith("doi_chung_") & extra.src_id.eq(extra.id)
    if not source_fold.loc[~contrast].eq(extra.loc[~contrast, "src_fold"]).all() or not extra.loc[contrast, "src_fold"].eq(-1).all():
        raise ValueError("src_id/src_fold của dữ liệu sinh không khớp folds.csv")
    if not patch.ly_do.str.strip().ne("").all() or patch.cu.eq(patch.moi).any():
        raise ValueError("Mỗi dòng vá cần lý do và một thay đổi thực tế")

    if source.resolve() == dest.resolve():
        raise ValueError("Thư mục chạy phải tách riêng với thư mục nguồn")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "folds.csv", "audit_ids.csv"):
        shutil.copyfile(source / name, dest / name)
    patch_file = dest / "sua_nhan.csv"
    write_csv(patch, patch_file)
    fixed = ap_va(original, patch_file, md5=md5_file(patch_file))
    if np.count_nonzero(fixed[COLS].to_numpy() != original[COLS].to_numpy()) != len(patch):
        raise ValueError("File vá điều chỉnh ngầm ô ngoài danh sách sua_nhan")
    write_csv(fixed, dest / "train_chuan_hoa.csv")
    write_csv(extra, dest / "sinh_moi.csv")
    (dest / "sua_nhan.md5").write_text(md5_file(patch_file) + "\n", encoding="ascii")
    print(f"du_lieu_them.csv MD5 {man['du_lieu_them_md5']} | {len(extra)} câu sinh", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nguon", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.nguon, args.out)
