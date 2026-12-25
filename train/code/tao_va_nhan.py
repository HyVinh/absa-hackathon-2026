import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from va_nhan import ASPECTS, COLS, ap_va, doc_doi_chieu_anh, gia_tri_trang_thai, md5_file

AB = dict(zip(["NV", "SS", "VT", "PH", "GT", "AU", "TN"], ASPECTS))
D = "data/sua_nhan"
OP_RE = re.compile(r"^([+-])(NV|SS|VT|PH|GT|AU|TN):(K|C|N)$")


def doc_ra(path):
    rows, bo, done = [], 0, None
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("#"):
            m = re.match(r"# DONE (\d+)", ln)
            done = int(m.group(1)) if m else done
            continue
        p = ln.split("|", 2)
        if len(p) < 2 or not OP_RE.match(p[1].strip()):
            bo += 1
            continue
        rows.append((p[0].strip(), p[1].strip(), p[2].strip() if len(p) > 2 else ""))
    return rows, bo, done


def ap_op(vals, ops):
    for i, op, _ in ops:
        sgn, ab, t = OP_RE.match(op).groups()
        k = ASPECTS.index(AB[ab])
        v = vals[i]
        if t == "N":
            if sgn == "+":
                v[3 * k] = 1
            else:
                v[3 * k: 3 * k + 3] = 0
        else:
            j = 3 * k + (1 if t == "K" else 2)
            v[j] = 1 if sgn == "+" else 0
            if sgn == "+":
                v[3 * k] = 1


def main():
    tr = pd.read_csv("data/train.csv")
    ids = set(tr["id"].astype(str))
    assert len(ids) == len(tr), "trùng id trong train"
    da_doc = set()
    goc = {i: r.astype(int).copy() for i, r in zip(tr["id"].astype(str), tr[COLS].to_numpy())}
    files = sorted(glob.glob(f"{D}/ra_0*.txt"))
    assert len(files) == 8, files
    ops, ly_do = [], {}
    for f in files:
        rows, bo, done = doc_ra(f)
        with open(f.replace("/ra_", "/vao_"), encoding="utf-8") as source:
            ids_in = [line.split(" | ", 1)[0] for line in source]
        n_in = len(ids_in)
        assert len(set(ids_in)) == n_in and not (set(ids_in) & da_doc), f"{f}: trùng ID đầu vào"
        da_doc.update(ids_in)
        print(f"{os.path.basename(f)}: {len(rows)} thao tác, bỏ {bo} dòng sai định dạng, DONE {done}/{n_in}")
        assert done == n_in, f"{f}: agent chưa đọc hết ({done}/{n_in})"
        assert bo == 0, f"{f}: có dòng sai định dạng"
        foreign = {r[0] for r in rows} - set(ids_in)
        assert not foreign, f"{f}: ID nằm ngoài phần được giao: {sorted(foreign)[:3]}"
        assert all(ld for _, _, ld in rows), f"{f}: thiếu lý do"
        ops += rows
    assert da_doc == ids, "tám phần chưa phủ đúng tập ID train"
    moi = {i: v.copy() for i, v in goc.items()}
    ap_op(moi, ops)
    for i, v in moi.items():
        for k in range(7):
            v[3 * k] = max(v[3 * k], v[3 * k + 1], v[3 * k + 2])
    for i, op, ld in ops:
        ly_do.setdefault(i, []).append(f"{op} {ld}")
    for filename in ("ra_doi_chieu_anh.tsv", "ra_soat_20261124.tsv"):
        count = 0
        for row in doc_doi_chieu_anh(f"{D}/{filename}", ids):
            start = 3 * ASPECTS.index(row.aspect)
            before = moi[row.id][start:start + 3].copy()
            after = gia_tri_trang_thai(row.state)
            if not np.array_equal(before, after):
                count += int(np.count_nonzero(before != after))
                ly_do.setdefault(row.id, []).append(f"Rà theo ảnh ({row.aspect}): {row.reason}")
                moi[row.id][start:start + 3] = after
        print(f"{filename}: điều chỉnh {count} ô.")
    out = []
    for i in tr["id"].astype(str):
        for j in np.flatnonzero(moi[i] != goc[i]):
            out.append((i, COLS[j], int(goc[i][j]), int(moi[i][j]), "; ".join(ly_do.get(i, []))))
    va = pd.DataFrame(out, columns=["id", "cot", "cu", "moi", "ly_do"])
    path = "data/du_lieu_them_sua_nhan.csv"
    va.to_csv(path, index=False)
    tr2 = ap_va(tr, path)
    S = [c for c in COLS if not c.endswith("_nhac")]
    print(f"\nFile vá: {path} | {len(va)} ô ({(va['cot'].isin(S)).sum()} ô khen/chê) trên {va['id'].nunique()} review | md5 {md5_file(path)}")
    print("Theo nhãn (khen/chê): cột | 0→1 | 1→0 | tỷ lệ dương cũ → mới")
    for c in S:
        a, b = ((va.cot == c) & (va.moi == 1)).sum(), ((va.cot == c) & (va.moi == 0)).sum()
        print(f"  {c:16s} | {a:3d} | {b:3d} | {tr[c].mean():.3f} → {tr2[c].mean():.3f}")
    rows, bad, done = doc_ra(f"{D}/ra_kiem_lap.txt")
    with open(f"{D}/vao_kiem_lap.txt", encoding="utf-8") as source:
        kl_ids = [ln.split(" | ", 1)[0] for ln in source]
    assert done == len(set(kl_ids)) == len(kl_ids) == 100 and not bad, "lượt gán lặp sai số lượng hoặc định dạng"
    assert {rid for rid, _, _ in rows}.issubset(kl_ids), "lượt gán lặp chứa ID ngoài mẫu"
    lap = {i: goc[i].copy() for i in kl_ids}
    ap_op(lap, rows)
    A = np.array([moi[i] for i in kl_ids])[:, [COLS.index(c) for c in S]]
    B = np.array([lap[i] for i in kl_ids])[:, [COLS.index(c) for c in S]]
    G = np.array([goc[i] for i in kl_ids])[:, [COLS.index(c) for c in S]]
    dA, dB = (A != G), (B != G)
    print(f"\nGán lặp 100 review: lượt chính đổi {dA.sum()} ô, lượt lặp đổi {dB.sum()} ô, cả hai cùng đổi {(dA & dB).sum()} ô; "
          f"ô lệch giữa hai lượt {(A != B).sum()} / {A.size} (đồng thuận {1 - (A != B).mean():.4f})")


if __name__ == "__main__":
    main()
