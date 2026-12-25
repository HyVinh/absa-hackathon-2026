import hashlib
import os

import numpy as np
import pandas as pd

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in ("nhac", "khen", "che")]


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def doc_va(path):
    va = pd.read_csv(path, dtype={"id": str, "cot": str})
    miss = [c for c in ("id", "cot", "cu", "moi") if c not in va.columns]
    assert not miss, f"{path} thiếu cột {miss}"
    assert va["cot"].isin(COLS).all(), f"cột lạ: {sorted(set(va['cot']) - set(COLS))}"
    assert va[["cu", "moi"]].isin([0, 1]).all().all(), "cu/moi phải 0/1"
    assert not va.duplicated(["id", "cot"]).any(), "trùng (id, cot) trong file vá"
    return va


def ap_va(train, path, md5=None, verbose=True):
    assert path and os.path.exists(path), f"THIẾU file vá nhãn: {path}"
    h = md5_file(path)
    if md5 is not None:
        assert h == md5, f"MD5 file vá {h} khác mong đợi {md5}"
    va = doc_va(path)
    out = train.copy()
    pos = pd.Series(np.arange(len(out)), index=out["id"].astype(str))
    assert va["id"].isin(pos.index).all(), "file vá có id không nằm trong train.csv"
    r = pos.loc[va["id"]].to_numpy()
    c = np.array([COLS.index(x) for x in va["cot"]])
    vals = out[COLS].to_numpy().copy()
    lech = (vals[r, c] != va["cu"].to_numpy())
    assert not lech.any(), f"{int(lech.sum())} ô vá có 'cu' khác train.csv (sai phiên bản train.csv?)"
    vals[r, c] = va["moi"].to_numpy()
    for k, a in enumerate(ASPECTS):
        vals[:, 3 * k] = np.maximum(vals[:, 3 * k], np.maximum(vals[:, 3 * k + 1], vals[:, 3 * k + 2]))
    out[COLS] = vals.astype(int)
    if verbose:
        n_doi = int((out[COLS].to_numpy() != train[COLS].to_numpy()).sum())
        print(f"[va_nhan] đã áp {len(va)} dòng vá → {n_doi} ô đổi trên {va['id'].nunique()} review | md5 {h}", flush=True)
    return out


def lan_sang_du_lieu_sinh(extra, train_goc, train_moi):
    g = train_goc.set_index(train_goc["id"].astype(str))[COLS]
    m = train_moi.set_index(train_moi["id"].astype(str))[COLS]
    out = extra.copy()
    sid = out["src_id"].astype(str)
    co = sid.isin(g.index).to_numpy()
    old = g.reindex(sid).to_numpy()
    new = m.reindex(sid).to_numpy()
    cur = out[COLS].to_numpy()
    doi = co[:, None] & (old != new) & (cur == old)
    cur = np.where(doi, new, cur)
    for k in range(len(ASPECTS)):
        cur[:, 3 * k] = np.maximum(cur[:, 3 * k], np.maximum(cur[:, 3 * k + 1], cur[:, 3 * k + 2]))
    out[COLS] = cur.astype(int)
    return out, int(doi.sum())


def doc_id_holdout(path, train_ids):
    ids = pd.read_csv(path, dtype={"id": str})["id"]
    if ids.empty or ids.isna().any() or not ids.is_unique or not ids.isin(train_ids).all():
        raise ValueError(f"ID holdout rỗng, trùng hoặc ngoài train: {path}")
    return set(ids)


def doc_doi_chieu_anh(path, ids):
    review = pd.read_csv(path, sep="|", keep_default_na=False, dtype=str)
    expected = ["id", "aspect", "state", "reason"]
    if list(review) != expected or review.duplicated(["id", "aspect"]).any():
        raise ValueError(f"Sai cột hoặc trùng ID/khía cạnh trong {path}")
    if (not review.id.isin(ids).all() or not review.aspect.isin(ASPECTS).all()
            or not review.state.isin(("-", "N", "K", "C", "KC")).all()
            or review.reason.str.strip().eq("").any()):
        raise ValueError(f"ID, khía cạnh, trạng thái hoặc lý do không hợp lệ trong {path}")
    return review.itertuples(index=False)


def gia_tri_trang_thai(state):
    return [int(state != "-"), int("K" in state), int("C" in state)]
