import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from va_nhan import COLS, ap_va, lan_sang_du_lieu_sinh, md5_file


def gia_train():
    t = pd.DataFrame({"id": ["a", "b", "c"], "text": ["x", "y", "z"]})
    for c in COLS:
        t[c] = 0
    t.loc[0, ["phong_nhac", "phong_khen"]] = 1
    t.loc[1, ["tien_nghi_nhac", "tien_nghi_khen"]] = 1
    return t


def ghi(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
    pd.DataFrame(rows, columns=["id", "cot", "cu", "moi", "ly_do"]).to_csv(f.name, index=False)
    return f.name


def test_ap_va_co_ban():
    t = gia_train()
    p = ghi([["b", "tien_nghi_khen", 1, 0, "B.5"], ["b", "tien_nghi_nhac", 1, 0, "B.5"], ["c", "an_uong_che", 0, 1, "B.4"]])
    out = ap_va(t, p, verbose=False)
    assert out.loc[1, "tien_nghi_khen"] == 0 and out.loc[1, "tien_nghi_nhac"] == 0
    assert out.loc[2, "an_uong_che"] == 1 and out.loc[2, "an_uong_nhac"] == 1, "thêm chê phải tự bật nhắc"
    assert (t[COLS].values == gia_train()[COLS].values).all(), "không được sửa train gốc tại chỗ"
    assert (out.loc[0, COLS].values == t.loc[0, COLS].values).all()


def test_sai_cu_va_md5():
    t = gia_train()
    p = ghi([["a", "phong_khen", 0, 1, "sai phiên bản"]])
    try:
        ap_va(t, p, verbose=False)
        raise AssertionError("phải báo lỗi khi 'cu' khác train.csv")
    except AssertionError as e:
        assert "khác train.csv" in str(e)
    p2 = ghi([["a", "phong_khen", 1, 0, "ok"]])
    try:
        ap_va(t, p2, md5="0" * 32, verbose=False)
        raise AssertionError("phải báo lỗi khi md5 lệch")
    except AssertionError as e:
        assert "MD5" in str(e)
    assert ap_va(t, p2, md5=md5_file(p2), verbose=False).loc[0, "phong_khen"] == 0
    try:
        ap_va(t, "/khong/co/file.csv", verbose=False)
        raise AssertionError("phải báo thiếu file")
    except AssertionError as e:
        assert "THIẾU" in str(e)


def test_lan_sang_du_lieu_sinh():
    t = gia_train()
    moi = ap_va(t, ghi([["b", "tien_nghi_khen", 1, 0, "B.5"]]), verbose=False)
    ex = pd.DataFrame({"src_id": ["b", "b", "a", "doi_chung_1"], "text": ["b1", "b2", "a1", "d"]})
    for c in COLS:
        ex[c] = 0
    ex.loc[0, ["tien_nghi_nhac", "tien_nghi_khen"]] = 1
    ex.loc[1, ["tien_nghi_nhac", "tien_nghi_che"]] = 1
    out, n = lan_sang_du_lieu_sinh(ex, t, moi)
    assert n == 1 and out.loc[0, "tien_nghi_khen"] == 0 and out.loc[1, "tien_nghi_che"] == 1
    assert (out.loc[2:, COLS].values == ex.loc[2:, COLS].values).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("qua", k)
    print("TẤT CẢ QUA")
