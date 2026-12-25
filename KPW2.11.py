import argparse
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in ("nhac", "khen", "che")]


TEN_NHOM = "KPW2.11"
THU_VIEN = ("python==3.13.16 torch==2.14.1 transformers==5.23.0 peft==0.22.0 bitsandbytes==0.50.2 accelerate==1.16.0 "
            "tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==1.33.0 numpy==2.4.6 pandas==2.2.3")

import gc
import hashlib
import io
import re
import shutil
import subprocess
import unicodedata

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
for _goi in ("torchvision", "torchaudio", "torchao"):
    sys.modules.setdefault(_goi, None)

import torch
from torch import nn

THU_TU = ("gemma", "qwen", "cafe", "cafe_pro")
TEN_MODEL = {"gemma": "Gemma-2-9B-it + LoRA", "qwen": "Qwen3.5-9B-Base + LoRA", "cafe": "CafeBERT", "cafe_pro": "CafeBERT-Pro"}
SO_FOLD = 5
KET_THUC = pickle.dumps({"het": "KPW2.11.pkl"}, protocol=4)

LINK_PKL = "https://drive.google.com/uc?id=1k2GG299OqRw7-Wf7UL7gyT0YlEjeXdUX"

MODEL_GOC = {
    "gemma": {"nguon": [("unsloth/gemma-2-9b-it", "fc7d4737cda11c3a19af2b722319e846670b4d89"),
                        ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819")],
              "drive": "https://drive.google.com/drive/folders/1m2GXir2pNGyshjxGaQunXNG_ZvmorRac",
              "max_len": 768, "bos": True, "pad": 0},
    "qwen": {"nguon": [("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404")],
             "drive": "https://drive.google.com/drive/folders/1ybthA6c7tGssyZ5njp8z2AGhJjsqJ8Lh",
             "max_len": 384, "bos": False, "pad": None},
}
TIEN_TO = "Đánh giá khách sạn:\n"
HAU_TO = "\n\nĐánh giá theo từng khía cạnh:"
TEN_KHIA_CANH = ["Nhân viên", "Sạch sẽ", "Vị trí", "Phòng", "Giá trị so với giá", "Ăn uống", "Tiện nghi khách sạn"]
LO_TOKEN, LO_MAU = 4096, 32

CAFE = {"cafe": {"max_len": 256, "dau": 128, "gop_lop": False}, "cafe_pro": {"max_len": 384, "dau": 192, "gop_lop": True}}
AUX = 0.3

HIEU_CHINH_NEN = {
    "gemma": ([1.751737, 1.66266, 1.76023],
        [-0.799562, -0.945102, -0.913351, -0.422295, -0.306516, -0.993043, -0.556804,
         -0.529531, -1.124266, -0.199562, -0.273003, -0.430824, -0.540902, -0.341119,
         -1.184234, -0.790293, -0.50569, -0.78146, 0.085231, 0.362335, -0.174404]),
    "qwen": ([1.637322, 1.569743, 1.577106],
        [-0.543585, -0.646844, -0.680896, -0.133996, -0.149277, -0.524321, -0.397637,
         -0.474711, -1.111995, -0.066488, -0.238131, -0.300568, -0.564016, -0.598369,
         -0.952119, -0.577772, -0.396747, -0.598254, 0.088672, 0.195763, -0.129933]),
    "cafe": ([1.680578, 1.627434, 1.651953],
        [-0.770065, -0.838283, -0.742122, -0.711834, -0.590946, -1.05477, -0.681575,
         -0.6561, -0.974179, -0.24554, -0.338699, -0.351799, -0.721765, -0.636928,
         -1.118445, -0.935763, -0.693381, -0.814436, -0.186227, 0.064214, -0.302325]),
    "cafe_pro": ([1.410901, 1.374068, 1.37821],
        [-0.953766, -1.076242, -0.76822, -0.683036, -0.675726, -0.870515, -0.599152,
         -0.550124, -0.930381, -0.244843, -0.373979, -0.28198, -0.757149, -0.619081,
         -1.04647, -0.966665, -0.628426, -0.655108, -0.077261, 0.146848, -0.161988]),
}
HIEU_CHINH_RIENG = {
    (0.0, "bcts"): {
        "gemma": ([1.751737, 1.662657, 1.76023],
            [-0.799561, -0.94512, -0.913356, -0.422293, -0.306501, -0.99304, -0.556807,
             -0.529543, -1.124264, -0.199564, -0.273005, -0.430823, -0.540906, -0.341117,
             -1.184229, -0.790295, -0.505687, -0.781456, 0.085236, 0.362327, -0.174395]),
        "qwen": ([1.637322, 1.569743, 1.577106],
            [-0.543585, -0.646847, -0.680894, -0.133997, -0.149277, -0.524325, -0.397637,
             -0.474712, -1.111991, -0.066489, -0.238133, -0.300568, -0.564016, -0.598369,
             -0.952117, -0.577772, -0.396748, -0.598256, 0.088672, 0.19576, -0.129935]),
        "cafe_pro": ([1.410901, 1.374067, 1.378216],
            [-0.953766, -1.076248, -0.768246, -0.683036, -0.675716, -0.870515, -0.599152,
             -0.550127, -0.930374, -0.244843, -0.373975, -0.281946, -0.757149, -0.619081,
             -1.046496, -0.966665, -0.628431, -0.655119, -0.077261, 0.14686, -0.161932]),
    },
    (0.0, "temp"): {
        "gemma": ([1.791036, 1.683265, 1.675782], None),
        "qwen": ([1.672278, 1.578198, 1.518389], None),
        "cafe_pro": ([1.441715, 1.376191, 1.318174], None),
    },
    (0.5, "bcts"): {
        "gemma": ([1.586792, 1.515483, 1.598346],
            [-0.511189, -0.614842, -0.615918, -0.330784, -0.264293, -0.804696, -0.405912,
             -0.391057, -0.778342, -0.206162, -0.20191, -0.374259, -0.359602, -0.274744,
             -0.773159, -0.470524, -0.311656, -0.487514, 0.042185, 0.229374, -0.140333]),
        "qwen": ([1.494064, 1.448039, 1.445465],
            [-0.287828, -0.359654, -0.40792, -0.025106, -0.060074, -0.305666, -0.225459,
             -0.330104, -0.762852, -0.06871, -0.177715, -0.241993, -0.383677, -0.560809,
             -0.50258, -0.309982, -0.246867, -0.371448, 0.023576, 0.022521, -0.110139]),
        "cafe_pro": ([1.309179, 1.282825, 1.281602],
            [-0.711366, -0.816571, -0.512213, -0.62202, -0.666456, -0.70362, -0.427162,
             -0.416313, -0.581868, -0.237087, -0.325561, -0.233062, -0.628397, -0.604899,
             -0.763515, -0.735597, -0.508576, -0.482068, -0.126269, -0.029017, -0.131218]),
    },
    (0.5, "temp"): {
        "gemma": ([1.59919, 1.516219, 1.535095], None),
        "qwen": ([1.505142, 1.440591, 1.402301], None),
        "cafe_pro": ([1.319235, 1.27076, 1.235718], None),
    },
    (1.0, "bcts"): {
        "gemma": ([1.333966, 1.290045, 1.379766],
            [-0.00644, -0.042258, -0.186504, -0.17611, -0.183486, -0.540257, -0.17324,
             -0.182248, -0.300813, -0.216583, -0.074619, -0.295375, -0.083353, -0.169086,
             -0.185774, 0.025812, 0.005629, -0.059133, -0.020869, 0.042774, -0.084068]),
        "qwen": ([1.285491, 1.272966, 1.27141],
            [0.127066, 0.112105, -0.036491, 0.13744, 0.086199, 0.007369, 0.033342,
             -0.131162, -0.293407, -0.069337, -0.076542, -0.155366, -0.124261, -0.527072,
             0.103766, 0.086102, -0.015804, -0.054901, -0.070946, -0.221614, -0.082018]),
        "cafe_pro": ([1.171136, 1.15739, 1.162723],
            [-0.334254, -0.405833, -0.193403, -0.537618, -0.650828, -0.482467, -0.178407,
             -0.226034, -0.153825, -0.219228, -0.251625, -0.163577, -0.475072, -0.593822,
             -0.404992, -0.396841, -0.347283, -0.25731, -0.191731, -0.264642, -0.085799]),
    },
}

W_THUONG = {"gemma": 0.55, "qwen": 0.30, "cafe": 0.15}
W_KHO = {"gemma": 0.70, "qwen": 0.15, "cafe_pro": 0.15}
NGUONG_NEN = {
    "nhan_vien_nhac": 0.45, "nhan_vien_khen": 0.435, "nhan_vien_che": 0.495,
    "sach_se_nhac": 0.46, "sach_se_khen": 0.515, "sach_se_che": 0.415,
    "vi_tri_nhac": 0.455, "vi_tri_khen": 0.505, "vi_tri_che": 0.375,
    "phong_nhac": 0.48, "phong_khen": 0.51, "phong_che": 0.47,
    "gia_tri_nhac": 0.54, "gia_tri_khen": 0.535, "gia_tri_che": 0.375,
    "an_uong_nhac": 0.495, "an_uong_khen": 0.515, "an_uong_che": 0.445,
    "tien_nghi_nhac": 0.505, "tien_nghi_khen": 0.455, "tien_nghi_che": 0.46,
}

W_KHO_RIENG = (0.70, 0.15, 0.15)
CONG_THUC = {
    "nhan_vien_khen": (1.0, "bcts", "lin",   (0.70, 0.20, 0.10), 150, True,  0.455),
    "nhan_vien_che":  (0.0, "bcts", "lin",   (0.50, 0.10, 0.40),  80, False, 0.410),
    "sach_se_khen":   (1.0, "bcts", "logit", (0.35, 0.25, 0.40), 150, True,  0.355),
    "sach_se_che":    (1.0, "bcts", "lin",   (0.70, 0.30, 0.00),   0, False, 0.680),
    "vi_tri_khen":    (0.0, "bcts", "logit", (0.30, 0.40, 0.30),   0, True,  0.380),
    "vi_tri_che":     (0.5, "bcts", "lin",   (0.50, 0.10, 0.40), 150, True,  0.405),
    "phong_khen":     (0.0, "temp", "logit", (0.40, 0.25, 0.35), 150, False, 0.580),
    "phong_che":      (0.0, "temp", "lin",   (0.50, 0.20, 0.30), 150, True,  0.480),
    "gia_tri_khen":   (0.0, "bcts", "lin",   (0.60, 0.40, 0.00), 150, True,  0.550),
    "an_uong_khen":   (0.0, "bcts", "lin",   (1.00, 0.00, 0.00), 150, True,  0.340),
    "tien_nghi_khen": (0.5, "temp", "logit", (0.30, 0.45, 0.25),  80, True,  0.430),
    "tien_nghi_che":  (1.0, "bcts", "lin",   (0.60, 0.40, 0.00),  80, True,  0.390),
}

_CHU = "a-zA-Zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
_THANH = {**{c: ("a", i) for i, c in enumerate("àáảãạ")}, **{c: ("e", i) for i, c in enumerate("èéẻẽẹ")},
          **{c: ("y", i) for i, c in enumerate("ỳýỷỹỵ")}, **{c: ("ư", i) for i, c in enumerate("ừứửữự")}}
_RE_OA = re.compile(rf"o([àáảãạèéẻẽẹ])(?![{_CHU}])")
_RE_UY = re.compile(rf"(?<!q)u([ỳýỷỹỵ])(?![{_CHU}])")
_RE_UO = re.compile(r"([ừứửữự])ơ")


def tien_xu_ly(text):
    t = unicodedata.normalize("NFC", str(text))
    t = _RE_UO.sub(lambda m: "ư" + "ờớởỡợ"[_THANH[m.group(1)][1]], t)
    t = _RE_OA.sub(lambda m: "òóỏõọ"[_THANH[m.group(1)][1]] + _THANH[m.group(1)][0], t)
    t = _RE_UY.sub(lambda m: "ùúủũụ"[_THANH[m.group(1)][1]] + "y", t)
    return re.sub(r"\s+", " ", t).strip()


def cau_kho(texts, so_tu):
    ra = []
    for t in texts:
        chu = [c for c in t if c.isalpha()]
        khong_dau = len(chu) >= 15 and sum(ord(c) > 127 for c in chu) / len(chu) < 0.03
        ra.append(len(t.split()) > so_tu or khong_dau)
    return np.array(ra, dtype=bool)


def nap_model(duong_dan_pkl):
    duong_dan_pkl = Path(duong_dan_pkl)
    if not duong_dan_pkl.is_file() and LINK_PKL:
        print(f"Chưa có {duong_dan_pkl.name}, tải từ {LINK_PKL}", flush=True)
        subprocess.run([sys.executable, "-m", "gdown", LINK_PKL, "-O", str(duong_dan_pkl)], check=True)
    with open(duong_dan_pkl, "rb") as f:
        goi = pickle.load(f)
        vi_tri = f.tell()
        f.seek(-len(KET_THUC), os.SEEK_END)
        if f.read() != KET_THUC:
            sys.exit(f"LỖI: {duong_dan_pkl} chưa tải đủ")
    can = [f"{m}/fold{k}" for m in THU_TU for k in range(SO_FOLD)]
    if [p["ten"] for p in goi["phan"]] != can:
        sys.exit(f"LỖI: {duong_dan_pkl} thiếu phần")
    if not torch.cuda.is_available():
        sys.exit("LỖI: cần GPU (Colab: Runtime -> Change runtime type -> T4 GPU)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {**goi, "pkl": duong_dan_pkl, "vi_tri": vi_tri}


def doc_phan(goi):
    with open(goi["pkl"], "rb") as f:
        f.seek(goi["vi_tri"])
        for p in goi["phan"]:
            phan = pickle.load(f)
            if phan["ten"] != p["ten"]:
                sys.exit(f"LỖI: sai thứ tự phần {phan['ten']}")
            for ten, tt in p["file"].items():
                nd = phan["thu_muc"][ten]
                if len(nd) != tt["size"] or hashlib.sha256(nd).hexdigest() != tt["sha256"]:
                    sys.exit(f"LỖI: {phan['ten']}/{ten} hỏng, tải lại KPW2.11.pkl")
            nd = None
            yield phan.pop("thu_muc")


def don_bo_nho():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tai_goc(ten):
    from huggingface_hub import snapshot_download
    c = MODEL_GOC[ten]
    for lan in range(4):
        for i, (repo, rev) in enumerate(c["nguon"]):
            try:
                return snapshot_download(repo, revision=rev, token=False if i == 0 else None, max_workers=4,
                                         allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
            except Exception as e:
                print(f"  tải {repo} lỗi ({type(e).__name__}: {str(e)[:150]})", flush=True)
        time.sleep(20 * (lan + 1))
    dich = Path(f"model_goc_{ten}")
    print(f"  tải bản dự phòng từ {c['drive']}", flush=True)
    subprocess.run([sys.executable, "-m", "gdown", "--folder", c["drive"], "-O", str(dich)], check=True)
    return str(next(dich.rglob("config.json")).parent)


class DauRa(nn.Module):

    def __init__(self, h):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.lin = nn.ModuleList([nn.Linear(h, 3) for _ in range(7)])

    def forward(self, g):
        g = self.norm(g.float())
        return torch.cat([lop(g[:, k]) for k, lop in enumerate(self.lin)], 1)


def nap_goc(ten, duong):
    from transformers import BitsAndBytesConfig
    if ten == "qwen":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel as Lop
    else:
        from transformers import AutoModel as Lop
    luong_tu = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.float32,
                                  llm_int8_skip_modules=["in_proj_a", "in_proj_b", "lm_head"])
    m, tt = Lop.from_pretrained(duong, dtype=torch.float32, quantization_config=luong_tu, device_map={"": 0},
                                output_loading_info=True)
    if tt["missing_keys"]:
        sys.exit(f"LỖI: model gốc thiếu trọng số {sorted(tt['missing_keys'])[:3]}")
    m.config.use_cache = False
    return m


def nap_adapter(m, thu_muc):
    from peft import PeftModel
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tam:
        for ten, nd in thu_muc.items():
            (Path(tam) / ten).write_bytes(nd)
        if isinstance(m, PeftModel):
            kq = m.load_adapter(tam, adapter_name="default")
            if kq.unexpected_keys or any("lora_" in k for k in kq.missing_keys):
                sys.exit(f"LỖI: adapter không khớp {kq}")
        else:
            m = PeftModel.from_pretrained(m, tam)
    return m.eval()


def ma_hoa_llm(tok, texts, max_len, bos):
    def enc(s):
        return tok(s, add_special_tokens=False)["input_ids"]
    dau = ([tok.bos_token_id] if bos else []) + enc(TIEN_TO)
    cuoi, vi_tri = enc(HAU_TO), []
    for ten in TEN_KHIA_CANH:
        cuoi = cuoi + enc("\n" + ten + ":")
        vi_tri.append(len(cuoi) - 1)
    toi_da = max_len - len(dau) - len(cuoi)
    ra = []
    for ids in tok(list(texts), add_special_tokens=False)["input_ids"]:
        if len(ids) > toi_da:
            h = toi_da // 2
            ids = ids[:h] + ids[-(toi_da - h):]
        ra.append((dau + ids + cuoi, [len(dau) + len(ids) + v for v in vi_tri]))
    return ra


def chia_lo(do_dai):
    ra, lo = [], []
    for i in np.argsort(do_dai, kind="stable"):
        if lo and (len(lo) == LO_MAU or (len(lo) + 1) * do_dai[i] > LO_TOKEN):
            ra.append(lo)
            lo = []
        lo.append(int(i))
    return ra + ([lo] if lo else [])


@torch.no_grad()
def logit_llm(m, dau_ra, mau, pad):
    tb = next(dau_ra.parameters()).device
    out = np.zeros((len(mau), len(COLS)), np.float32)
    viec = chia_lo([len(s) for s, _ in mau])[::-1]
    while viec:
        lo = viec.pop()
        L = max(len(mau[i][0]) for i in lo)
        ids = torch.full((len(lo), L), pad, dtype=torch.long)
        mat_na = torch.zeros((len(lo), L), dtype=torch.long)
        for d, i in enumerate(lo):
            s = mau[i][0]
            ids[d, :len(s)] = torch.tensor(s)
            mat_na[d, :len(s)] = 1
        vi_tri = torch.tensor([mau[i][1] for i in lo], dtype=torch.long, device=tb)
        try:
            h = m(input_ids=ids.to(tb), attention_mask=mat_na.to(tb), use_cache=False).last_hidden_state
            g = torch.gather(h, 1, vi_tri.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            out[lo] = dau_ra(g).float().cpu().numpy()
            het_vram = False
        except torch.cuda.OutOfMemoryError:
            if len(lo) == 1:
                raise
            het_vram = True
        if het_vram:
            don_bo_nho()
            viec += [lo[len(lo) // 2:], lo[:len(lo) // 2]]
    if not np.isfinite(out).all():
        sys.exit("LỖI: logit không hữu hạn")
    return out


def chay_llm(ten, cac_fold, texts):
    from transformers import AutoTokenizer
    c, t0 = MODEL_GOC[ten], time.time()
    duong = tai_goc(ten)
    tok = AutoTokenizer.from_pretrained(duong)
    pad = tok.pad_token_id if c["pad"] is None else c["pad"]
    mau = ma_hoa_llm(tok, texts, c["max_len"], c["bos"])
    print(f"{TEN_MODEL[ten]}: tải model gốc {time.time() - t0:.0f} giây", flush=True)
    t0 = time.time()
    m = nap_goc(ten, duong)
    dau_ra = DauRa(m.config.hidden_size).to(torch.float32)
    print(f"{TEN_MODEL[ten]}: nạp model gốc 4-bit {time.time() - t0:.0f} giây", flush=True)
    tong = np.zeros((len(texts), len(COLS)), np.float64)
    for k, thu_muc in enumerate(cac_fold):
        t0 = time.time()
        m = nap_adapter(m, thu_muc)
        dau_ra.load_state_dict(torch.load(io.BytesIO(thu_muc["head.pt"]), map_location="cpu", weights_only=True))
        dau_ra.to(next(m.parameters()).device).eval()
        tong += logit_llm(m, dau_ra, mau, pad)
        print(f"{TEN_MODEL[ten]}: fold {k} xong, {time.time() - t0:.0f} giây", flush=True)
    del m, dau_ra
    don_bo_nho()
    if shutil.disk_usage(".").free < 30e9:
        shutil.rmtree(Path(duong).parents[1] if "snapshots" in Path(duong).parts else duong, ignore_errors=True)
    return tong / SO_FOLD


class CafeBERT(nn.Module):

    def __init__(self, cfg, gop_lop):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_config(cfg)
        d = cfg.hidden_size
        self.gop_lop = gop_lop
        if gop_lop:
            self.mix_w = nn.Parameter(torch.zeros(4))
            self.mix_g = nn.Parameter(torch.ones(1))
        self.query = nn.Parameter(torch.zeros(7, d))
        self.key = nn.Linear(d, d)
        self.head = nn.ModuleList([nn.Linear(2 * d, 3) for _ in range(7)])
        self.aux = nn.ModuleList([nn.Linear(2 * d, 5) for _ in range(7)])
        self.scale = d ** -0.5

    def forward(self, ids, mat_na):
        if self.gop_lop:
            hs = self.encoder(input_ids=ids, attention_mask=mat_na, output_hidden_states=True).hidden_states
            w = self.mix_w.softmax(0)
            h = self.mix_g * sum(w[i] * hs[-4 + i] for i in range(4))
        else:
            h = self.encoder(input_ids=ids, attention_mask=mat_na).last_hidden_state
        s = torch.einsum("ad,bld->bal", self.query, self.key(h)) * self.scale
        s = s.masked_fill(mat_na[:, None, :] == 0, torch.finfo(s.dtype).min)
        gop = torch.einsum("bal,bld->bad", s.softmax(-1), h)
        z = torch.cat([gop, h[:, 0:1, :].expand_as(gop)], -1)
        chinh = torch.cat([lop(z[:, i]) for i, lop in enumerate(self.head)], -1).float()
        phu = torch.stack([lop(z[:, i]) for i, lop in enumerate(self.aux)], 1).float().softmax(-1)
        p_phu = torch.stack([1 - phu[..., 0], phu[..., 2] + phu[..., 4], phu[..., 3] + phu[..., 4]], -1).reshape(len(chinh), 21)
        p = ((1 - AUX) * torch.sigmoid(chinh) + AUX * p_phu).clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)


@torch.no_grad()
def chay_cafe(ten, cac_fold, texts, thu_muc_goc, thiet_bi="cuda"):
    from transformers import AutoConfig, AutoTokenizer
    c = CAFE[ten]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tam:
        for ten_file, nd in thu_muc_goc.items():
            (Path(tam) / ten_file).write_bytes(nd)
        cfg, tok = AutoConfig.from_pretrained(tam), AutoTokenizer.from_pretrained(tam)
    mau = [ids if len(ids) <= c["max_len"] else ids[:c["dau"]] + ids[-(c["max_len"] - c["dau"]):]
           for ids in tok(list(texts), truncation=False)["input_ids"]]
    torch.use_deterministic_algorithms(True, warn_only=True)
    m = CafeBERT(cfg, c["gop_lop"]).float().to(thiet_bi).eval()
    tong = np.zeros((len(texts), len(COLS)), np.float64)
    for k, thu_muc in enumerate(cac_fold):
        t0 = time.time()
        m.load_state_dict(torch.load(io.BytesIO(thu_muc["model.pt"]), map_location="cpu", weights_only=True))
        out = []
        for i in range(0, len(mau), 32):
            lo = mau[i:i + 32]
            L = max(map(len, lo))
            ids = torch.full((len(lo), L), tok.pad_token_id, dtype=torch.long)
            mat_na = torch.zeros((len(lo), L), dtype=torch.long)
            for d, s in enumerate(lo):
                ids[d, :len(s)] = torch.tensor(s)
                mat_na[d, :len(s)] = 1
            out.append(m(ids.to(thiet_bi), mat_na.to(thiet_bi)).float().cpu().numpy())
        tong += np.concatenate(out)
        print(f"{TEN_MODEL[ten]}: fold {k} xong, {time.time() - t0:.0f} giây", flush=True)
    del m
    don_bo_nho()
    return tong / SO_FOLD


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def hieu_chinh(z, tham_so):
    T, b = tham_so
    return sigmoid(z / np.tile(T, 7) + (0 if b is None else np.array(b)))


def gop_model(z, texts):
    p = {m: hieu_chinh(z[m], HIEU_CHINH_NEN[m]) for m in THU_TU}
    kho = cau_kho(texts, 150)[:, None]
    nen = np.where(kho, sum(w * p[m] for m, w in W_KHO.items()), sum(w * p[m] for m, w in W_THUONG.items()))
    for j, c in enumerate(COLS):
        if j % 3 and c != "tien_nghi_khen":
            nen[:, j] = np.minimum(nen[:, j], nen[:, j - j % 3])
    y = (nen >= np.array([NGUONG_NEN[c] for c in COLS])).astype(int)
    for c, (alpha, kieu, cach, w, so_tu, chan, nguong) in CONG_THUC.items():
        j = COLS.index(c)
        ps = [hieu_chinh(z[m], HIEU_CHINH_RIENG[alpha, kieu][m]) for m in ("gemma", "qwen", "cafe_pro")]

        def ensemble(w):
            if cach == "lin":
                return sum(wi * pi for wi, pi in zip(w, ps))
            return sigmoid(sum(wi * logit(pi) for wi, pi in zip(w, ps)))

        x = ensemble(w)
        if so_tu:
            x = np.where(cau_kho(texts, so_tu)[:, None], ensemble(W_KHO_RIENG), x)
        xj = np.minimum(x[:, j], x[:, j - j % 3]) if chan else x[:, j]
        y[:, j] = (xj >= nguong).astype(int)
    y = y.reshape(-1, 7, 3)
    y[..., 0] = y.max(-1)
    return y.reshape(-1, len(COLS))


def du_doan(goi, texts):
    if not texts:
        return np.zeros((0, len(COLS)), int)
    phan, z = doc_phan(goi), {}
    for m in THU_TU:
        cac_fold = (next(phan) for _ in range(SO_FOLD))
        z[m] = chay_llm(m, cac_fold, texts) if m in MODEL_GOC else chay_cafe(m, cac_fold, texts, goi["cafebert"])
    return gop_model(z, texts)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="CSV có cột id, text")
    ap.add_argument("output", help="CSV kết quả: id + 21 nhãn 0/1")
    ap.add_argument("--pkl", default=str(Path(__file__).resolve().with_suffix(".pkl")), help="mặc định: cùng tên với file .py")
    ap.add_argument("--doi-chieu", help="submission.csv đã nộp: in tỷ lệ ô nhãn khớp")
    a = ap.parse_args()

    print(f"Nhóm {TEN_NHOM}\nThư viện: {THU_VIEN}")
    df = pd.read_csv(a.input, encoding="utf-8-sig", dtype={"id": str}, keep_default_na=False)
    thieu = {"id", "text"} - set(df.columns)
    if thieu:
        sys.exit(f"LỖI: file đầu vào thiếu cột {sorted(thieu)}")
    if df["id"].duplicated().any():
        sys.exit("LỖI: file đầu vào có id trùng")

    t0 = time.time()
    model = nap_model(a.pkl)
    t1 = time.time()
    y = np.asarray(du_doan(model, [tien_xu_ly(str(t)) for t in df["text"]]))
    t2 = time.time()

    if y.shape != (len(df), len(COLS)):
        sys.exit(f"LỖI: du_doan phải trả về mảng ({len(df)}, {len(COLS)}), đang là {y.shape}")
    if not np.isin(y, (0, 1)).all():
        sys.exit("LỖI: nhãn phải là 0 hoặc 1")
    y = y.astype(int).reshape(-1, 7, 3)
    y[..., 0] = np.maximum(y[..., 0], y[..., 1:].max(axis=-1))
    kq = pd.DataFrame(y.reshape(-1, len(COLS)), columns=COLS)
    kq.insert(0, "id", df["id"].values)
    kq.to_csv(a.output, index=False)
    print(f"Đã ghi {a.output}: {len(kq)} dòng | nạp model {t1 - t0:.1f} giây, dự đoán {t2 - t1:.1f} giây")

    if a.doi_chieu:
        s = pd.read_csv(a.doi_chieu, dtype={"id": str}, encoding="utf-8-sig").set_index("id")
        if set(s.index) != set(kq["id"]) or len(s) != len(kq):
            sys.exit("LỖI: id của file đối chiếu không trùng với file đầu vào")
        z = s.loc[kq["id"], COLS].to_numpy(int).reshape(-1, 7, 3)
        z[..., 0] = np.maximum(z[..., 0], z[..., 1:].max(axis=-1))
        k = float((z == y).mean())
        print(f"Khớp {k:.2%} ô nhãn với {a.doi_chieu} -> {'ĐẠT' if k >= 0.995 else 'CHƯA ĐẠT (cần từ 99,5%)'}")


if __name__ == "__main__":
    main()
