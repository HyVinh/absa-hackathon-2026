import json
import os
import platform
import sys
from importlib.metadata import version

import torch


def _v(k):
    try:
        return version(k)
    except Exception:
        return None


cpu = platform.processor()
try:
    cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
except Exception:
    pass
ram = None
try:
    ram = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 2 ** 20, 1)
except Exception:
    pass
g = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
info = {
    "he_dieu_hanh": platform.platform(), "python": sys.version.split()[0], "cpu": cpu, "so_nhan_cpu": os.cpu_count(), "ram_gb": ram,
    "gpu": g.name if g else None, "vram_gb": round(g.total_memory / 2 ** 30, 1) if g else None,
    "cuda_torch": torch.version.cuda, "driver": None,
    "thu_vien": {k: _v(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy", "pandas", "scikit-learn", "scipy")},
}
try:
    import subprocess
    info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except Exception:
    pass
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bao_cao", "cau_hinh_may.json")
json.dump(info, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in info.items():
    print(f"{k}: {v}")
