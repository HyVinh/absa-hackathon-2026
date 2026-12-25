import sys
import numpy as np
from scipy.special import expit
O, out = sys.argv[1], sys.argv[2]
g = expit(np.load(f"{O}/gemma2_9b_it_chuan_hoa/oof_logits.npy").astype(np.float64))
q = expit(np.load(f"{O}/qwen35_quyuoc_ae73724498cd_lr1_w25/oof_logits.npy").astype(np.float64))
np.save(out, (0.65 * g + 0.35 * q).astype(np.float32))
print("đã ghi", out)
