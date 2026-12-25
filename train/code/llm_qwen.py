import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PRESETS = {
    "qwen35_9b": {"id": "Qwen/Qwen3.5-9B-Base", "rev": "68c46c4b3498877f3ef123c856ecfde50c39f404",
                  "n_lora_modules": 200, "n_in_proj_ab": 48, "run": "qwen35_9b_lora"},
    "qwen35_9b_inst": {"id": "Qwen/Qwen3.5-9B", "rev": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                       "n_lora_modules": 200, "n_in_proj_ab": 48, "run": "qwen35_9b_inst_lora"},
    "qwen3_8b": {"id": "Qwen/Qwen3-8B-Base", "rev": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
                 "n_lora_modules": 252, "n_in_proj_ab": 0, "run": "qwen3_8b_lora"},
    "qwen3_8b_inst": {"id": "Qwen/Qwen3-8B", "rev": "b968826d9c46dd6066d109eabc6255188de91218",
                      "n_lora_modules": 252, "n_in_proj_ab": 0, "run": "qwen3_8b_inst_lora"},
    "sailor2_8b": {"id": "sail/Sailor2-8B-Chat", "rev": "577d5b2745863cec11e1b2f1c92586a91cea446e",
                   "n_lora_modules": 224, "n_in_proj_ab": 0, "run": "sailor2_8b_lora"},
    "sealion_8b": {"id": "aisingapore/Llama-SEA-LION-v3-8B", "rev": "60a1eb5e1715c1ddab28718c8659defa6d1c6397",
                   "n_lora_modules": 224, "n_in_proj_ab": 0, "run": "sealion_8b_lora", "bos": True, "pad_id": 128004},
    "sealion_8b_it": {"id": "aisingapore/Llama-SEA-LION-v3-8B-IT", "rev": "8c47429ff91723eb72dc2845e6d6f47ef6d49e18",
                      "n_lora_modules": 224, "n_in_proj_ab": 0, "run": "sealion_8b_it_lora", "bos": True, "pad_id": 128004},
    "gemma2_9b_it": {"id": "google/gemma-2-9b-it", "rev": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
                     "n_lora_modules": 294, "n_in_proj_ab": 0, "run": "gemma2_9b_it_lora", "bos": True, "pad_id": 0},
    "gemma_sealion_9b_it": {"id": "aisingapore/Gemma-SEA-LION-v3-9B-IT", "rev": "c519e6d7bdb03cb530e76690600bae4327fc63fb",
                            "n_lora_modules": 294, "n_in_proj_ab": 0, "run": "gemma_sealion_9b_it_lora", "bos": True, "pad_id": 0},
    "mistral_7b_it": {"id": "mistralai/Mistral-7B-Instruct-v0.3", "rev": "c170c708c41dac9275d15a8fff4eca08d52bab71",
                      "n_lora_modules": 224, "n_in_proj_ab": 0, "run": "mistral_7b_it_lora", "bos": True, "pad_id": 2},
}
PRESET_NAME = os.environ.get("ABSA_LLM", "qwen35_9b")
PRESET = PRESETS[PRESET_NAME]
MODEL_ID, REVISION = PRESET["id"], PRESET["rev"]
MAX_LEN = 384
PREFIX = "Đánh giá khách sạn:\n"
INTRO = "\n\nĐánh giá theo từng khía cạnh:"
INTRO_PASS2 = "\n\nChốt lại từng khía cạnh:"
ASPECT_NAMES = ["Nhân viên", "Sạch sẽ", "Vị trí", "Phòng", "Giá trị so với giá", "Ăn uống", "Tiện nghi khách sạn"]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj"]
SKIP_QUANT = ["in_proj_a", "in_proj_b", "lm_head"]


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    if tok.pad_token_id is None and PRESET.get("pad_id") is not None:
        tok.pad_token = tok.convert_ids_to_tokens(PRESET["pad_id"])
    assert tok.pad_token_id is not None, f"{MODEL_ID}: tokenizer không có pad"
    return tok


def read_guideline(path):
    guideline = Path(path).read_bytes().decode("utf-8")
    if not guideline.strip():
        raise ValueError(f"File hướng dẫn rỗng: {path}")
    return guideline


class Encoder:

    def __init__(self, tok, max_len=MAX_LEN, guideline=None, two_pass=False):
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.tok = tok
        self.guideline = guideline
        self.two_pass = bool(two_pass)
        self.guideline_tokens = enc("\n" + guideline + "\n\n") if guideline is not None else []
        self.max_len = max_len + len(self.guideline_tokens)
        self.prefix = enc(PREFIX)
        if PRESET.get("bos"):
            self.prefix = [tok.bos_token_id] + self.prefix
        if self.guideline_tokens:
            self.prefix += self.guideline_tokens
        suffix, offs = enc(INTRO), []
        for name in ASPECT_NAMES:
            suffix = suffix + enc("\n" + name + ":")
            offs.append(len(suffix) - 1)
        if self.two_pass:
            len_pass1 = len(suffix)
            suffix = suffix + enc(INTRO_PASS2)
            offs = []
            for name in ASPECT_NAMES:
                suffix = suffix + enc("\n" + name + ":")
                offs.append(len(suffix) - 1)
            self.max_len += len(suffix) - len_pass1
        self.suffix, self.offs = suffix, offs
        self.max_review = self.max_len - len(self.prefix) - len(self.suffix)
        assert self.max_review > 200, self.max_review

    def guideline_metadata(self):
        meta = {}
        if self.guideline is not None:
            meta.update({
                "guideline": self.guideline,
                "guideline_md5": hashlib.md5(self.guideline.encode("utf-8")).hexdigest(),
                "guideline_tokens": len(self.guideline_tokens),
                "max_len": self.max_len,
            })
        if self.two_pass:
            meta["two_pass"] = True
            meta["max_len"] = self.max_len
        return meta

    @classmethod
    def from_adapter(cls, tok, adapter_dir):
        path = Path(adapter_dir) / "absa_meta.json"
        if not path.is_file():
            return cls(tok)
        meta = json.loads(path.read_text(encoding="utf-8"))
        encoder = cls(tok, max_len=int(meta.get("max_len", MAX_LEN)),
                      guideline=meta.get("guideline"), two_pass=bool(meta.get("two_pass", False)))
        fields = ("guideline", "guideline_md5", "guideline_tokens", "two_pass")
        if any(meta.get(field) for field in fields):
            expected = encoder.guideline_metadata()
            if not expected or any(meta.get(key) != value for key, value in expected.items() if key != "max_len"):
                raise ValueError(f"Metadata hướng dẫn hoặc số token không khớp: {path}")
        return encoder

    def __call__(self, texts):
        out = []
        for ids in self.tok(list(texts), add_special_tokens=False)["input_ids"]:
            if len(ids) > self.max_review:
                h = self.max_review // 2
                ids = ids[:h] + ids[-(self.max_review - h):]
            base = len(self.prefix) + len(ids)
            out.append((self.prefix + ids + self.suffix, [base + o for o in self.offs]))
        return out

    def describe(self):
        return {"prefix_len": len(self.prefix), "suffix_len": len(self.suffix), "max_review": self.max_review,
                "token_tai_vi_tri": [self.tok.decode([self.suffix[o]]) for o in self.offs]}


def collate(items, pad_id):
    L = max(len(s) for s, _ in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), L), dtype=torch.long)
    for i, (s, _) in enumerate(items):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    pos = torch.tensor([p for _, p in items], dtype=torch.long)
    return ids, mask, pos


class AspectHead(nn.Module):
    def __init__(self, hidden, use_aux=False, aux_blend=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.lin = nn.ModuleList([nn.Linear(hidden, 3) for _ in range(7)])
        self.use_aux = bool(use_aux)
        self.aux_blend = float(aux_blend) if self.use_aux else 0.0
        if self.use_aux:
            self.aux = nn.ModuleList([nn.Linear(hidden, 5) for _ in range(7)])

    def init_bias(self, prior, aux_prior=None):
        p = np.clip(np.asarray(prior, dtype=np.float64), 1e-4, 1 - 1e-4)
        with torch.no_grad():
            for k in range(7):
                self.lin[k].bias.copy_(torch.tensor(np.log(p[3 * k:3 * k + 3] / (1 - p[3 * k:3 * k + 3]))))
            if self.use_aux and aux_prior is not None:
                p5 = np.clip(np.asarray(aux_prior, dtype=np.float64), 1e-4, 1.0)
                p5 = p5 / p5.sum(axis=-1, keepdims=True)
                for k in range(7):
                    self.aux[k].bias.copy_(torch.tensor(np.log(p5[k])))

    def forward(self, g, return_aux=False):
        g = self.norm(g.float())
        main = torch.cat([self.lin[k](g[:, k]) for k in range(7)], 1)
        if return_aux:
            aux = torch.stack([self.aux[k](g[:, k]) for k in range(7)], 1) if self.use_aux else None
            return main, aux
        if not self.use_aux or self.aux_blend <= 0:
            return main
        with torch.amp.autocast(device_type=g.device.type, enabled=False):
            aux = torch.stack([self.aux[k](g[:, k].float()) for k in range(7)], 1).float()
            pa = aux.softmax(-1)
            p_aux = torch.stack([1.0 - pa[..., 0], pa[..., 2] + pa[..., 4], pa[..., 3] + pa[..., 4]], -1).reshape(len(main), 21)
            p = ((1.0 - self.aux_blend) * torch.sigmoid(main.float()) + self.aux_blend * p_aux).clamp(1e-6, 1.0 - 1e-6)
            return torch.log(p) - torch.log1p(-p)


class QwenABSA(nn.Module):
    def __init__(self, backbone, hidden, use_aux=False, aux_blend=0.0):
        super().__init__()
        self.backbone = backbone
        self.head = AspectHead(hidden, use_aux=use_aux, aux_blend=aux_blend).float()

    def forward(self, ids, mask, pos, return_aux=False):
        h = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        g = torch.gather(h, 1, pos.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        return self.head(g, return_aux=return_aux)


def bnb_config(compute_dtype):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=compute_dtype, llm_int8_skip_modules=SKIP_QUANT)


def load_backbone(compute_dtype, device=0):
    kw = dict(revision=REVISION, torch_dtype=compute_dtype, quantization_config=bnb_config(compute_dtype),
              device_map={"": device}, output_loading_info=True)
    if PRESET_NAME not in ("qwen35_9b", "qwen35_9b_inst"):
        from transformers import AutoModel
        model, info = AutoModel.from_pretrained(MODEL_ID, **kw)
        info = {k: sorted(map(str, v)) for k, v in info.items() if isinstance(v, (list, set))}
        info["class"] = type(model).__name__
        model.config.use_cache = False
        return model, info
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextModel
    try:
        model, info = Qwen3_5TextModel.from_pretrained(MODEL_ID, **kw)
        info = {k: sorted(map(str, v)) for k, v in info.items() if isinstance(v, (list, set))}
        info["class"] = "Qwen3_5TextModel"
    except Exception as e:
        full, info = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, **kw)
        info = {k: sorted(map(str, v)) for k, v in info.items() if isinstance(v, (list, set))}
        info["class"] = f"Qwen3_5ForCausalLM.model (TextModel lỗi: {type(e).__name__}: {str(e)[:200]})"
        model = full.model
        del full.lm_head
    model.config.use_cache = False
    torch.cuda.empty_cache()
    return model, info


def add_lora(backbone, r=16, alpha=32, dropout=0.05, grad_ckpt=True):
    from peft import LoraConfig, get_peft_model
    if grad_ckpt:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none")
    model = get_peft_model(backbone, cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model


def save_model(model, out_dir, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    model.backbone.save_pretrained(out_dir)
    torch.save({k: v.detach().float().cpu() for k, v in model.head.state_dict().items()}, os.path.join(out_dir, "head.pt"))
    head_meta = {"use_aux": True, "aux_blend": float(model.head.aux_blend)} if getattr(model.head, "use_aux", False) else {}
    with open(os.path.join(out_dir, "absa_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"model_id": MODEL_ID, "revision": REVISION, "max_len": MAX_LEN, "prefix": PREFIX, "intro": INTRO,
                   "aspect_names": ASPECT_NAMES, **head_meta, **(extra or {})}, f, ensure_ascii=False, indent=1)


def load_for_inference(adapter_dir, compute_dtype, device=0):
    from peft import PeftModel
    meta_path = os.path.join(adapter_dir, "absa_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8"))
    if (meta.get("model_id"), meta.get("revision")) != (MODEL_ID, REVISION):
        raise ValueError(f"{adapter_dir} được train trên {meta.get('model_id')}@{meta.get('revision')}, nhưng ABSA_LLM={PRESET_NAME} "
                         f"nạp {MODEL_ID}@{REVISION}. Đặt đúng biến môi trường ABSA_LLM.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    backbone, info = load_backbone(compute_dtype, device)
    backbone = PeftModel.from_pretrained(backbone, adapter_dir)
    model = QwenABSA(backbone, backbone.config.hidden_size,
                     use_aux=bool(meta.get("use_aux", False)), aux_blend=float(meta.get("aux_blend", 0.0)))
    model.head.load_state_dict(torch.load(os.path.join(adapter_dir, "head.pt"), map_location="cpu", weights_only=True))
    model.head.to(f"cuda:{device}")
    model.eval()
    return model, info


@torch.no_grad()
def predict(model, items, pad_id, bs=8, amp_dtype=torch.float16):
    model.eval()
    dev = next(model.head.parameters()).device
    order = np.argsort([len(s) for s, _ in items], kind="stable")
    out = np.zeros((len(items), 21), np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids, mask, pos = collate([items[j] for j in idx], pad_id)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            lg = model(ids.to(dev), mask.to(dev), pos.to(dev))
        out[idx] = lg.float().cpu().numpy()
    return out
