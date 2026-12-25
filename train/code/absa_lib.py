import json, math, os, random, re, unicodedata

import numpy as np
import torch
import torch.nn as nn

from absa_metrics import (ASPECTS, SUBS, COLS, SCORED, GRID, sigmoid, f1_weighted,
                          absa_f1, enforce_nhac, best_thresholds, score_with_tuned, save_json)

ASPECT_DESC = {
    "nhan_vien": "Nhân viên: thái độ, tốc độ phục vụ, nhận phòng, trả phòng, xử lý sự cố, hóa đơn, dịch vụ",
    "sach_se": "Sạch sẽ: độ sạch phòng, phòng tắm, ga gối, hồ bơi; mùi hôi, ẩm mốc, côn trùng",
    "vi_tri": "Vị trí: khoảng cách tới biển, trung tâm, điểm tham quan; đi lại; khu vực xung quanh; tiếng ồn bên ngoài",
    "phong": "Phòng: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, tầm nhìn, cách âm, giấc ngủ",
    "gia_tri": "Giá trị so với giá: đáng tiền hay không, giá cả, phụ thu, tính tiền sai",
    "an_uong": "Ăn uống: bữa sáng, nhà hàng, bar, đồ ăn, đồ uống, thực đơn",
    "tien_nghi": "Tiện nghi khách sạn: hồ bơi chung, spa, gym, khuôn viên, tour, đưa đón, wifi, bãi đỗ xe, thang máy, sảnh",
}


def seed_everything(seed, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


_TONES = {
    **{c: ("a", i + 1) for i, c in enumerate("àáảãạ")}, **{c: ("e", i + 1) for i, c in enumerate("èéẻẽẹ")},
    **{c: ("y", i + 1) for i, c in enumerate("ỳýỷỹỵ")}, **{c: ("o", i + 1) for i, c in enumerate("òóỏõọ")},
    **{c: ("u", i + 1) for i, c in enumerate("ùúủũụ")}, **{c: ("ư", i + 1) for i, c in enumerate("ừứửữự")},
    **{c: ("ơ", i + 1) for i, c in enumerate("ờớởỡợ")},
}
_PUT = {"o": "òóỏõọ", "u": "ùúủũụ", "ơ": "ờớởỡợ"}
_LETTER = "a-zA-Zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"


_RE_OA = re.compile(rf"o([àáảãạèéẻẽẹ])(?![{_LETTER}])")
_RE_UY = re.compile(rf"(?<!q)u([ỳýỷỹỵ])(?![{_LETTER}])")
_RE_UO = re.compile(r"([ừứửữự])ơ")

TEENCODE = {
    "ksan": "khách sạn", "ks": "khách sạn", "ko": "không", "k": "không", "kh": "không", "hok": "không",
    "nv": "nhân viên", "nvien": "nhân viên", "vs": "với", "dc": "được", "đc": "được", "j": "gì",
    "r": "rồi", "mn": "mọi người", "bt": "bình thường", "bth": "bình thường", "lun": "luôn",
    "wá": "quá", "qá": "quá", "fai": "phải",
}
_RE_TEEN = re.compile(r"(?<![\w\[])(" + "|".join(sorted(map(re.escape, TEENCODE), key=len, reverse=True)) + r")(?![\w\]])",
                      re.IGNORECASE)


def normalize_text(t):
    t = unicodedata.normalize("NFC", str(t))
    t = _RE_UO.sub(lambda m: "ư" + _PUT["ơ"][_TONES[m.group(1)][1] - 1], t)
    t = _RE_OA.sub(lambda m: _PUT["o"][_TONES[m.group(1)][1] - 1] + _TONES[m.group(1)][0], t)
    t = _RE_UY.sub(lambda m: _PUT["u"][_TONES[m.group(1)][1] - 1] + "y", t)
    t = _RE_TEEN.sub(lambda m: TEENCODE[m.group(1).lower()], t)
    return re.sub(r"\s+", " ", t).strip()


def remove_diacritics(t):
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", t.replace("đ", "d").replace("Đ", "D"))


def normalize_unicode(t):
    t = unicodedata.normalize("NFC", str(t))
    t = _RE_UO.sub(lambda m: "ư" + _PUT["ơ"][_TONES[m.group(1)][1] - 1], t)
    t = _RE_OA.sub(lambda m: _PUT["o"][_TONES[m.group(1)][1] - 1] + _TONES[m.group(1)][0], t)
    t = _RE_UY.sub(lambda m: _PUT["u"][_TONES[m.group(1)][1] - 1] + "y", t)
    return re.sub(r"\s+", " ", t).strip()


def preprocess(texts, normalize="unicode", segment=False):
    if normalize is True:
        normalize = "full"
    if normalize in (False, None):
        normalize = "none"
    fn = {"none": str, "unicode": normalize_unicode, "full": normalize_text}[normalize]
    texts = [fn(t) for t in texts]
    if segment == "vncorenlp":
        texts = segment_vncorenlp(texts)
    elif segment:
        from underthesea import word_tokenize
        texts = [word_tokenize(t, format="text") for t in texts]
    return texts


_VNC = None


def segment_vncorenlp(texts, save_dir=None):
    global _VNC
    if _VNC is None:
        if "JAVA_HOME" not in os.environ:
            for cand in ("/usr/lib/jvm/default-java", "/usr/lib/jvm/java-21-openjdk-amd64"):
                if os.path.isdir(cand):
                    os.environ["JAVA_HOME"] = cand
                    break
        import py_vncorenlp
        save_dir = save_dir or os.environ.get("VNCORENLP_DIR", os.path.expanduser("~/vncorenlp"))
        os.makedirs(save_dir, exist_ok=True)
        if not os.path.exists(os.path.join(save_dir, "VnCoreNLP-1.2.jar")):
            py_vncorenlp.download_model(save_dir=save_dir)
        cwd = os.getcwd()
        _VNC = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir)
        os.chdir(cwd)
    out = []
    for t in texts:
        t = str(t).strip()
        out.append(" ".join(_VNC.word_segment(t)) if t else t)
    return out


def encode(tokenizer, texts, max_len=256, head_len=128):
    if head_len >= max_len:
        return tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
    out = []
    for ids in tokenizer(list(texts), truncation=False)["input_ids"]:
        if len(ids) > max_len:
            ids = ids[:head_len] + ids[-(max_len - head_len):]
        out.append(ids)
    return out


def _load_encoder(name, pretrained=True, dtype=None):
    from transformers import AutoConfig, AutoModel, T5EncoderModel
    cfg = AutoConfig.from_pretrained(name)
    if cfg.model_type in ("t5", "mt5", "umt5"):
        return T5EncoderModel.from_pretrained(name) if pretrained else T5EncoderModel(cfg)
    if cfg.model_type in ("bart", "mbart"):
        m = AutoModel.from_pretrained(name) if pretrained else AutoModel.from_config(cfg)
        return m.get_encoder()
    if pretrained and dtype:
        return AutoModel.from_pretrained(name, torch_dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[dtype])
    return AutoModel.from_pretrained(name) if pretrained else AutoModel.from_config(cfg)


class AspectAttentionV1(nn.Module):

    def __init__(self, name, n_aspects=7, n_sub=3, dropout=0.1, pretrained=True, **_):
        super().__init__()
        self.encoder = _load_encoder(name, pretrained)
        d = self.encoder.config.hidden_size
        self.query = nn.Parameter(torch.randn(n_aspects, d) * 0.02)
        self.key = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.head = nn.ModuleList([nn.Linear(2 * d, n_sub) for _ in range(n_aspects)])
        self.scale = d ** -0.5

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        s = torch.einsum("ad,bld->bal", self.query, self.key(h)) * self.scale
        s = s.masked_fill(attention_mask[:, None, :] == 0, torch.finfo(s.dtype).min)
        pooled = torch.einsum("bal,bld->bad", s.softmax(-1), h)
        z = self.drop(torch.cat([pooled, h[:, 0:1, :].expand_as(pooled)], -1))
        return torch.cat([hd(z[:, i]) for i, hd in enumerate(self.head)], -1), None

    def predict_logits(self, input_ids, attention_mask, aux_blend=0.0):
        return self.forward(input_ids, attention_mask)[0]


class AspectAttentionV2(nn.Module):

    def __init__(self, name, n_aspects=7, dropout=0.1, msd=5, layer_mix=False, pretrained=True, dtype=None,
                 cross_aspect=False, **_):
        super().__init__()
        self.encoder = _load_encoder(name, pretrained, dtype)
        d = self.encoder.config.hidden_size
        self.cross_aspect = cross_aspect
        if cross_aspect:
            self.xa_norm = nn.LayerNorm(d)
            self.xa_attn = nn.MultiheadAttention(d, 8, dropout=dropout, batch_first=True)
            self.xa_out = nn.Linear(d, d)
            nn.init.zeros_(self.xa_out.weight); nn.init.zeros_(self.xa_out.bias)
        self.layer_mix = layer_mix
        if layer_mix:
            self.mix_w = nn.Parameter(torch.zeros(4))
            self.mix_g = nn.Parameter(torch.ones(1))
        self.query = nn.Parameter(torch.randn(n_aspects, d) * 0.02)
        self.key = nn.Linear(d, d)
        self.msd = msd
        self.drops = nn.ModuleList([nn.Dropout(dropout * (1 + i) / max(msd, 1) * 2 if msd > 1 else dropout)
                                    for i in range(max(msd, 1))])
        self.head = nn.ModuleList([nn.Linear(2 * d, 3) for _ in range(n_aspects)])
        self.aux = nn.ModuleList([nn.Linear(2 * d, 5) for _ in range(n_aspects)])
        self.scale = d ** -0.5

    def _hidden(self, input_ids, attention_mask):
        if not self.layer_mix:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if not torch.is_autocast_enabled(h.device.type) and h.dtype != self.key.weight.dtype:
                h = h.to(self.key.weight.dtype)
            return h
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        w = self.mix_w.softmax(0)
        return self.mix_g * sum(w[i] * hs[-4 + i] for i in range(4))

    def _features(self, input_ids, attention_mask):
        h = self._hidden(input_ids, attention_mask)
        s = torch.einsum("ad,bld->bal", self.query, self.key(h)) * self.scale
        s = s.masked_fill(attention_mask[:, None, :] == 0, torch.finfo(s.dtype).min)
        pooled = torch.einsum("bal,bld->bad", s.softmax(-1), h)
        if self.cross_aspect:
            q = self.xa_norm(pooled)
            pooled = pooled + self.xa_out(self.xa_attn(q, q, q, need_weights=False)[0])
        return torch.cat([pooled, h[:, 0:1, :].expand_as(pooled)], -1)

    def _heads(self, z):
        main = torch.cat([hd(z[:, i]) for i, hd in enumerate(self.head)], -1)
        aux = torch.stack([hd(z[:, i]) for i, hd in enumerate(self.aux)], 1)
        return main, aux

    def forward(self, input_ids, attention_mask):
        z = self._features(input_ids, attention_mask)
        if not self.training or self.msd <= 1:
            return self._heads(self.drops[0](z) if self.training else z)
        outs = [self._heads(dp(z)) for dp in self.drops]
        return torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0)

    def predict_logits(self, input_ids, attention_mask, aux_blend=0.3):
        main, aux = self.forward(input_ids, attention_mask)
        main = main.float()
        if aux_blend <= 0:
            return main
        pa = aux.float().softmax(-1)
        p_aux = torch.stack([1 - pa[..., 0], pa[..., 2] + pa[..., 4], pa[..., 3] + pa[..., 4]], -1).reshape(len(main), 21)
        p = (1 - aux_blend) * torch.sigmoid(main) + aux_blend * p_aux
        p = p.clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)

    @torch.no_grad()
    def init_queries(self, tokenizer, device):
        enc = tokenizer([ASPECT_DESC[a] for a in ASPECTS], padding=True, return_tensors="pt").to(device)
        was = self.training; self.eval()
        h = self._hidden(enc["input_ids"], enc["attention_mask"]).float()
        m = enc["attention_mask"][..., None].float()
        k = self.key.float()(h)
        q = (k * m).sum(1) / m.sum(1)
        q = q / q.norm(dim=-1, keepdim=True)
        s = torch.einsum("ad,bld->bal", q, k) * self.scale
        valid = enc["attention_mask"][:, None, :].expand_as(s).bool()
        self.query.data.copy_(q / s[valid].std().clamp_min(1e-6))
        self.train(was)


ARCHS = {"v1": AspectAttentionV1, "v2": AspectAttentionV2}


def aux_targets(y):
    y = y.view(len(y), 7, 3)
    return torch.where(y[..., 0] > 0.5, 1 + (y[..., 1] > 0.5).long() + 2 * (y[..., 2] > 0.5).long(),
                       torch.zeros_like(y[..., 0]).long())


def llrd_param_groups(model, lr, head_lr, decay=0.9, wd=0.01):
    n_layers = model.encoder.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not n.startswith("encoder."):
            g_lr = head_lr
        else:
            m = re.search(r"\.(?:layer|layers|block)\.(\d+)\.", n)
            depth = int(m.group(1)) + 1 if m else (0 if ("embed" in n or "shared" in n) else n_layers)
            g_lr = lr * decay ** (n_layers - depth)
        g_wd = 0.0 if (p.ndim == 1 or "LayerNorm" in n or "layer_norm" in n) else wd
        groups.setdefault((g_lr, g_wd), []).append(p)
    return [{"params": ps, "lr": l, "weight_decay": w} for (l, w), ps in groups.items()]


class EMA:
    def __init__(self, model, decay=0.995):
        self.decay, self.n = decay, 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, [p.detach().float() for p in self.params], alpha=1 - d)

    @torch.no_grad()
    def swap(self):
        for p, s in zip(self.params, self.shadow):
            tmp = p.detach().clone()
            p.copy_(s.to(p.dtype)); s.copy_(tmp.float())


class AWP:

    def __init__(self, model, adv_lr=1e-4, adv_eps=1e-2):
        self.model, self.adv_lr, self.adv_eps, self.backup = model, adv_lr, adv_eps, {}

    @torch.no_grad()
    def perturb(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None and "weight" in n and "embeddings" not in n:
                g = p.grad.norm()
                if g == 0 or not torch.isfinite(g):
                    continue
                self.backup[n] = p.detach().clone()
                p.add_(self.adv_lr * p.grad / (g + 1e-6) * (p.norm() + 1e-6))
                b = self.backup[n]; e = self.adv_eps * b.abs()
                p.copy_(torch.minimum(torch.maximum(p, b - e), b + e))

    @torch.no_grad()
    def restore(self):
        for n, p in self.model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


def collate_ids(seqs, pad_id):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    return ids, mask


@torch.no_grad()
def predict(model, seqs, pad_id, device, bs=32, aux_blend=0.3, amp_dtype=None):
    model.eval()
    out = []
    for i in range(0, len(seqs), bs):
        ids, mask = collate_ids(seqs[i:i + bs], pad_id)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            lg = model.predict_logits(ids.to(device), mask.to(device), aux_blend=aux_blend)
        out.append(lg.float().cpu().numpy())
    return np.concatenate(out)


class LoRALinear(nn.Module):

    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        z = self.lora_B(self.lora_A(self.drop(x.to(self.lora_A.weight.dtype))))
        return out + (z * self.scale).to(out.dtype)


def add_lora(encoder, r, alpha, dropout=0.05, targets=("query", "key", "value", "dense")):
    for p in encoder.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(encoder.named_modules()):
        if not re.search(r"\.layer\.\d+\.", "." + name + "."):
            continue
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora = LoRALinear(child, r, alpha, dropout)
                lora.lora_A.to(torch.float32); lora.lora_B.to(torch.float32)
                setattr(mod, child_name, lora); n += 1
    return n


def enable_layer_checkpointing(encoder):
    import torch.utils.checkpoint as ckpt
    layers = encoder.encoder.layer
    for layer in layers:
        orig = layer.forward

        def wrapped(*args, _f=orig, _l=layer, **kw):
            if _l.training and torch.is_grad_enabled():
                return ckpt.checkpoint(_f, *args, use_reentrant=False, **kw)
            return _f(*args, **kw)
        layer.forward = wrapped
    return len(layers)


def build_model(cfg, device, tokenizer=None, init_queries=False, pretrained=True):
    lora_r = cfg.get("lora_r", 0)
    if lora_r > 0:
        pretrained = True
    model = ARCHS[cfg["arch"]](cfg["model_name"], msd=cfg.get("msd", 1), layer_mix=cfg.get("layer_mix", False),
                               pretrained=pretrained, dtype=cfg.get("base_dtype"),
                               cross_aspect=cfg.get("cross_aspect", False))
    if lora_r > 0:
        n = add_lora(model.encoder, lora_r, cfg.get("lora_alpha", 2 * lora_r), cfg.get("lora_dropout", 0.05))
        print(f"LoRA r={lora_r}: {n} Linear | tham số train: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")
    if cfg.get("grad_ckpt"):
        n_ck = enable_layer_checkpointing(model.encoder)
        print(f"Gradient checkpointing: bật trên {n_ck} lớp encoder")
    n_re = cfg.get("reinit_layers", 0)
    if pretrained and n_re > 0:
        for layer in model.encoder.encoder.layer[-n_re:]:
            layer.apply(model.encoder._init_weights)
    model.to(device)
    if init_queries and cfg["arch"] == "v2" and tokenizer is not None:
        model.init_queries(tokenizer, device)
    return model


def load_checkpoint(model, path, device):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    partial = any(not p.requires_grad for p in model.parameters()) and len(sd) < len(model.state_dict())
    res = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=not partial)
    if partial:
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        bad = [k for k in res.missing_keys if k in trainable] + list(res.unexpected_keys)
        assert not bad, f"checkpoint thiếu/thừa tham số train: {bad[:5]}"
    return model.to(device).float()


def save_checkpoint(model, path):
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    torch.save({k: v.detach().half().cpu() for k, v in model.state_dict().items() if k not in frozen}, path)
