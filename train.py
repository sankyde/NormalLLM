# @title
"""
Character-level GPT — optimised for NVIDIA T4 (16 GB GDDR6, Turing SM 7.5).

T4 notes
--------
* FP16 Tensor Cores are the main win → AMP float16 + GradScaler.
* TF32 and BF16 Tensor Cores are Ampere-only → NOT enabled here.
* torch.compile works via Triton on Turing → enabled with a safe fallback.
* Fused AdamW kernel runs on CUDA → enabled when device == cuda.
* pin_memory + non_blocking overlaps CPU→GPU transfers with compute.

Run
---
    python train.py            # full training run
    python train.py --no-compile  # skip torch.compile (e.g. older PyTorch)
"""
import os, sys, math, time, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from dataclasses import dataclass

# ── Global T4 flags ───────────────────────────────────────────────────────────
torch.backends.cudnn.benchmark = True   # auto-tune conv/gemm kernels
# NOTE: allow_tf32 flags intentionally omitted — TF32 requires Ampere (SM ≥ 8.0).
#       Setting them on a T4 is a silent no-op at best, misleading at worst.

# ── Config ────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # model
    block_size  : int   = 256
    vocab_size  : int   = 65      # overwritten from meta.pkl
    n_layer     : int   = 12
    n_head      : int   = 6
    n_embd      : int   = 384
    dropout     : float = 0.2
    # training
    batch_size  : int   = 128     # T4 16 GB + FP16 comfortably fits 128 × 256
    lr          : float = 3e-4
    max_iters   : int   = 5000
    warmup_iters: int   = 100
    min_lr_frac : float = 0.1     # cosine floor = lr × this
    grad_clip   : float = 1.0
    eval_every  : int   = 500
    eval_iters  : int   = 200
    # T4-specific
    device      : str   = "cuda" if torch.cuda.is_available() else "cpu"
    dtype       : str   = "float16"   # T4 FP16 Tensor Cores; NOT bfloat16 (Ampere-only)
    compile     : bool  = True        # torch.compile via Triton — ~25 % faster on T4

# ── Model ─────────────────────────────────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.drop_p = cfg.dropout
        self.qkv    = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj   = nn.Linear(cfg.n_embd,     cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, HS   = self.n_head, C // self.n_head
        # fused QKV projection then split
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) → (B, H, T, HS)
        def to_heads(t): return t.view(B, T, H, HS).transpose(1, 2)
        q, k, v = to_heads(q), to_heads(k), to_heads(v)
        # SDPA dispatches to Flash Attention when available; attention dropout is
        # handled internally so we do NOT add a separate attn_drop layer.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p = self.drop_p if self.training else 0.0,
            is_causal = True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # (B, H, T, HS) → (B, T, C)
        return self.resid_drop(self.proj(y))

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = MLP(cfg)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm residual
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe  = nn.Embedding(cfg.block_size, cfg.n_embd),
            drop = nn.Dropout(cfg.dropout),
            h    = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f = nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # 1. Initialise weights first …
        self.apply(self._init_weights)
        # 2. … then tie (shared tensor is initialised exactly once, no double-init).
        #    Conventional direction: lm_head.weight = wte.weight.
        self.lm_head.weight = self.transformer.wte.weight
        # 3. GPT-2 residual-projection scaling (must come after apply).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

        n = sum(p.numel() for p in self.parameters())
        print(f"GPT: {n/1e6:.2f}M parameters")

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"Sequence length {T} > block_size {self.cfg.block_size}"
        pos    = torch.arange(T, device=idx.device)
        x      = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x  = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))   # (B, T, vocab_size)
        loss   = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) \
                 if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
        assert temperature > 0, "temperature must be > 0"
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits     = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx      = torch.cat([idx, next_tok], dim=1)
        return idx

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_DIR = "."

# Open each memmap once and cache — avoid 400 file-opens during eval
_mmap: dict[str, np.memmap] = {}
def _get_mmap(split: str) -> np.memmap:
    if split not in _mmap:
        fname = "train.bin" if split == "train" else "val.bin"
        _mmap[split] = np.memmap(os.path.join(DATA_DIR, fname), dtype=np.uint16, mode="r")
    return _mmap[split]

def get_batch(split: str, cfg: Config):
    data = _get_mmap(split)
    ix   = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,)).tolist()  # Python ints for numpy
    x    = torch.stack([torch.from_numpy(data[i  :i+cfg.block_size  ].astype(np.int64)) for i in ix])
    y    = torch.stack([torch.from_numpy(data[i+1:i+cfg.block_size+1].astype(np.int64)) for i in ix])
    if cfg.device == "cuda":
        # pin_memory enables async DMA; non_blocking overlaps transfer with GPU compute
        x = x.pin_memory().to(cfg.device, non_blocking=True)
        y = y.pin_memory().to(cfg.device, non_blocking=True)
    else:
        x, y = x.to(cfg.device), y.to(cfg.device)
    return x, y

@torch.no_grad()
def estimate_loss(model, cfg: Config, ctx) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(cfg.eval_iters):
            x, y = get_batch(split, cfg)
            with ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

# ── LR schedule ───────────────────────────────────────────────────────────────
def make_lr_lambda(cfg: Config):
    """Linear warmup → cosine decay to min_lr_frac × peak."""
    def lr_lambda(it: int) -> float:
        if it < cfg.warmup_iters:
            return (it + 1) / cfg.warmup_iters          # warmup: 1/W … W/W
        t = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
        cosine = 0.5 * (1.0 + math.cos(math.pi * t))   # 1 → 0
        return cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * cosine
    return lr_lambda

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    no_compile = "--no-compile" in sys.argv
    cfg = Config()
    if no_compile:
        cfg.compile = False

    # ── vocab ──
    decode = None
    meta_path = os.path.join(DATA_DIR, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        cfg.vocab_size = meta["vocab_size"]
        decode = lambda l: "".join(meta["itos"][i] for i in l)
    else:
        print("Warning: meta.pkl not found, using default vocab_size=65")

    # ── AMP context + GradScaler ──
    # T4 = Turing → float16 is correct. BF16 Tensor Cores require Ampere (SM ≥ 8.0).
    ptdtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
               "float32": torch.float32}[cfg.dtype]
    ctx     = (torch.amp.autocast(device_type="cuda", dtype=ptdtype)
               if cfg.device == "cuda" else nullcontext())
    scaler  = torch.amp.GradScaler("cuda", enabled=(cfg.dtype == "float16"))

    # ── model ──
    model = GPT(cfg).to(cfg.device)

    if cfg.compile:
        try:
            model = torch.compile(model)
            print("torch.compile: enabled  (first step will be slow — Triton kernel compilation)")
        except Exception as e:
            print(f"torch.compile: failed ({e}), running eagerly")

    # ── optimiser — fused AdamW kernel for CUDA ──
    use_fused = cfg.device == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.95),
        fused=use_fused,     # single CUDA kernel: ~15 % faster than non-fused on T4
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(cfg))

    print(f"device: {cfg.device}  |  dtype: {cfg.dtype}  |  "
          f"batch: {cfg.batch_size}  |  compile: {cfg.compile}")

    # ── training loop ──
    t0 = time.perf_counter()
    for it in range(cfg.max_iters):

        # periodic eval
        if it % cfg.eval_every == 0:
            losses = estimate_loss(model, cfg, ctx)
            lr_now = scheduler.get_last_lr()[0]
            dt     = time.perf_counter() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr_now:.2e} | {dt:6.1f}s")

        # forward + backward under AMP
        x, y = get_batch("train", cfg)
        with ctx:
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)                                    # unscale before clip
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)  # set_to_none avoids a memset; slightly faster
        scheduler.step()

    # ── sample ──
    print("\n── Sample generation ──")
    if decode:
        model.eval()   # disable dropout — model is in train mode after the loop
        ctx_tok = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
        with torch.no_grad(), ctx:
            out = model.generate(ctx_tok, max_new_tokens=500, temperature=0.8, top_k=40)
        print(decode(out[0].tolist()))

if __name__ == "__main__":
    main()
