# v_engram

**V-Engram**: Directional N-gram Hash Memory adapter for Vision-Language Models (VLMs).

Encodes spatial context of image patches — vertical and horizontal n-gram patterns — into a lightweight hash memory, then injects it into VLM decoder layers as a gated residual adapter.

---

## Core Idea

Image patches are represented as KMeans codebook indices (`codes: [B, H, W]`). For each patch position, two directional n-gram contexts are captured:

- **V (vertical)**: n-grams over column-direction neighbors → vertical spatial patterns
- **H (horizontal)**: n-grams over row-direction neighbors → horizontal spatial patterns

These are embedded via XOR-multiplicative hashing with learnable lookup tables, then added to image token hidden states as a gated residual delta — without modifying any pretrained VLM weights.

---

## Modules

| File | Class / Function | Role |
|---|---|---|
| `ngram_hash.py` | `DirectionalNgramHashMemory` | Patch codes → V/H directional n-gram hash embeddings |
| `adapter.py` | `EngramAdapter`, `DirectionalGatedPath` | Gated residual adapter (sigmoid-softmax gate) |
| `inject.py` | `inject_vengram`, `remove_vengram` | Inject / remove adapters into VLM layers via forward hooks |

---

## Installation

```bash
pip install torch sympy numpy
# Local install:
pip install -e .
```

---

## Quick Start

```python
import torch
from v_engram import DirectionalNgramHashMemory, inject_vengram, remove_vengram

# 1. Initialize memory module
memory = DirectionalNgramHashMemory(
    num_buckets=16384,
    embed_dim=64,
    ngram_orders=(2, 3),
    num_heads=4,
).to(device)

# 2. Prepare patch codes (KMeans codebook indices)
#    e.g., ViT patches quantized with K=512 codebook
codes = torch.randint(0, 512, (batch, H_patches, W_patches), device=device)

# 3. Image token mask (positions of image tokens in the VLM sequence)
image_token_mask = ...  # [B, S] bool

# 4. Inject adapters into VLM (Qwen3-VL example)
handles = inject_vengram(
    model=vlm,
    memory=memory,
    codes=codes,
    image_token_mask=image_token_mask,
    grid_hw=(H_patches, W_patches),
    layers=[7, 10, 14, 17],   # layer indices to inject adapters
    d_model=2048,
    num_channels=4,
    model_type="qwen3vl",
)

# 5. Inference / training
outputs = vlm(**inputs)

# 6. Remove hooks
remove_vengram(handles)
```

---

## Architecture

### DirectionalNgramHashMemory

```
codes [B, H, W]
    │
    ├─ V direction (columns): shift(0), shift(1), ..., shift(n-1) → XOR hash → multi-head embed
    └─ H direction (rows):    shift(0), shift(1), ..., shift(n-1) → XOR hash → multi-head embed

Output: mV [B, H*W, m_dim],  mH [B, H*W, m_dim]
m_dim = embed_dim * num_heads * len(ngram_orders)
      = 64 * 4 * 2 = 512  (default)
```

- Each (n-gram order, head) pair uses a distinct prime modulus → minimizes hash collisions
- Multipliers are fixed (not learned); only embedding tables are trainable

### EngramAdapter (per layer)

```
mV [B,T,dV] ──→ DirectionalGatedPath(V) ──→ mean(channel) ──┐
                                                               ├─ cat → LayerNorm → Linear(2D→D, zero-init) → × res_scale
mH [B,T,dH] ──→ DirectionalGatedPath(H) ──→ mean(channel) ──┘
                                                               ↓
                                                         delta added to h_img
```

- `merge_proj` is zero-initialized → identity at the start of training (no perturbation)
- `res_scale` is a learnable scalar (initial value 0.1)

### DirectionalGatedPath (sigmoid-softmax gate)

For each channel `c`:
```
score_c = RMSNorm(Wk_c · mem) · RMSNorm(h_img) / √D   # relevance per position

G   = sigmoid(score_c + bias_c).sum()                   # total activation mass
p   = softmax(score_c × τ_c)                            # distribution
α_c = G × p                                             # separates how much vs. where
```

---

## Supported VLMs

Specify via the `model_type` argument:

| Value | Model |
|---|---|
| `"qwen3vl"` | Qwen3-VL |
| `"qwen2vl"` | Qwen2-VL |
| `"internvl2"` | InternVL2 |
| `"llava"` | LLaVA |

---

## Training

After calling `inject_vengram`, adapter parameters are registered under `model._vengram_adapters`.

```python
# Example: optimize only adapter + memory parameters
params = list(model._vengram_adapters.parameters()) + list(memory.parameters())
optimizer = torch.optim.AdamW(params, lr=1e-4)
```

---

## Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `num_buckets` | 16384 | Number of hash buckets |
| `embed_dim` | 64 | Embedding dim per n-gram order |
| `ngram_orders` | `(2, 3)` | bigram + trigram |
| `num_heads` | 4 | Number of hash heads |
| `num_channels` | 4 | Gate channel count |
| `res_scale_init` | 0.1 | Initial residual scale |
| `layers` | — | Layer indices to inject adapters |
