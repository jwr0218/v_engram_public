# v_engram

**V-Engram**: Directional N-gram Hash Memory adapter for Vision-Language Models (VLMs).

이미지 패치의 공간적 문맥(수직/수평 방향 n-gram)을 경량 해시 메모리로 인코딩하고, VLM 디코더 레이어에 gated residual adapter로 삽입합니다.

---

## 핵심 아이디어

이미지 패치를 KMeans 코드북 인덱스(`codes: [B, H, W]`)로 표현한 뒤, 각 패치 위치에서

- **V (vertical)**: 열 방향 이웃들의 n-gram → 상하 공간 패턴
- **H (horizontal)**: 행 방향 이웃들의 n-gram → 좌우 공간 패턴

을 XOR-multiplicative 해시로 임베딩합니다. 이 메모리를 VLM 특정 레이어의 이미지 토큰 hidden state에 gated residual delta로 더해, 사전 학습된 VLM 가중치를 건드리지 않고 공간 문맥을 주입합니다.

---

## 구성 모듈

| 파일 | 클래스 / 함수 | 역할 |
|---|---|---|
| `ngram_hash.py` | `DirectionalNgramHashMemory` | 패치 코드 → V/H 방향 n-gram 해시 임베딩 |
| `adapter.py` | `EngramAdapter`, `DirectionalGatedPath` | Gated residual adapter (sigmoid-softmax gate) |
| `inject.py` | `inject_vengram`, `remove_vengram` | VLM 레이어에 forward hook으로 adapter 삽입/제거 |

---

## 설치

```bash
pip install torch sympy numpy
# 이 패키지는 로컬 설치 기준:
pip install -e .
```

---

## 빠른 시작

```python
import torch
from v_engram import DirectionalNgramHashMemory, inject_vengram, remove_vengram

# 1. 메모리 모듈 초기화
memory = DirectionalNgramHashMemory(
    num_buckets=16384,
    embed_dim=64,
    ngram_orders=(2, 3),
    num_heads=4,
).to(device)

# 2. 패치 코드 준비 (KMeans 코드북 인덱스)
#    예: ViT 패치를 K=512 코드북으로 양자화한 결과
codes = torch.randint(0, 512, (batch, H_patches, W_patches), device=device)

# 3. 이미지 토큰 마스크 (VLM 시퀀스 내 이미지 토큰 위치)
image_token_mask = ...  # [B, S] bool

# 4. VLM에 adapter 주입 (Qwen3-VL 예시)
handles = inject_vengram(
    model=vlm,
    memory=memory,
    codes=codes,
    image_token_mask=image_token_mask,
    grid_hw=(H_patches, W_patches),
    layers=[7, 10, 14, 17],   # adapter를 삽입할 레이어 인덱스
    d_model=2048,
    num_channels=4,
    model_type="qwen3vl",
)

# 5. 추론 / 학습
outputs = vlm(**inputs)

# 6. hook 제거
remove_vengram(handles)
```

---

## 아키텍처 상세

### DirectionalNgramHashMemory

```
codes [B, H, W]
    │
    ├─ V 방향 (열): shift(0), shift(1), ..., shift(n-1) → XOR hash → multi-head embed
    └─ H 방향 (행): shift(0), shift(1), ..., shift(n-1) → XOR hash → multi-head embed

출력: mV [B, H*W, m_dim],  mH [B, H*W, m_dim]
m_dim = embed_dim * num_heads * len(ngram_orders)
      = 64 * 4 * 2 = 512  (기본값)
```

- 각 (n-gram order, head)마다 서로 다른 소수(prime mod)를 사용 → 충돌 최소화
- multiplier는 고정(학습 안 됨), 임베딩 테이블만 학습

### EngramAdapter (레이어당)

```
mV [B,T,dV] ──→ DirectionalGatedPath(V) ──→ mean(channel) ──┐
                                                               ├─ cat → LayerNorm → Linear(2D→D, zero-init) → × res_scale
mH [B,T,dH] ──→ DirectionalGatedPath(H) ──→ mean(channel) ──┘
                                                               ↓
                                                         delta → h_img에 더하기
```

- `merge_proj`는 zero-init → 학습 초기에 원본 VLM 출력 보존
- `res_scale`은 학습 가능한 scalar (초기값 0.1)

### DirectionalGatedPath (sigmoid-softmax gate)

각 채널 `c`에서:
```
score_c = RMSNorm(Wk_c · mem) · RMSNorm(h_img) / √D   # 각 위치의 관련도

G   = sigmoid(score_c + bias_c).sum()                   # 총 활성량
p   = softmax(score_c × τ_c)                            # 분포
α_c = G × p                                            # 어디서 얼마나 가져올지 분리
```

---

## 지원 VLM

`model_type` 인자로 지정:

| 값 | 모델 |
|---|---|
| `"qwen3vl"` | Qwen3-VL |
| `"qwen2vl"` | Qwen2-VL |
| `"internvl2"` | InternVL2 |
| `"llava"` | LLaVA |

---

## 학습 파라미터

`inject_vengram` 호출 후 adapter 파라미터는 `model._vengram_adapters`에 등록됩니다.

```python
# adapter만 학습하는 optimizer 예시
params = list(model._vengram_adapters.parameters()) + list(memory.parameters())
optimizer = torch.optim.AdamW(params, lr=1e-4)
```

---

## 주요 하이퍼파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `num_buckets` | 16384 | 해시 버킷 수 |
| `embed_dim` | 64 | n-gram order당 임베딩 차원 |
| `ngram_orders` | `(2, 3, 4, 5, 6)` | bigram ~ 6-gram |
| `num_heads` | 4 | multi-head 해싱 수 |
| `num_channels` | 4 | gate 채널 수 |
| `res_scale_init` | 0.1 | residual scale 초기값 |
| `layers` | - | adapter 삽입 레이어 인덱스 목록 |
