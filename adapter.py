"""V-Engram Gated Residual Adapter (n23, merge_proj 방식).

Pipeline per layer:
    mV [B,T,dV] ─→ gate_V → value_V [B,T,C,D]  ┐
                                                  ├→ mean(C) → cat → LayerNorm
    mH [B,T,dH] ─→ gate_H → value_H [B,T,C,D]  ┘              → Linear(2D→D, zero-init)
                                                                 → ×res_scale → h_img에 더하기

Gate (DirectionalGatedPath):
    - 각 채널 c: score_c = RMSNorm(Wk_c·mem) · RMSNorm(h_img) / sqrt(D)
    - alpha_c = sigmoid-softmax gate: G=sigmoid(score).sum() × softmax(score)
    - output_c = alpha_c × Wv(mem)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalGatedPath(nn.Module):
    """한 방향(V 또는 H) 메모리에 대한 gated value path.

    각 채널이 독립적으로 메모리의 중요 위치를 선택하고 값을 추출.
    sigmoid-softmax gate: G(총량) × softmax(분포) → 어디서 얼마나 가져올지 분리.
    """

    def __init__(
        self,
        d_model: int,
        m_dim: int,
        num_channels: int = 4,
        res_scale_init: float = 0.1,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.d_model = d_model
        self.scale = d_model ** -0.5

        # Value projection: m_dim → d_model
        self.Wv = nn.Linear(m_dim, d_model)
        nn.init.normal_(self.Wv.weight, std=0.02)
        nn.init.zeros_(self.Wv.bias)

        # Gate: 채널별 독립 key projection + norm
        self.Wk = nn.ModuleList([nn.Linear(m_dim, d_model) for _ in range(num_channels)])
        self.norm_q = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(num_channels)])
        self.norm_k = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(num_channels)])
        for c in range(num_channels):
            nn.init.normal_(self.Wk[c].weight, std=0.02)
            nn.init.zeros_(self.Wk[c].bias)

        # Sigmoid-softmax gate params: G=sigmoid(score+bias), p=softmax(score×tau)
        self.gate_bias = nn.Parameter(torch.zeros(num_channels))
        self.log_tau   = nn.Parameter(torch.zeros(num_channels))

    def forward(
        self,
        memory: torch.Tensor,  # [B, T, m_dim]
        h_img:  torch.Tensor,  # [B, T, d_model]
    ) -> torch.Tensor:
        """Returns gated value: [B, T, C, D]"""
        u = self.Wv(memory)    # [B, T, D]  공유 value

        values = []
        for c in range(self.num_channels):
            key   = self.norm_k[c](self.Wk[c](memory))   # [B, T, D]
            query = self.norm_q[c](h_img)                 # [B, T, D]
            score = (key * query).sum(dim=-1) * self.scale  # [B, T]

            # sigmoid-softmax: G × softmax(score)
            G   = F.sigmoid(score + self.gate_bias[c]).sum(dim=-1, keepdim=True)  # [B, 1]
            tau = self.log_tau[c].exp()
            p   = F.softmax(score * tau, dim=-1)          # [B, T]
            alpha = G * p                                  # [B, T]

            values.append(alpha.unsqueeze(-1) * u)         # [B, T, D]

        return torch.stack(values, dim=2)  # [B, T, C, D]


class EngramAdapter(nn.Module):
    """V-Engram adapter: V/H 두 방향 메모리를 결합해 이미지 토큰 hidden state 수정.

    V path + H path → channel mean → cat([V, H]) → LayerNorm → Linear(2D→D) → ×res_scale

    merge_proj는 zero-init이므로 학습 초기에 항등사상(no perturbation).
    res_scale은 학습 가능한 scalar (초기값=0.1).

    Args:
        d_model:      LLM hidden size
        m_dim_V:      V 메모리 차원 (DirectionalNgramHashMemory.output_dim)
        m_dim_H:      H 메모리 차원 (동일)
        num_channels: gate 채널 수
        res_scale_init: residual scale 초기값
    """

    def __init__(
        self,
        d_model: int,
        m_dim_V: int,
        m_dim_H: int,
        num_channels: int = 4,
        res_scale_init: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.path_V = DirectionalGatedPath(d_model, m_dim_V, num_channels)
        self.path_H = DirectionalGatedPath(d_model, m_dim_H, num_channels)

        # V+H 합산: cat([V,H]) → LayerNorm → Linear(2D→D, zero-init)
        self.merge_norm = nn.LayerNorm(2 * d_model)
        self.merge_proj = nn.Linear(2 * d_model, d_model, bias=False)
        nn.init.zeros_(self.merge_proj.weight)

        self.res_scale = nn.Parameter(torch.tensor(res_scale_init))

    def forward(
        self,
        hidden_states:    torch.Tensor,  # [B, S, d_model]  전체 시퀀스 (이미지+텍스트)
        mV:               torch.Tensor,  # [B, T, m_dim_V]
        mH:               torch.Tensor,  # [B, T, m_dim_H]
        image_token_mask: torch.Tensor,  # [B, S] bool — 이미지 토큰 위치
        grid_hw:          tuple[int, int],  # (H, W) 패치 그리드
    ) -> torch.Tensor:
        B, S, D = hidden_states.shape
        T = mV.shape[1]
        H, W = grid_hw
        assert T == H * W

        if T == 0:
            return hidden_states

        # 이미지 토큰 hidden states 추출 → [B, T, D]
        h_img = self._gather(hidden_states, image_token_mask, T)

        # V/H gated path → channel mean
        value_V = self.path_V(mV, h_img).mean(dim=2)  # [B, T, D]
        value_H = self.path_H(mH, h_img).mean(dim=2)  # [B, T, D]

        # merge_proj
        cat_vh = self.merge_norm(torch.cat([value_V, value_H], dim=-1))  # [B, T, 2D]
        delta  = self.merge_proj(cat_vh) * self.res_scale                 # [B, T, D]

        # delta를 시퀀스 원래 위치에 더하기
        return self._scatter(hidden_states, delta, image_token_mask, T)

    @staticmethod
    def _gather(
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        """이미지 마스크 위치의 hidden state를 [B, T, D]로 수집."""
        B, S, D = hidden_states.shape
        mask = _pad_or_trim_mask(mask, S)

        cumsum = mask.float().cumsum(dim=1)
        valid  = mask & (cumsum <= T)
        rank   = (cumsum - 1).clamp(min=0).long()

        h_img = hidden_states.new_zeros(B, T, D)
        vb, vs = valid.nonzero(as_tuple=True)
        if vb.numel() > 0:
            h_img[vb, rank[vb, vs]] = hidden_states[vb, vs]
        return h_img

    @staticmethod
    def _scatter(
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        mask: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        """[B, T, D] delta를 이미지 마스크 위치에 더해 반환."""
        B, S, D = hidden_states.shape
        mask = _pad_or_trim_mask(mask, S)

        cumsum = mask.float().cumsum(dim=1)
        valid  = mask & (cumsum <= T)
        rank   = (cumsum - 1).clamp(min=0, max=T - 1).long()

        gathered = torch.gather(delta, 1, rank.unsqueeze(-1).expand(-1, -1, D))
        add      = gathered * valid.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states + add


def _pad_or_trim_mask(mask: torch.Tensor, S: int) -> torch.Tensor:
    """마스크 길이를 S에 맞춤."""
    L = mask.shape[1]
    if L > S:
        return mask[:, :S]
    if L < S:
        pad = mask.new_zeros(mask.shape[0], S - L)
        return torch.cat([mask, pad], dim=1)
    return mask
