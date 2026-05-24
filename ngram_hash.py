"""Directional N-gram Hash Memory.

패치 코드 시퀀스에서 수직/수평 방향 n-gram을 XOR 해시로 임베딩.
n-gram orders=(2,3) → 각 위치마다 bigram+trigram 컨텍스트를 캡처.

V (vertical):  열 방향 이웃 패치들의 n-gram (상하 공간 패턴)
H (horizontal): 행 방향 이웃 패치들의 n-gram (좌우 공간 패턴)
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


class DirectionalNgramHashMemory(nn.Module):
    """
    Args:
        num_buckets: 해시 버킷 수 (V, H 공통). 기본 16384.
        embed_dim:   각 n-gram order 당 임베딩 차원. 기본 64.
        ngram_orders: n-gram 차수 tuple. 기본 (2, 3).
        num_heads:   multi-head 해싱 (서로 다른 prime mod). 기본 4.
        seed:        랜덤 해시 multiplier seed.

    출력 차원 = embed_dim * num_heads * len(ngram_orders)
    예) embed_dim=64, num_heads=4, orders=(2,3) → m_dim = 64*4*2 = 512
    """

    def __init__(
        self,
        num_buckets: int = 16384,
        embed_dim: int = 64,
        ngram_orders: tuple[int, ...] = (2, 3, 4, 5, 6),
        num_heads: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.ngram_orders = ngram_orders
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_embed_dim = embed_dim // num_heads
        self.m_dim = self.head_embed_dim * num_heads * len(ngram_orders)

        # 각 (order, head) 마다 별도 소수 mod → 독립적인 해시 공간
        from sympy import isprime
        def next_prime(start, seen):
            c = start + 1
            while not (isprime(c) and c not in seen):
                c += 1
            return c

        seen: set[int] = set()
        self.primes_V: dict[int, list[int]] = {}
        self.primes_H: dict[int, list[int]] = {}
        for direction_dict in (self.primes_V, self.primes_H):
            for n in ngram_orders:
                ps = []
                cand = num_buckets - 1
                for _ in range(num_heads):
                    cand = next_prime(cand, seen)
                    seen.add(cand)
                    ps.append(cand)
                direction_dict[n] = ps

        # 학습 가능한 임베딩 테이블 (V, H 독립)
        self.emb_V = nn.ModuleDict()
        self.emb_H = nn.ModuleDict()
        for n in ngram_orders:
            for h in range(num_heads):
                self.emb_V[f"{n}_{h}"] = nn.Embedding(self.primes_V[n][h], self.head_embed_dim)
                self.emb_H[f"{n}_{h}"] = nn.Embedding(self.primes_H[n][h], self.head_embed_dim)
                nn.init.normal_(self.emb_V[f"{n}_{h}"].weight, std=0.02)
                nn.init.normal_(self.emb_H[f"{n}_{h}"].weight, std=0.02)

        # 고정 랜덤 multiplier (학습 안 됨)
        rng = np.random.default_rng(seed)
        for direction in ("V", "H"):
            for n in ngram_orders:
                mults = torch.from_numpy(rng.integers(1, 2**31, size=n)).long() | 1
                self.register_buffer(f"mult_{direction}_{n}", mults)

    @property
    def output_dim(self) -> int:
        return self.m_dim

    def _build_windows(self, codes: torch.Tensor, n: int, direction: str) -> torch.Tensor:
        """[B, H, W] → [B, H, W, n]: 각 위치의 n-gram suffix window."""
        B, Hg, Wg = codes.shape
        shifts = [codes]
        for k in range(1, n):
            if direction == "V":
                if k >= Hg:
                    shifts.append(codes.new_zeros(B, Hg, Wg))
                else:
                    shifts.append(torch.cat([codes.new_zeros(B, k, Wg), codes[:, :-k, :]], dim=1))
            else:  # H
                if k >= Wg:
                    shifts.append(codes.new_zeros(B, Hg, Wg))
                else:
                    shifts.append(torch.cat([codes.new_zeros(B, Hg, k), codes[:, :, :-k]], dim=2))
        return torch.stack(shifts, dim=-1)  # [B, H, W, n]

    def _hash_embed(self, windows: torch.Tensor, direction: str, n: int) -> torch.Tensor:
        """XOR-multiplicative 해시 후 multi-head concat 임베딩. → [B, H, W, embed_dim]"""
        mults = getattr(self, f"mult_{direction}_{n}")   # [n]
        primes = self.primes_V[n] if direction == "V" else self.primes_H[n]
        emb_dict = self.emb_V if direction == "V" else self.emb_H

        # XOR-multiplicative 해시
        weighted = windows.long() * mults                # [B, H, W, n]
        mix = weighted[..., 0]
        for k in range(1, n):
            mix = mix ^ weighted[..., k]

        head_embeds = []
        for h in range(self.num_heads):
            idx = mix.remainder(primes[h])               # [B, H, W]
            head_embeds.append(emb_dict[f"{n}_{h}"](idx))  # [B, H, W, head_embed_dim]
        return torch.cat(head_embeds, dim=-1)            # [B, H, W, embed_dim]

    def forward(
        self,
        codes: torch.Tensor,  # [B, H, W] — KMeans 코드북 인덱스
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mV: [B, H*W, m_dim]  수직 방향 n-gram 메모리
            mH: [B, H*W, m_dim]  수평 방향 n-gram 메모리
        """
        B, Hg, Wg = codes.shape

        v_parts, h_parts = [], []
        for n in self.ngram_orders:
            v_win = self._build_windows(codes, n, "V")   # [B, H, W, n]
            h_win = self._build_windows(codes, n, "H")

            v_parts.append(self._hash_embed(v_win, "V", n))  # [B, H, W, embed_dim]
            h_parts.append(self._hash_embed(h_win, "H", n))

        mV = torch.cat(v_parts, dim=-1).reshape(B, Hg * Wg, -1)  # [B, T, m_dim]
        mH = torch.cat(h_parts, dim=-1).reshape(B, Hg * Wg, -1)
        return mV, mH
