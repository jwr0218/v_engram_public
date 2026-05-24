"""V-Engram adapter injection into VLM decoder layers.

사용법:
    handles = inject_vengram(
        model,
        memory=hash_memory,   # DirectionalNgramHashMemory
        codes=codes,          # [B, H, W] — KMeans 코드북 인덱스
        image_token_mask=mask,# [B, S] bool
        grid_hw=(H, W),
        layers=[7, 10, 14, 17],
        d_model=2048,
        num_channels=4,
    )
    # 실험 후 hooks 제거:
    remove_vengram(handles)

inject_vengram()은 각 지정 레이어에 forward hook을 등록.
hook은 레이어 출력(hidden_states)을 받아 adapter delta를 더한 후 반환.
"""

from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn

from .ngram_hash import DirectionalNgramHashMemory
from .adapter import EngramAdapter


def inject_vengram(
    model: nn.Module,
    memory: DirectionalNgramHashMemory,
    codes: torch.Tensor,      # [B, H, W]
    image_token_mask: torch.Tensor,  # [B, S] bool
    grid_hw: tuple[int, int],
    layers: list[int],
    d_model: int,
    num_channels: int = 4,
    res_scale_init: float = 0.1,
    model_type: str = "qwen3vl",
) -> list[Any]:
    """지정 레이어에 EngramAdapter hook을 등록하고 handle 목록 반환.

    hook은 레이어 forward 후 (hidden_states,) 를 가로채 adapter delta를 더함.
    codes와 mask는 forward 호출 전에 미리 설정해두는 방식 (closure).

    Args:
        model:            VLM 모델 (Qwen3-VL, InternVL2 등)
        memory:           학습된 DirectionalNgramHashMemory
        codes:            [B, H, W] 패치 KMeans 코드 인덱스
        image_token_mask: [B, S] bool, 이미지 토큰 위치
        grid_hw:          (H, W) 패치 그리드 크기
        layers:           adapter를 삽입할 레이어 인덱스 목록
        d_model:          LLM hidden size
        num_channels:     gate 채널 수
        res_scale_init:   residual scale 초기값
        model_type:       모델 아키텍처 타입

    Returns:
        hook handle 목록 (remove_vengram에 전달)
    """
    decoder_layers = _get_decoder_layers(model, model_type)
    m_dim = memory.output_dim

    # 레이어별 adapter 생성 + hook 등록
    handles: list[Any] = []
    adapters: list[EngramAdapter] = []

    # 메모리에서 mV, mH 미리 계산 (한 번만)
    with torch.no_grad():
        mV, mH = memory(codes)

    for layer_idx in layers:
        adapter = EngramAdapter(
            d_model=d_model,
            m_dim_V=m_dim,
            m_dim_H=m_dim,
            num_channels=num_channels,
            res_scale_init=res_scale_init,
        ).to(next(model.parameters()).device)

        # closure로 이 레이어의 adapter + 공유 mV/mH 캡처
        def make_hook(adp, _mV, _mH, _mask, _ghw):
            def hook(module, args, output):
                # output: tuple(hidden_states, ...) or just hidden_states
                if isinstance(output, tuple):
                    hs = output[0]
                    rest = output[1:]
                    hs = adp(hs, _mV, _mH, _mask, _ghw)
                    return (hs,) + rest
                else:
                    return adp(output, _mV, _mH, _mask, _ghw)
            return hook

        handle = decoder_layers[layer_idx].register_forward_hook(
            make_hook(adapter, mV, mH, image_token_mask, grid_hw)
        )
        handles.append(handle)
        adapters.append(adapter)

    # adapters를 model에 attach (학습 파라미터 접근용)
    if not hasattr(model, "_vengram_adapters"):
        model._vengram_adapters = nn.ModuleList()
    model._vengram_adapters.extend(adapters)

    return handles


def remove_vengram(handles: list[Any]) -> None:
    """inject_vengram()이 반환한 handle 목록으로 hook 제거."""
    for h in handles:
        h.remove()


def _get_decoder_layers(model: nn.Module, model_type: str) -> nn.ModuleList:
    """모델 타입별로 decoder layer list를 찾아 반환."""
    if model_type in ("qwen3vl", "qwen2vl"):
        # Qwen3-VL: model.language_model.layers
        # Qwen2-VL: model.model.layers (또는 PEFT: model.model.model.layers)
        candidates = [
            lambda m: m.language_model.layers,
            lambda m: m.language_model.model.layers,
            lambda m: m.model.language_model.layers,
            lambda m: m.model.layers,
            lambda m: m.model.model.layers,
        ]
    elif model_type == "internvl2":
        # InternVL2: model.language_model.model.layers
        candidates = [
            lambda m: m.language_model.model.layers,
            lambda m: m.language_model.layers,
            lambda m: m.model.language_model.model.layers,
        ]
    elif model_type == "llava":
        candidates = [
            lambda m: m.language_model.model.layers,
        ]
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    for fn in candidates:
        try:
            layers = fn(model)
            if layers is not None:
                return layers
        except AttributeError:
            continue

    raise AttributeError(
        f"Cannot find decoder layers for model_type={model_type!r}. "
        f"Available top-level attrs: {[a for a in dir(model) if not a.startswith('_')]}"
    )
