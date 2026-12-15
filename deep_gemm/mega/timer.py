"""CANN-layout-compatible MegaMoE timer helpers.

The device layout is defined in ``include/deep_gemm/mega_moe_timer_def.hpp`` and
mirrors the CANN timer-a5 layout so ep_test's ``tools/timer_render/a5_timing.py``
can decode the dump without changes.
"""

import torch

TIMER_REGION_BYTES = 9_511_168
TIMER_REGION_SLOTS = TIMER_REGION_BYTES // 8


def allocate_timer(device) -> torch.Tensor:
    """Allocate one rank-local timer region; keep it alive until stream completion."""
    return torch.zeros(TIMER_REGION_SLOTS, dtype=torch.int64, device=device)


def timer_bytes(timer: torch.Tensor) -> bytes:
    """Host snapshot of a finished timer region, ready to be written as timer_tail.bin."""
    return timer.detach().cpu().contiguous().numpy().tobytes()
