"""MegaMoE timer allocation and decoding. V1 is the CANN-compatible wire format."""

import struct

import torch

TIMER_REGION_BYTES = 9_511_168
TIMER_REGION_SLOTS = TIMER_REGION_BYTES // 8

_MAGIC = 0x4D4547414D4F4535
_CAPACITIES = (512, 1024, 2048, 4096, 8192)
_FIXED = ('KERNEL', 'ENTRY', 'INIT', 'INPUT_PREP', 'SEND_MASK', 'RESET', 'COUNT_TABLE',
          'COUNT_WAIT', 'RELAY_SEND', 'SHARED_G1', 'MOE_LOOP', 'SHARED_G2', 'SYNC_TAIL',
          'UNPERMUTE_WAIT', 'UNPERMUTE', 'RELAY', 'TAIL')
_EVENTS = ('DISPATCH', 'G1_MMAD', 'G1_PROLOGUE', 'G1_EPILOGUE', 'G2_MMAD', 'G2_PROLOGUE',
           'COMBINE_TILE', 'COMBINE', 'MOE_LOOP', 'G1_LOOP_WAIT', 'G2_WAIT', 'G1_WAIT')
_DETAIL = ('G1_L1A_FENCED', 'G2_L1A_FENCED', 'G1_L1B_FENCED', 'G2_L1B_FENCED',
           'RING_REUSE_WAIT', 'FIX_CREDIT_FENCED')


def _slots(mode, capacity):
    if mode == 'legacy' and capacity is None:
        return TIMER_REGION_SLOTS
    if mode == 'timeline':
        if type(capacity) is not int or capacity not in _CAPACITIES:
            raise ValueError(f'timeline requires capacity in {_CAPACITIES}')
    elif mode not in ('summary', 'detail') or capacity is not None:
        raise ValueError('Use legacy, summary, detail, or timeline with an explicit capacity')
    # The length encodes the JIT mode. Keep in sync with extended_slots().
    return (48 if mode == 'detail' else 32) + 96 * (64 + 12 * (capacity or 0) + 32) + 16


def allocate_timer(device, *, mode='legacy', capacity=None) -> torch.Tensor:
    """Allocate on the output device. Keep alive until stream completion.

    legacy: CANN V1, 512 records per event and lane.
    summary: V2 totals, peaks and counts without storing individual events.
    detail: V2 summary plus intrusive, fenced AIC probes.
    timeline: V2 summary with a bounded trace, capacity 512 through 8192.
    """
    return torch.zeros(_slots(mode, capacity), dtype=torch.int64, device=device)


def timer_bytes(timer: torch.Tensor) -> bytes:
    """Host snapshot of a finished timer region, ready to be written as timer_tail.bin."""
    return timer.detach().cpu().contiguous().numpy().tobytes()


def decode_timer(timer, *, include_events=False, strict=True):
    """Read a synchronized tensor or raw bytes. Durations are in microseconds.

    strict rejects any lane with truncated timestamps or a full trace that
    dropped events. With strict=False, V2 totals still cover all occurrences.
    Timestamps relative to a lane's entry use the device's own clock.
    """
    raw = timer_bytes(timer) if isinstance(timer, torch.Tensor) else timer
    if len(raw) < 16 * 8 or len(raw) % 8:
        raise ValueError('Invalid timer byte length')

    def word(i):
        return struct.unpack_from('<Q', raw, i * 8)[0]

    magic, version, fixed, kinds, capacity, lanes, aic, aiv, ep, experts, ticks = (
        word(i) for i in range(11))
    if (magic != _MAGIC or version not in (1, 2) or fixed != len(_FIXED) or
            (aic, aiv) != (32, 64) or ticks != 1000 or not ep or not experts):
        raise ValueError('Invalid MegaMoE timer header')
    detail = kinds == len(_EVENTS) + len(_DETAIL)
    names = _EVENTS + (_DETAIL if detail else ())
    if kinds != len(names):
        raise ValueError('Unsupported event table')
    if version == 1:
        if detail or capacity != 512 or lanes != 192:
            raise ValueError('Invalid legacy layout')
        mode, head, stride, cols = 'legacy', 16, 6176, 16
    else:
        if lanes != 96 or capacity not in (0, *_CAPACITIES) or (detail and capacity):
            raise ValueError('Invalid extended layout')
        mode = 'detail' if detail else ('timeline' if capacity else 'summary')
        head, stride, cols = (48 if detail else 32), 64 + 12 * capacity, 32
    meta = head + lanes * stride
    footer = meta + lanes * cols
    if (len(raw) != (footer + 16) * 8 or word(footer) != magic or
            word(footer + 1) != version or word(footer + 2) != len(raw) or
            word(footer + 4) >= ep):
        raise ValueError('Incomplete timer dump or invalid footer')

    def unpack(i):
        packed = word(i)
        return (packed >> 32) / ticks, (packed & 0xffffffff) / ticks

    decoded = []
    for lane in range(aic + aiv):
        offset, row = head + lane * stride, meta + lane * cols
        flags = word(row + kinds + 1)
        role = flags & 255
        if role != lane % 3 or not word(offset) or not word(offset + 1):
            raise ValueError(f'Missing timer data or incorrect role in lane {lane}')
        overflow, clamped = bool(flags & 512), bool(flags & 256)
        if strict and (overflow or clamped):
            raise ValueError(f'Lane {lane} overflow={overflow}, clamped={clamped}')
        dynamic = {}
        for i, name in enumerate(names):
            count = word(row + i)
            if capacity and count > capacity and (version == 1 or not overflow):
                raise ValueError(f'Invalid count for {name} in lane {lane}')
            start = offset + fixed + i * capacity
            if version == 1:
                durations = [word(start + j) & 0xffffffff for j in range(count)]
                total, peak = sum(durations), max(durations, default=0)
            else:
                stat = offset + fixed + 12 * capacity + 2 * i
                total, peak = word(stat), word(stat + 1)
            event = dict(count=count, total_us=total / ticks, max_us=peak / ticks)
            if include_events and capacity:
                event['intervals_us'] = [unpack(start + j) for j in range(min(count, capacity))]
            dynamic[name] = event
        decoded.append(dict(lane=lane, core=lane // 3, role=('AIC', 'AIV0', 'AIV1')[role],
                            entry_ticks=word(offset + 1), kernel_us=word(offset) / ticks,
                            clamped=clamped, overflow=overflow, dynamic=dynamic,
                            fixed_us={name: unpack(offset + i) for i, name in enumerate(_FIXED)
                                      if i >= 2 and word(offset + i)}))
    result = dict(version=version, mode=mode, capacity=capacity, rank=word(footer + 4),
                  world=ep, experts_per_rank=experts, lanes=decoded)
    if version == 2:
        result.update(mma_type='fp4xfp4' if word(16) else 'fp8xfp4',
                      mix=bool(word(17)), low_latency=bool(word(18)))
    return result
