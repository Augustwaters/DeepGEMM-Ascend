"""Exercise the actual timer writer and Python reader with a synthetic clock on CPU."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("timer", ROOT / "deep_gemm/mega/timer.py")
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)

# The shim supplies only device intrinsics. Event storage and overflow handling
# come from the same header used by the JIT.
SHIM = """
#include <cstdint>
#define __aicore__
#define __gm__
static int64_t clk = 100000;
int64_t asc_get_system_cycle() { return clk += 100; }
void asc_store_dev(int64_t* p, int64_t x) { *p = x; }
"""
WRITER = """
#include <cstdio>
#include <vector>
#include <deep_gemm/mega_moe_timer_device.hpp>
using namespace deep_gemm::mega_moe;
using namespace deep_gemm::mega_moe::mega_moe_timer;
int main() {
    std::vector<int64_t> data(kTotalSlots);
    for (int i = 0; i < 96; i++) {
        PipelineTimer<true> t(data.data(), i);
        t.init(i % 3, 32, 64, 8, 7, 2);
        t.kernel_start();
        t.mark_fixed(kSlotInputPrep, t.now());
        if (i == 93) {
            for (int k = 0; k < 530; ++k)
                t.mark_dyn(kDynG1Wait, t.now());
#ifdef DG_MOE_TIMER_DETAIL
            t.mark_dyn(kDynG2L1B, t.now());
#endif
            t.stage_begin();
            t.seg_begin();
            t.seg_end();
            t.seg_begin();
            t.seg_end();
            t.mark_stage(kDynG1Mmad);
        }
        t.kernel_end();
        t.flush();
    }
    return std::fwrite(data.data(), 8, kTotalSlots, stdout) == kTotalSlots ? 0 : 1;
}
"""


class TimerTest(unittest.TestCase):
    def test_shapes(self):
        sizes = {timer._slots(m, None) for m in ('legacy', 'summary', 'detail')}
        sizes.update(timer._slots('timeline', cap) for cap in timer._CAPACITIES)
        self.assertEqual(len(sizes), 8)
        for mode, cap in [('summary', 512), ('timeline', None), ('timeline', 128), ('other', None)]:
            with self.assertRaises(ValueError):
                timer.allocate_timer('cpu', mode=mode, capacity=cap)
        with self.assertRaises(ValueError):
            timer.decode_timer(bytes(128))

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'c_api').mkdir()
            (tmp / 'c_api/asc_simd.h').write_text(SHIM)
            (tmp / 'writer.cpp').write_text(WRITER)
            for mode, cap in [('legacy', None), ('summary', None), ('detail', None),
                              ('timeline', 512), ('timeline', 1024)]:
                with self.subTest(mode=mode, cap=cap):
                    defs = [] if mode == 'legacy' else [f'-DDG_MOE_TIMER_CAPACITY={cap or 0}']
                    if mode == 'detail':
                        defs.append('-DDG_MOE_TIMER_DETAIL')
                    subprocess.run(['c++', '-std=c++17', '-I.', '-I', str(ROOT / 'deep_gemm/include'),
                                    *defs, 'writer.cpp', '-o', 'writer'], cwd=tmp, check=True)
                    raw = subprocess.check_output([str(tmp / 'writer')])
                    self.assertEqual(len(raw), 8 * timer.allocate_timer('cpu', mode=mode, capacity=cap).numel())
                    with self.assertRaises(ValueError):
                        timer.decode_timer(raw[:-8])
                    limited = mode == 'legacy' or cap == 512
                    if limited:
                        with self.assertRaisesRegex(ValueError, 'Lane 93 overflow'):
                            timer.decode_timer(raw)
                    dump = timer.decode_timer(raw, strict=not limited, include_events=True)
                    self.assertEqual((dump['mode'], dump['rank'], len(dump['lanes'])), (mode, 2, 96))
                    self.assertEqual(dump['lanes'][93]['overflow'], limited)
                    events = dump['lanes'][93]['dynamic']
                    wait = events['G1_WAIT']
                    count = 512 if mode == 'legacy' else 530
                    self.assertEqual(wait['count'], count)
                    self.assertAlmostEqual(wait['total_us'], count / 10)
                    self.assertEqual(wait['max_us'], 0.1)
                    self.assertEqual(len(wait.get('intervals_us', [])), min(530, dump['capacity']))
                    self.assertEqual(events['G1_MMAD']['total_us'], 0.2)
                    if mode == 'detail':
                        self.assertEqual(events['G2_L1B_FENCED']['count'], 1)


if __name__ == '__main__':
    unittest.main()
