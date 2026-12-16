"""Compare untimed EP8 device code against a pinned pre-instrumentation tree.

Run on an Ascend CANN compiler host. Does not initialize any NPU.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = '0bb7cfcc9c374a0d8578b38f88a625db18a6aefd'


def build(root, toolkit, bs, fp4, mix):
    # EP8, 56 experts, TopK 16. The registered workspace reserves the larger
    # of the streaming and low-latency capacities plus seven local experts.
    blocks = max((bs + 1) // 2, min(bs, 4096)) + 7
    src = f"""#include <deep_gemm/mega_moe.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<
        8, 56, 0, {bs}, 16, 6144, 4096, false, {blocks}, bfloat16_t, false, {fp4}, false, false, false, {mix}>);
}}
"""
    (root / 'kernel.asc').write_text(src)
    # Keep include paths identical. The compiler embeds diagnostic filenames.
    subprocess.run([toolkit / 'bin/bisheng', '-O2', '--npu-arch=dav-3510', '--cce-aicore-only',
                    '-mllvm', '-enable-hiipu-vf-loop-unroll', '-mllvm', '-cce-aicore-dcpreload-args=false',
                    '--cce-disable-vf-stack-reserved-ubuf', '-std=c++20', '-Iinclude',
                    '-I' + str(toolkit / 'aarch64-linux/asc/include/adv_api'),
                    'kernel.asc', '-o', 'kernel.rel.o'], cwd=root, check=True)
    subprocess.run([toolkit / 'bin/ld.lld', '-m', 'aicorelinux', '-Ttext', '0', '--no-mmap-output-file',
                    'kernel.rel.o', '-o', 'kernel.o'], cwd=root, check=True)
    return hashlib.sha256((root / 'kernel.o').read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, help='existing checkout of the reference revision')
    parser.add_argument('--toolkit', type=Path, default=os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/cann'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        ref, new = Path(tmp) / 'baseline', Path(tmp) / 'candidate'
        if args.reference_root:
            if args.reference_root.resolve() == ROOT:
                parser.error('The reference must be a separate checkout')
            shutil.copytree(args.reference_root / 'deep_gemm/include', ref / 'include')
        else:
            # Read only tracked headers from the fixed commit without switching branches.
            files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', REFERENCE,
                                             'deep_gemm/include/'], cwd=ROOT, text=True).splitlines()
            if not files:
                raise RuntimeError('No reference headers. Supply --reference-root for a shallow clone.')
            for name in files:
                dst = ref / Path(name).relative_to('deep_gemm')
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(subprocess.check_output(['git', 'show', f'{REFERENCE}:{name}'], cwd=ROOT))
        shutil.copytree(ROOT / 'deep_gemm/include', new / 'include')
        cases = [(bs, 'false', 'false') for bs in (2, 128, 1024, 16384)]
        cases.extend([(1024, 'false', 'true'), (1024, 'true', 'false'), (1024, 'true', 'true')])
        for case in cases:
            a, b = (build(path, args.toolkit.resolve(), *case) for path in (ref, new))
            if a != b:
                raise RuntimeError(f'Untimed kernel changed for {case}: {a} vs {b}. Check performance on device.')
            print('MATCH', case, a, flush=True)


if __name__ == '__main__':
    main()
