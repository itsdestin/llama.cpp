#!/usr/bin/env bash
# review2: GPU-free matcher test. Compiles moe-ffn-decode.cu HOST-ONLY (no device code, no HIP runtime: hip* symbols are stubbed in
# hip-stubs.cpp) and runs mfd-matcher-host.cpp against it. Usage: run-host.sh [worktree] ; needs a libggml-base.so (BASE_LIB dir).
set -eu; ulimit -c 0; export TMPDIR=/home/destin/local-ai-lab/tmp
W=${1:-/home/destin/local-ai-lab/src/wt-review2}; BASE_LIB=${BASE_LIB:-/home/destin/local-ai-lab/src/build-max2/bin}
O=$TMPDIR/r2-host; mkdir -p $O; T=$(cd "$(dirname "$0")" && pwd)
D="-DGGML_USE_HIP -DGGML_HIP_NO_VMM -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I$W/ggml/src -I$W/ggml/include"
CXX=/opt/rocm/llvm/bin/clang++
nice -n 19 $CXX $D -O1 -std=gnu++17 --offload-arch=gfx1151 --cuda-host-only -w -x hip -c $W/ggml/src/ggml-cuda/moe-ffn-decode.cu -o $O/moe.o
nice -n 19 $CXX $D -O1 -std=gnu++17 --offload-arch=gfx1151 --cuda-host-only -w -x hip -c $T/mfd-matcher-host.cpp -o $O/h.o
g++ -c $T/hip-stubs.cpp -o $O/stubs.o
N=$(nm $O/moe.o | grep ' U __hip_fatbin_' | awk '{print $2}'); echo "char ${N}[1];" > $O/fb.c; gcc -c -x c $O/fb.c -o $O/fb.o
g++ $O/h.o $O/moe.o $O/stubs.o $O/fb.o -o $O/mfd-host -L$BASE_LIB -lggml-base -Wl,-rpath,$BASE_LIB
$O/mfd-host
