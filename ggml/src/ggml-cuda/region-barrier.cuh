#pragma once
// Bounded software grid barrier, self-contained (HIP only) so investigation/gpu/barrier-stress.hip.cpp compiles the very same code.
// (HIP runtime header comes from the includer: common.cuh in the backend, hip_runtime.h in the stress test)

// Grid barrier state. w = two zero-initialised device words (count, generation) that return to 0 / gen+1 after every
// barrier. err = HOST-VISIBLE flag (mapped pinned memory): any block that gives up waiting sets it, the host aborts on it.
struct mfd_bar { unsigned * w; unsigned * err; };

// WHY (r3-barrier.md): a software grid barrier deadlocks forever if any block of the grid is not resident, and a
// deadlocked kernel on the shared GPU needs a full GPU reset. So the wait is BOUNDED: after MFD_SPIN_TICKS ticks of the
// constant-rate wall clock (200 ms at the 100 MHz of gfx1151; thousands of times a normal wait) the block sets the host
// flag and the whole grid leaves the kernel. Returns false when the grid is dead; callers must `return` immediately
// (output is garbage, the host aborts).
// WHY (hangreview H1): NOT clock64(). On gfx1151 clock64() is s_getreg SHADER_CYCLES, a 20-bit counter that wraps every
// 1,048,576 cycles, so `clock64() - t0` can never exceed 1.0e6 and the old 1.5e8 bound could never fire (the barrier was
// effectively unbounded). wall_clock64() is the 64-bit steady counter, it does not wrap and does not follow DVFS.
#ifndef MFD_SPIN_TICKS
#define MFD_SPIN_TICKS 20000000LL
#endif

// Sticky error flag (set by any block that timed out). A region kernel that starts after a failed one must not touch the
// poisoned barrier words: it returns at once, so a queue of region launches behind a failure ends in microseconds, not
// one bound per barrier. Stream order makes the value identical for every block at kernel start.
static __device__ __forceinline__ bool mfd_poisoned(const mfd_bar & b) {
    return __hip_atomic_load(b.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
}
static __device__ __forceinline__ bool mfd_grid_sync(const mfd_bar & b) {
    __shared__ int dead;
    const unsigned nblocks = gridDim.x;
    unsigned * bar = b.w;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        dead = 0;
        const unsigned gen = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nblocks - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const long long t0 = wall_clock64();
            while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
                // also leave at once when another block already gave up (the whole grid collapses in microseconds)
                if (wall_clock64() - t0 > MFD_SPIN_TICKS || mfd_poisoned(b)) {
                    __hip_atomic_store(b.err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    dead = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (dead) { return false; }  // uniform across the block: thread 0 wrote it before the barrier above
    __threadfence();
    return true;
}
