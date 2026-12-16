# Design-space sweep: SRAM size x precision x tokens

Workload: the SwiGLU MLP of layer 0 of Qwen3-0.6B (D=1024, F=3072; three
matmuls, 151 M MACs at 16 tokens, 1.21 G MACs at 128 tokens), compiled with
`-npu-lower-linalg -npu-plan-sram` and run on `npu-sim`. Every point was also
checked against the JAX reference of the same arithmetic: int8 outputs are
bit-exact, f16 within 2.2e-5 and f32 within 6.6e-7 relative error.

Reproduce: `python benchmarks/run_dse_sweep.py --weights $QWEN_DIR --out results/dse`
(42 points, 0.3-12 s each). Raw data: [results/dse/dse.csv](../results/dse/dse.csv),
plot: [results/dse/dse.png](../results/dse/dse.png).

Machine model (simulator defaults): 1 GHz; one DMA engine at 32 B/cycle with
200 cycles latency; MAC array 1024 int8 / 256 f16 / 64 f32 MACs per cycle;
64-lane vector unit. Energy per op from Horowitz (ISSCC 2014, 45 nm); SRAM
energy per byte scales with sqrt(capacity) from 2.5 pJ/B at 32 KB; DRAM
160 pJ/B. **No leakage is modelled**, so large SRAMs look cheaper than they
are. Tile sizes are the largest square tiles that fit 90% of the SRAM.

## Results (selected rows)

| tokens | dtype | SRAM | latency (us) | DMA util | DRAM energy (uJ) | total energy (uJ) |
|---|---|---|---|---|---|---|
| 16 | int8 | 64 KB | 484.8 | 0.83 | 2070 | 2232 |
| 16 | int8 | 512 KB | 445.5 | 0.87 | 1976 | 2306 |
| 16 | int8 | 4 MB | 458.0 | 0.82 | 1929 | 2713 |
| 16 | f16 | 512 KB | 804.5 | 0.83 | 3424 | 4126 |
| 16 | f32 | 512 KB | 2589.0 | 0.51 | 6963 | 8622 |
| 128 | int8 | 64 KB | 2799.9 | 0.63 | 8980 | 10207 |
| 128 | int8 | 256 KB | 2025.2 | 0.57 | 5960 | 7308 |
| 128 | int8 | 1 MB | 2029.9 | 0.46 | 4828 | 6234 |
| 128 | int8 | 4 MB | 2023.5 | 0.47 | 4828 | 7353 |
| 128 | f16 | 64 KB | 5700.2 | 0.47 | 13799 | 16758 |
| 128 | f16 | 2 MB | 5402.8 | 0.20 | 5495 | 9061 |
| 128 | f32 | 64 KB | 22325.9 | 0.72 | 49661 | 58482 |
| 128 | f32 | 1 MB | 19549.8 | 0.10 | 10402 | 18334 |

## What the numbers say (under this model)

1. **Decode (16 tokens) is bound by the DMA, not by the SRAM.** Every weight is
   read once whatever the tile size, so going from 64 KB to 4 MB changes
   latency by less than 9% for int8, with the DMA engine 82-87% busy. The
   lever is bytes per weight: int8 is 1.81x faster than f16 at 512 KB. f32 is
   different again: at 64 MACs/cycle it becomes MAC-bound (151 M / 64 = 2.36 M
   cycles, and 2.59 M were measured).
2. **Prefill (128 tokens) gains from SRAM up to a point.** int8 latency drops
   28% from 64 KB to 256 KB, then stays flat; DRAM energy falls 46% by 1 MB
   because bigger tiles re-read less of A and B.
3. **There is an energy-optimal SRAM size.** For int8 prefill, total energy
   is lowest at 1 MB (6234 uJ) and rises at 2 and 4 MB (+7%, +18%), because
   the sqrt-scaled SRAM access energy grows faster than the DRAM saving.
   Adding leakage would move the optimum smaller still.
4. **Bigger tiles are not monotonically better.** f16 decode is 11% slower
   at 2 MB than at 512 KB. Likely cause (estimated, not isolated): double
   buffering only hides loads *within* the K loop, so the first K-tile load of
   every (m, n) tile is exposed; with 256-wide tiles that load is a 128 KB B
   tile (~4k cycles each), which by a rough count accounts for about two
   thirds of the 89 us difference.

## What it does not say

* Absolute numbers depend on the assumed MAC rates, DMA bandwidth and 45 nm
  energies; compare points with each other, not with real chips.
* No leakage, one DMA engine, no DMA/compute contention for SRAM ports.
* Elementwise ops are only row-tiled, so a row of the widest op must fit; the
  sweep starts at 64 KB for that reason.
