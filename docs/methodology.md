# Methodology

## Software

JAX/jaxlib 0.12.1 with `jax-cuda12-plugin` 0.12.1 (NCCL 2.32.7 from `nvidia-nccl-cu12`),
Python 3.12, NVIDIA driver 570 (CUDA 12.8) on the 3090 host; the same JAX on the 5090
host. XLA flag names were taken from the plugin binary and checked against
`xla/debug_options_flags.cc` at openxla/xla `88251cf`; every flag used here was accepted
(XLA aborts on unknown flags).

## Collective bandwidth (`bench/collective_bw.py`)

For each collective and per-rank buffer size, two straight-line programs with K1 and K2
chained collectives (each consumes the previous result, so they cannot be combined or
overlapped) are compiled; after 2 warm-up calls each runs 7 times and

    t_op = (median T(K2) - median T(K1)) / (K2 - K1)

which cancels dispatch and synchronisation overhead. Sizes 4 KiB-256 MiB, nccl-tests
conventions for size and bus bandwidth. `--mesh 2x2 --axis dp|tp` runs the collective
along one mesh axis with all groups active at once. The all-gather chain slices the
first chunk and the reduce-scatter chain tiles its output, so the chained programs
include one extra copy kernel per step (at most a few microseconds). GPU occupancy by
other processes is logged before and after each run (`results/linkbw/occupancy.log`);
no other process was present.

The link model (`bench/fit_link_model.py`) keeps every measured point and interpolates
in log-log space; outside the measured range it uses a relative-error-weighted
alpha-beta fit. Keys are `<group size>@s<device-id stride>`.

## Compute roofline (`bench/compute_roofline.py`)

bf16 and f32 square GEMMs (256-8192) and a 256 MiB streaming kernel, same differential
method. Points with a spread above 25 % or a non-positive time are excluded from the
device model (`dropped_points`): on the 5090 all bf16 sizes below 4096 were excluded.

## Step timing (`models/moe_2d_shardy.py`)

5 warm-up steps, 20 timed steps, each `block_until_ready`; reported median, p10, p90,
min, max and spread = (max - min) / median. Peak memory = max over devices of
`memory_stats()["peak_bytes_in_use"]` after the run; `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
`experiments/run_config.py` runs every configuration in a fresh process because XLA
flags are process global.

Process-to-process drift was up to 9 % on the shared 3090 host, larger than most
differences between LHS variants, so the key configurations were repeated in 3
interleaved rounds (`experiments/repeat_interleaved.py`: A B C ... A B C ...), and the
README reports the median with the min-max range.

## Measured exposure (`analyzer/trace_compare.py`)

`jax.profiler.trace(..., create_perfetto_trace=True)` around 3 extra steps. Per GPU:
union of NCCL kernel intervals (comm busy), union of all other kernels (compute busy),
and exposed = comm busy minus compute busy, averaged over the GPUs and divided by the
number of steps. A NCCL kernel's duration includes waiting for its peer, which is what
the compute stream experiences. Per-collective rows are matched by `hlo_op`, which for
async collectives is the name of the wrapped collective (hence
`--xla_syntax_sugar_async_ops=false` in the dumps).

Nsight Systems cross-check: `nsys profile -t cuda --cuda-graph-trace=node
--capture-range=cudaProfilerApi` with `--cuda-profiler-range` in the model script, then
`nsys stats -r cuda_gpu_trace -f csv`. Without `--cuda-graph-trace=node` the kernels that
XLA launches inside CUDA graphs (command buffers) are missing from the trace and the
compute busy time drops from 115.9 ms to 20.6 ms per step, which reads as 0 % overlap.

## Static model (`analyzer/parse_hlo_overlap.py`)

The printed order of a scheduled module is the schedule. The analyzer walks it with one
compute stream and `--comm-streams` FIFO communication streams (the experiment driver
sets it to the `parallel_collective_overlap_limit` flag). A `*-start` begins at
max(compute time, stream free); the compute stream waits at the matching `*-done`; that
wait is the exposed time. A synchronous collective first drains in-flight async ones
(their wait is charged to them), then runs exposed. Compute cost per instruction:
max(FLOPs / achieved GEMM rate at that size, bytes / streaming bandwidth) + launch.
Communication cost: the link table for (kind, group size, stride) and the payload in
nccl-tests convention. The dependency bound adds, per collective, the compute that is
neither an ancestor of its start nor a descendant of its done.

`--xla-tshirt` replaces both with XLA's T-shirt sizes and keeps XLA's accounting (no
drain); it reproduces the scheduler's "wasted cycles" statistic exactly in 18 of 19
T-shirt runs and within 1 ms in the other.

## Artifacts and sanitising

Committed HLO and StableHLO are dumped with `--xla_dump_disable_metadata` and passed
through `analyzer.hlo_parser.sanitize_hlo_text` (removes source locations, stack-frame
tables and metadata). Raw profiler traces and full XLA dumps stay on the machines.
