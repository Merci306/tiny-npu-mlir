#!/usr/bin/env python3
"""2D-parallel (TP x EP/DP) MoE transformer in JAX, partitioned with Shardy.

Mesh axes
  dp : data parallel. The routed experts are also split over this axis
       (expert parallelism, EP group == DP group, as in GShard/Switch).
  tp : tensor parallel (Megatron column/row parallel) + sequence parallel for
       the activations that flow between blocks.

Two ways of expressing parallelism are deliberately mixed:

* Attention and the shared expert are plain ``jnp`` code. Only the parameters
  and a few activations carry sharding annotations; Shardy (``sdy`` dialect,
  the default partitioner in JAX 0.12.1) propagates them and the SPMD
  partitioner inserts the all-gather / reduce-scatter / all-reduce ops.
* The routed experts are written with ``jax.shard_map`` and explicit
  collectives: all-to-all over ``dp`` (token dispatch/combine), all-gather and
  reduce-scatter over ``tp`` (the expert FFN hidden dim is split over ``tp``).

The shared-expert branch does not depend on the routed branch, which gives the
latency hiding scheduler something to overlap with the dispatch all-to-all.

Examples
  # 8 fake CPU devices, dump StableHLO(+sdy) and the compiled HLO
  python models/moe_2d_shardy.py --platform cpu --cpu-devices 8 --mesh 2x4 \
      --preset small --compile-only --dump-dir /tmp/moe_cpu

  # 4 GPUs, time 20 training steps
  python models/moe_2d_shardy.py --mesh 2x2 --preset gpu --steps 20 --out r.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import sys
import time
from functools import partial

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def _apply_platform_env(argv) -> None:
    """Platform selection has to happen before ``import jax``."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--platform", default=None)
    p.add_argument("--cpu-devices", type=int, default=8)
    a, _ = p.parse_known_args(argv)
    if a.platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        flags = os.environ.get("XLA_FLAGS", "")
        if "xla_force_host_platform_device_count" not in flags:
            os.environ["XLA_FLAGS"] = (
                flags + f" --xla_force_host_platform_device_count={a.cpu_devices}").strip()


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Config:
    batch: int = 8
    seq: int = 256
    d_model: int = 256
    n_heads: int = 8
    d_ff_expert: int = 512
    d_ff_shared: int = 512
    n_experts: int = 8
    top_k: int = 2
    capacity_factor: float = 1.25
    n_layers: int = 2
    dtype: str = "bfloat16"
    attention: bool = True
    shared_expert: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


PRESETS = {
    # unit tests on CPU
    "tiny": Config(batch=4, seq=32, d_model=64, n_heads=4, d_ff_expert=128,
                   d_ff_shared=128, n_experts=8, n_layers=2, dtype="float32"),
    # HLO walkthroughs on CPU / quick GPU runs
    "small": Config(batch=8, seq=256, d_model=256, n_heads=8, d_ff_expert=512,
                    d_ff_shared=512, n_experts=8, n_layers=2),
    # RTX 3090 experiments (bf16, ~0.3 B parameters). Wide FFNs raise compute
    # per communicated byte: on host-staged PCIe (~4 GB/s busbw) a narrower
    # model is so communication-bound that scheduling cannot matter.
    "gpu": Config(batch=8, seq=2048, d_model=1024, n_heads=16, d_ff_expert=8192,
                  d_ff_shared=8192, n_experts=8, n_layers=2),
}


def capacity(cfg: Config, dp: int, tp: int) -> int:
    tokens_local = (cfg.batch // dp) * (cfg.seq // tp)
    return int(math.ceil(cfg.capacity_factor * tokens_local * cfg.top_k / cfg.n_experts))


def check_divisibility(cfg: Config, dp: int, tp: int) -> None:
    errs = []
    if cfg.batch % dp:
        errs.append(f"batch {cfg.batch} % dp {dp}")
    if cfg.seq % tp:
        errs.append(f"seq {cfg.seq} % tp {tp}")
    if cfg.n_heads % tp:
        errs.append(f"n_heads {cfg.n_heads} % tp {tp}")
    if cfg.d_ff_expert % tp or cfg.d_ff_shared % tp:
        errs.append(f"d_ff % tp {tp}")
    if cfg.n_experts % dp:
        errs.append(f"n_experts {cfg.n_experts} % dp {dp}")
    if errs:
        raise ValueError("config not divisible by mesh: " + ", ".join(errs))


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build(cfg: Config, mesh, mode: str = "train", lr: float = 1e-3):
    """Returns (jitted_fn, make_inputs, shardings) for ``mode`` in {"train", "fwd"}.

    ``shardings`` = {"params": pytree of NamedSharding, "act": NamedSharding}."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P

    dp, tp = mesh.shape["dp"], mesh.shape["tp"]
    check_divisibility(cfg, dp, tp)
    dt = jnp.dtype(cfg.dtype)
    D, H, hd, E, K = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.n_experts, cfg.top_k
    C = capacity(cfg, dp, tp)

    def ns(spec):
        return NamedSharding(mesh, spec)

    def wsc(x, spec):
        return lax.with_sharding_constraint(x, ns(spec))

    # ---- parameters -------------------------------------------------------
    layer_specs = {"ln2": P(), "router": P(),
                   "w1": P("dp", None, "tp"), "w2": P("dp", "tp", None)}
    layer_shapes = {"ln2": (D,), "router": (D, E),
                    "w1": (E, D, cfg.d_ff_expert), "w2": (E, cfg.d_ff_expert, D)}
    if cfg.attention:
        layer_specs.update(ln1=P(), wqkv=P(None, None, "tp", None), wo=P("tp", None, None))
        layer_shapes.update(ln1=(D,), wqkv=(D, 3, H, hd), wo=(H, hd, D))
    if cfg.shared_expert:
        layer_specs.update(ws1=P(None, "tp"), ws2=P("tp", None))
        layer_shapes.update(ws1=(D, cfg.d_ff_shared), ws2=(cfg.d_ff_shared, D))
    param_specs = {"layers": [dict(layer_specs) for _ in range(cfg.n_layers)]}
    param_shardings = jax.tree.map(ns, param_specs)
    act_spec = P("dp", "tp", None)  # [batch, seq, d_model], sequence parallel

    fan_in = {"wqkv": D, "wo": H * hd, "router": D, "w1": D,
              "w2": cfg.d_ff_expert, "ws1": D, "ws2": cfg.d_ff_shared}

    def init_params(key):
        layers = []
        for i in range(cfg.n_layers):
            lk = jax.random.fold_in(key, i)
            p = {}
            for j, (name, shape) in enumerate(sorted(layer_shapes.items())):
                if name.startswith("ln"):
                    p[name] = jnp.ones(shape, dt)
                else:
                    p[name] = (jax.random.normal(jax.random.fold_in(lk, j), shape, jnp.float32)
                               / math.sqrt(fan_in[name])).astype(dt)
            layers.append(p)
        return {"layers": layers}

    def make_inputs(seed: int = 0):
        key = jax.random.PRNGKey(seed)
        params = jax.jit(init_params, out_shardings=param_shardings)(key)
        shape = (cfg.batch, cfg.seq, D)
        mk = jax.jit(lambda k: jax.random.normal(k, shape, jnp.float32).astype(dt),
                     out_shardings=ns(act_spec))
        x = mk(jax.random.fold_in(key, 1000))
        y = mk(jax.random.fold_in(key, 1001))
        return params, x, y

    # ---- blocks -----------------------------------------------------------
    def rmsnorm(x, w):
        xf = x.astype(jnp.float32)
        xf = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        return (xf * w.astype(jnp.float32)).astype(x.dtype)

    def attention(p, x):
        h = rmsnorm(x, p["ln1"])
        qkv = jnp.einsum("bsd,dthk->tbshk", h, p["wqkv"])
        # heads over tp, full sequence -> Shardy all-gathers h along seq
        qkv = wsc(qkv, P(None, "dp", None, "tp", None))
        q, k, v = qkv[0], qkv[1], qkv[2]
        s = jnp.einsum("bshk,bthk->bhst", q, k).astype(jnp.float32) / math.sqrt(hd)
        S = x.shape[1]
        mask = jnp.tril(jnp.ones((S, S), dtype=bool))
        s = jnp.where(mask[None, None], s, -1e30)
        pr = jax.nn.softmax(s, axis=-1).astype(x.dtype)
        o = jnp.einsum("bhst,bthk->bshk", pr, v)
        out = jnp.einsum("bshk,hkd->bsd", o, p["wo"])
        out = wsc(out, act_spec)  # row-parallel output -> reduce-scatter on seq
        return x + out

    def _routed_local(h, router, w1, w2):
        """Per-device body of the routed experts (inside shard_map)."""
        b, s, d = h.shape
        t = h.reshape(b * s, d)
        T = t.shape[0]
        logits = jnp.dot(t, router, preferred_element_type=jnp.float32)  # [T, E]
        probs = jax.nn.softmax(logits, axis=-1)
        gate, idx = lax.top_k(probs, K)  # [T, K]
        gate = gate / jnp.sum(gate, axis=-1, keepdims=True)
        flat_e = idx.reshape(-1)  # token-major [T*K]
        onehot = jax.nn.one_hot(flat_e, E, dtype=jnp.int32)
        pos = jnp.sum(jnp.cumsum(onehot, axis=0) * onehot, axis=-1) - 1
        pos = jnp.where(pos < C, pos, C)  # over capacity -> out of bounds -> dropped
        tok = jnp.repeat(t, K, axis=0)
        buf = jnp.zeros((E, C, d), t.dtype).at[flat_e, pos].set(tok, mode="drop")
        # EP dispatch: [E, C, d] -> [E/dp, dp*C, d]
        buf = lax.all_to_all(buf, "dp", 0, 1, tiled=True)
        # TP: every tp rank needs the tokens of its tp peers
        buf = lax.all_gather(buf, "tp", axis=1, tiled=True)
        hid = jax.nn.gelu(jnp.einsum("ecd,edf->ecf", buf, w1))
        out = jnp.einsum("ecf,efd->ecd", hid, w2)  # partial sum over tp
        out = lax.psum_scatter(out, "tp", scatter_dimension=1, tiled=True)
        # EP combine: [E/dp, dp*C, d] -> [E, C, d]
        out = lax.all_to_all(out, "dp", 1, 0, tiled=True)
        got = out.at[flat_e, pos].get(mode="fill", fill_value=0)  # [T*K, d]
        y = jnp.sum(got.reshape(T, K, d) * gate[..., None].astype(got.dtype), axis=1)
        return y.reshape(b, s, d)

    routed = jax.shard_map(
        _routed_local, mesh=mesh,
        in_specs=(act_spec, P(), P("dp", None, "tp"), P("dp", "tp", None)),
        out_specs=act_spec)

    def moe(p, x):
        h = rmsnorm(x, p["ln2"])
        y = routed(h, p["router"], p["w1"], p["w2"])
        if cfg.shared_expert:
            a = jnp.einsum("bsd,df->bsf", h, p["ws1"])
            a = wsc(a, P("dp", None, "tp"))  # column parallel, gathers seq
            a = jax.nn.gelu(a)
            z = jnp.einsum("bsf,fd->bsd", a, p["ws2"])
            z = wsc(z, act_spec)  # row parallel -> reduce-scatter
            y = y + z
        return x + y

    def forward(params, x):
        for p in params["layers"]:
            if cfg.attention:
                x = attention(p, x)
            x = moe(p, x)
        return x

    def loss_fn(params, x, y):
        out = forward(params, x)
        return jnp.mean(jnp.square(out.astype(jnp.float32) - y.astype(jnp.float32)))

    if mode == "train":
        def train_step(params, x, y):
            loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
            params = jax.tree.map(lambda w, g: (w - lr * g).astype(w.dtype), params, grads)
            return params, loss

        fn = jax.jit(train_step,
                     in_shardings=(param_shardings, ns(act_spec), ns(act_spec)),
                     out_shardings=(param_shardings, ns(P())),
                     donate_argnums=(0,))
    elif mode == "fwd":
        def forward_step(params, x, y):
            del y
            return forward(params, x)

        fn = jax.jit(forward_step,
                     in_shardings=(param_shardings, ns(act_spec), ns(act_spec)),
                     out_shardings=ns(act_spec))
    else:
        raise ValueError(mode)
    return fn, make_inputs, {"params": param_shardings, "act": ns(act_spec)}


def make_mesh(dp: int, tp: int):
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    devs = jax.devices()
    if len(devs) < dp * tp:
        raise ValueError(f"mesh {dp}x{tp} needs {dp*tp} devices, have {len(devs)}")
    # natural order: tp is the minor axis, so tp groups are {0,1},{2,3},...
    arr = np.array(devs[: dp * tp]).reshape(dp, tp)
    return Mesh(arr, ("dp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def _load_cudart():
    """The CUDA runtime JAX itself loaded (pip wheel), for cudaProfilerStart/Stop."""
    import ctypes
    import glob as _glob
    import importlib.util

    cands = []
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        cands += _glob.glob(os.path.join(root, "cuda_runtime", "lib", "libcudart.so*"))
    cands += ["libcudart.so", "libcudart.so.12"]
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError:
            continue
    raise RuntimeError("libcudart not found")


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    _apply_platform_env(argv)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", default=None, help="cpu | gpu (default: JAX default)")
    ap.add_argument("--cpu-devices", type=int, default=8)
    ap.add_argument("--mesh", default="2x4", help="DPxTP, e.g. 2x4")
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--mode", default="train", choices=["train", "fwd"])
    for f in dataclasses.fields(Config):
        if f.type in ("int", "float", "str"):
            ap.add_argument("--" + f.name.replace("_", "-"),
                            type={"int": int, "float": float, "str": str}[f.type], default=None)
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--no-shared-expert", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--dump-dir", default=None,
                    help="write stablehlo (with sdy shardings), compiled HLO, memory stats")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--profile-dir", default=None,
                    help="capture a jax.profiler trace of --profile-steps steps")
    ap.add_argument("--profile-steps", type=int, default=5)
    ap.add_argument("--cuda-profiler-range", action="store_true",
                    help="bracket --profile-steps extra steps with cudaProfilerStart/Stop (nsys)")
    ap.add_argument("--out", default=None, help="write a JSON summary here")
    args = ap.parse_args(argv)

    import jax
    from analyzer.hlo_parser import sanitize_hlo_text

    cfg = PRESETS[args.preset]
    over = {f.name: getattr(args, f.name) for f in dataclasses.fields(Config)
            if hasattr(args, f.name) and getattr(args, f.name) is not None}
    if args.no_attention:
        over["attention"] = False
    if args.no_shared_expert:
        over["shared_expert"] = False
    cfg = dataclasses.replace(cfg, **over)
    dp, tp = (int(v) for v in args.mesh.lower().split("x"))
    mesh = make_mesh(dp, tp)

    fn, make_inputs, _ = build(cfg, mesh, args.mode)
    params, x, y = make_inputs()
    t0 = time.perf_counter()
    lowered = fn.lower(params, x, y)
    compiled = lowered.compile()
    compile_s = time.perf_counter() - t0
    ma = compiled.memory_analysis()
    mem = {k: int(getattr(ma, k)) for k in (
        "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
        "temp_size_in_bytes", "generated_code_size_in_bytes")} if ma is not None else {}

    summary = dict(
        config=dataclasses.asdict(cfg), mesh=dict(dp=dp, tp=tp), mode=args.mode,
        capacity=capacity(cfg, dp, tp),
        platform=jax.devices()[0].platform, device_kind=jax.devices()[0].device_kind,
        n_devices_used=dp * tp, jax_version=jax.__version__,
        shardy=bool(jax.config.jax_use_shardy_partitioner),
        # dump/profile paths are machine specific: keep only the flag names
        xla_flags=re.sub(r"=(/|\.)[^\s]*", "=<path>", os.environ.get("XLA_FLAGS", "")).split(),
        compile_s=compile_s, compiled_memory=mem,
    )
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        with open(os.path.join(args.dump_dir, "input.stablehlo.mlir"), "w") as f:
            f.write(sanitize_hlo_text(lowered.as_text()))
        with open(os.path.join(args.dump_dir, "compiled.hlo"), "w") as f:
            f.write(sanitize_hlo_text(compiled.as_text()))

    if not args.compile_only:
        state = params
        def one_step(st):
            if args.mode == "train":
                st, loss = compiled(st, x, y)
                loss.block_until_ready()
                return st, float(loss)
            out = compiled(st, x, y)
            out.block_until_ready()
            return st, None

        losses = []
        for _ in range(args.warmup):
            state, l = one_step(state)
        times = []
        for _ in range(args.steps):
            t1 = time.perf_counter()
            state, l = one_step(state)
            times.append((time.perf_counter() - t1) * 1e3)
            losses.append(l)
        if args.profile_dir:
            os.makedirs(args.profile_dir, exist_ok=True)
            with jax.profiler.trace(args.profile_dir, create_perfetto_trace=True):
                for _ in range(args.profile_steps):
                    state, l = one_step(state)
        if args.cuda_profiler_range:
            # for `nsys profile --capture-range=cudaProfilerApi`: only these steps
            cudart = _load_cudart()
            cudart.cudaProfilerStart()
            for _ in range(args.profile_steps):
                state, l = one_step(state)
            cudart.cudaProfilerStop()
        peak = []
        for d in jax.local_devices()[: dp * tp]:
            try:
                st = d.memory_stats() or {}
            except Exception:  # CPU devices do not report memory stats
                st = {}
            if "peak_bytes_in_use" in st:
                peak.append(int(st["peak_bytes_in_use"]))
        tokens = cfg.batch * cfg.seq
        med = statistics.median(times)
        summary.update(
            step_ms=dict(median=med, p10=_pct(times, 0.1), p90=_pct(times, 0.9),
                         min=min(times), max=max(times), n=len(times),
                         spread_pct=(max(times) - min(times)) / med * 100),
            tokens_per_s=tokens / (med / 1e3),
            loss_first_last=[losses[0], losses[-1]] if losses and losses[0] is not None else None,
            peak_bytes_in_use=dict(max=max(peak), per_device=peak) if peak else None,
        )
        print(f"step median {med:.3f} ms (p10 {summary['step_ms']['p10']:.3f}, "
              f"p90 {summary['step_ms']['p90']:.3f}, n={len(times)})"
              + (f", peak {max(peak)/2**20:.1f} MiB" if peak else ""))
    print(f"compile {compile_s:.1f}s, temp {mem.get('temp_size_in_bytes', 0)/2**20:.1f} MiB, "
          f"capacity {summary['capacity']}, shardy={summary['shardy']}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
