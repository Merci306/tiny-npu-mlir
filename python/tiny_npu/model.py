"""A tiny graph DSL that emits two things from one description:

* bufferized linalg MLIR (DRAM memrefs) for the compiler, every op tagged with
  ``npu.name`` so the lowering puts an ``npu.probe`` after it, and
* a JAX reference that evaluates the *same* integer / float semantics op by op
  on any JAX backend (CPU, GPU, TPU).

Models: a Qwen-style SwiGLU MLP block ``y = down(silu(gate(x)) * up(x))`` in
f32, f16 (f16 operands, f32 accumulate) and int8 (W8A8: per-tensor activation
scales, per-channel weight scales, int32 accumulate).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Optional

import numpy as np

NP = {"f32": np.float32, "f16": np.float16, "i8": np.int8, "i32": np.int32}
MLIR = {"f32": "f32", "f16": "f16", "i8": "i8", "i32": "i32"}


def fmt_f32(v: float) -> str:
    """Exact MLIR literal for a float32 value."""
    return f"0x{np.float32(v).view(np.uint32):08X}"


@dataclasses.dataclass
class Tensor:
    name: str
    shape: tuple
    dtype: str
    data: Optional[np.ndarray] = None  # set for graph inputs

    def mtype(self) -> str:
        return "memref<" + "x".join(str(s) for s in self.shape) + "x" + MLIR[self.dtype] + ">"


@dataclasses.dataclass
class Op:
    name: str
    kind: str  # "matmul" | "ewise"
    ins: list
    out: Tensor
    # ewise only
    maps: list = dataclasses.field(default_factory=list)
    body: Optional[Callable] = None  # (arg names) -> (lines, result name)
    ref: Optional[Callable] = None  # jnp function of the input arrays
    exact: bool = False  # integer-exact op (compare bit for bit)


class Graph:
    def __init__(self, name: str):
        self.name = name
        self.args: list[Tensor] = []
        self.ops: list[Op] = []

    # -- building ------------------------------------------------------------
    def arg(self, name, data: np.ndarray, dtype: str) -> Tensor:
        t = Tensor(name, tuple(data.shape), dtype, np.ascontiguousarray(data.astype(NP[dtype])))
        self.args.append(t)
        return t

    def matmul(self, name, a: Tensor, b: Tensor, out_dtype: str) -> Tensor:
        out = Tensor(name, (a.shape[0], b.shape[1]), out_dtype)
        self.ops.append(Op(name, "matmul", [a, b], out, exact=out_dtype == "i32"))
        return out

    def ewise(self, name, ins, out_dtype, body, ref, maps=None, exact=False) -> Tensor:
        shape = ins[0].shape if maps is None else max((t.shape for t in ins), key=len)
        out = Tensor(name, shape, out_dtype)
        rank = len(shape)
        ident = "(" + ", ".join(f"d{i}" for i in range(rank)) + ")"
        maps = maps or [ident] * len(ins)
        self.ops.append(Op(name, "ewise", list(ins), out, maps + [ident], body, ref, exact))
        return out

    @property
    def output(self) -> Tensor:
        return self.ops[-1].out

    # -- MLIR ----------------------------------------------------------------
    def to_mlir(self) -> str:
        out = self.output
        params = [f"%{t.name}: {t.mtype()}" for t in self.args] + [f"%{out.name}: {out.mtype()}"]
        lines = [f"func.func @{self.name}({', '.join(params)}) {{"]
        lines.append("  %zero_f32 = arith.constant 0.0 : f32")
        lines.append("  %zero_i32 = arith.constant 0 : i32")
        for op in self.ops:
            if op.out is not out:
                lines.append(f"  %{op.out.name} = memref.alloc() : {op.out.mtype()}")
        for op in self.ops:
            o = op.out
            if op.kind == "matmul":
                a, b = op.ins
                zero = "%zero_i32" if o.dtype == "i32" else "%zero_f32"
                lines.append(f"  linalg.fill ins({zero} : {MLIR[o.dtype]}) outs(%{o.name} : {o.mtype()})")
                lines.append(
                    f'  linalg.matmul {{npu.name = "{op.name}"}} ins(%{a.name}, %{b.name} : '
                    f"{a.mtype()}, {b.mtype()}) outs(%{o.name} : {o.mtype()})")
                continue
            rank = len(o.shape)
            dims = "(" + ", ".join(f"d{i}" for i in range(rank)) + ")"
            maps = ", ".join(f"affine_map<{dims} -> {m}>" for m in op.maps)
            iters = ", ".join(['"parallel"'] * rank)
            ins = ", ".join(f"%{t.name}" for t in op.ins)
            types = ", ".join(t.mtype() for t in op.ins)
            lines.append(
                f"  linalg.generic {{indexing_maps = [{maps}], iterator_types = [{iters}]}} "
                f"ins({ins} : {types}) outs(%{o.name} : {o.mtype()}) attrs = {{npu.name = \"{op.name}\"}} {{")
            argnames = [f"%a{i}" for i in range(len(op.ins))]
            sig = ", ".join(f"{n}: {MLIR[t.dtype]}" for n, t in zip(argnames, op.ins))
            lines.append(f"  ^bb0({sig}, %o: {MLIR[o.dtype]}):")
            body, res = op.body(argnames)
            lines += ["    " + l for l in body]
            lines.append(f"    linalg.yield {res} : {MLIR[o.dtype]}")
            lines.append("  }")
        lines.append("  return")
        lines.append("}")
        return "\n".join(lines) + "\n"

    # -- reference -------------------------------------------------------------
    def reference(self, backend: str = "cpu", inputs: Optional[dict] = None) -> dict:
        """Evaluate every op with JAX on `backend`. `inputs` overrides op
        inputs by tensor name (used for op-local checks)."""
        import jax
        import jax.numpy as jnp

        dev = jax.devices(backend)[0]
        env = {t.name: jax.device_put(t.data, dev) for t in self.args}
        if inputs:
            env.update({k: jax.device_put(v, dev) for k, v in inputs.items()})
        res = {}
        with jax.default_device(dev):
            for op in self.ops:
                xs = [env[t.name] for t in op.ins]
                if op.kind == "matmul":
                    a, b = xs
                    if op.out.dtype == "i32":
                        y = jnp.matmul(a.astype(jnp.int32), b.astype(jnp.int32))
                    else:
                        # HIGHEST: GPUs would otherwise use TF32 for f32 dots.
                        y = jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST,
                                       preferred_element_type=jnp.float32)
                else:
                    y = op.ref(*xs)
                y = y.astype(NP[op.out.dtype])
                if not (inputs and op.out.name in inputs):
                    env[op.out.name] = y
                res[op.name] = np.asarray(jax.device_get(y))
        return res


# ---------------------------------------------------------------------------
# Elementwise building blocks (MLIR body + matching JAX semantics)
# ---------------------------------------------------------------------------

def silu_mul_body(a):
    g, u = a
    return ([f"%n = arith.negf {g} : f32",
             f"%e = math.exp %n : f32",
             "%one = arith.constant 1.0 : f32",
             "%d = arith.addf %one, %e : f32",
             f"%s = arith.divf {g}, %d : f32",
             f"%r = arith.mulf %s, {u} : f32"], "%r")


def silu_mul_ref(g, u):
    import jax.numpy as jnp
    return (g / (1.0 + jnp.exp(-g))) * u


def quant_body(scale: float, clamp: bool):
    def body(a):
        (x,) = a
        lines = [f"%s = arith.constant {fmt_f32(scale)} : f32",
                 f"%q = arith.divf {x}, %s : f32",
                 "%r = math.roundeven %q : f32"]
        last = "%r"
        if clamp:
            lines += ["%lo = arith.constant -128.0 : f32",
                      "%hi = arith.constant 127.0 : f32",
                      "%c1 = arith.maximumf %r, %lo : f32",
                      "%c2 = arith.minimumf %c1, %hi : f32"]
            last = "%c2"
        lines.append(f"%i = arith.fptosi {last} : f32 to i8")
        return lines, "%i"
    return body


def quant_ref(scale: float, clamp: bool):
    def ref(x):
        import jax
        import jax.numpy as jnp
        q = jnp.round(x / np.float32(scale))  # round half to even
        if clamp:
            return jnp.clip(q, -128, 127).astype(jnp.int8)
        # The NPU truncates out-of-range conversions modulo 2^8.
        w = (q.astype(jnp.int32) & 0xFF).astype(jnp.uint8)
        return jax.lax.bitcast_convert_type(w, jnp.int8)
    return ref


def dequant_body(a):
    acc, s = a
    return ([f"%f = arith.sitofp {acc} : i32 to f32", f"%r = arith.mulf %f, {s} : f32"], "%r")


def dequant_ref(acc, s):
    return acc.astype("float32") * s


def to_f16_body(a):
    (x,) = a
    return ([f"%r = arith.truncf {x} : f32 to f16"], "%r")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class MlpWeights:
    wg: np.ndarray  # [D, F]
    wu: np.ndarray  # [D, F]
    wd: np.ndarray  # [F, D]


def random_weights(d: int, f: int, seed: int = 0) -> MlpWeights:
    r = np.random.default_rng(seed)
    return MlpWeights((r.standard_normal((d, f)) / np.sqrt(d)).astype(np.float32),
                      (r.standard_normal((d, f)) / np.sqrt(d)).astype(np.float32),
                      (r.standard_normal((f, d)) / np.sqrt(f)).astype(np.float32))


def qwen_weights(model_dir: str, layer: int = 0) -> MlpWeights:
    """MLP weights of one layer of a HF Qwen/Llama checkpoint (safetensors).
    HF stores Linear weights as [out, in]; we use [in, out]."""
    import glob
    import os

    import ml_dtypes  # noqa: F401  (registers bfloat16 with numpy; HF weights are bf16)
    from safetensors import safe_open
    pre = f"model.layers.{layer}.mlp."
    got = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, "np") as f:
            for k in f.keys():
                if k.startswith(pre):
                    got[k[len(pre):]] = f.get_tensor(k)
    if not got:
        raise FileNotFoundError(f"no {pre}* tensors in {model_dir}")
    t = lambda k: np.ascontiguousarray(got[k + ".weight"].astype(np.float32).T)
    return MlpWeights(t("gate_proj"), t("up_proj"), t("down_proj"))


def mlp_float(x: np.ndarray, w: MlpWeights) -> dict:
    """Plain float64 model for accuracy checks: name -> real-valued tensor."""
    x = x.astype(np.float64)
    g = x @ w.wg
    u = x @ w.wu
    h = g / (1 + np.exp(-g)) * u
    return {"x": x, "g": g, "u": u, "h": h, "y": h @ w.wd}


def build_mlp(x: np.ndarray, w: MlpWeights, dtype: str = "int8", clamp: bool = True,
              act_scale_gain: float = 1.0):
    """Returns (graph, accuracy) where accuracy maps op name -> (fp reference
    tensor name, function turning the op's output into real units).

    `act_scale_gain` < 1 shrinks the calibrated activation scales, i.e. a
    calibration set with smaller activations than the real input: with
    clamp=False this overflows int8."""
    g = Graph("mlp")
    acc = {}
    if dtype in ("f32", "f16"):
        lo = dtype
        xa = g.arg("x", x, lo)
        wg, wu, wd = (g.arg(n, a, lo) for n, a in (("wg", w.wg), ("wu", w.wu), ("wd", w.wd)))
        gate = g.matmul("gate", xa, wg, "f32")
        up = g.matmul("up", xa, wu, "f32")
        h = g.ewise("h", [gate, up], "f32", silu_mul_body, silu_mul_ref)
        if dtype == "f16":
            h = g.ewise("h16", [h], "f16", to_f16_body, lambda v: v.astype("float16"))
            acc["h16"] = ("h", lambda v: v)
        g.matmul("y", h, wd, "f32")
        acc.update(gate=("g", lambda v: v), up=("u", lambda v: v), h=("h", lambda v: v),
                   y=("y", lambda v: v))
        return g, acc

    assert dtype == "int8"
    fp = mlp_float(x, w)
    sx = float(np.abs(x).max() / 127 * act_scale_gain)
    sh = float(np.abs(fp["h"]).max() / 127 * act_scale_gain)

    def qw(m):
        s = np.abs(m).max(axis=0) / 127  # per output channel
        s[s == 0] = 1
        return np.clip(np.round(m / s), -127, 127).astype(np.int8), s.astype(np.float32)

    wgq, swg = qw(w.wg)
    wuq, swu = qw(w.wu)
    wdq, swd = qw(w.wd)
    xa = g.arg("x", x, "f32")
    a_wg = g.arg("wg", wgq, "i8")
    a_wu = g.arg("wu", wuq, "i8")
    a_wd = g.arg("wd", wdq, "i8")
    sg = g.arg("sg", (swg * np.float32(sx)).astype(np.float32), "f32")
    su = g.arg("su", (swu * np.float32(sx)).astype(np.float32), "f32")
    sd = g.arg("sd", (swd * np.float32(sh)).astype(np.float32), "f32")
    col = ["(d0, d1)", "(d1)"]

    qx = g.ewise("qx", [xa], "i8", quant_body(sx, clamp), quant_ref(sx, clamp), exact=True)
    ga = g.matmul("gate_acc", qx, a_wg, "i32")
    gate = g.ewise("gate", [ga, sg], "f32", dequant_body, dequant_ref, maps=col)
    ua = g.matmul("up_acc", qx, a_wu, "i32")
    up = g.ewise("up", [ua, su], "f32", dequant_body, dequant_ref, maps=col)
    h = g.ewise("h", [gate, up], "f32", silu_mul_body, silu_mul_ref)
    qh = g.ewise("qh", [h], "i8", quant_body(sh, clamp), quant_ref(sh, clamp), exact=True)
    da = g.matmul("down_acc", qh, a_wd, "i32")
    g.ewise("y", [da, sd], "f32", dequant_body, dequant_ref, maps=col)

    sgv, suv, sdv = (swg * sx).astype(np.float64), (swu * sx).astype(np.float64), (swd * sh).astype(np.float64)
    acc.update(
        qx=("x", lambda v: v.astype(np.float64) * sx),
        gate_acc=("g", lambda v: v.astype(np.float64) * sgv),
        gate=("g", lambda v: v), up_acc=("u", lambda v: v.astype(np.float64) * suv),
        up=("u", lambda v: v), h=("h", lambda v: v),
        qh=("h", lambda v: v.astype(np.float64) * sh),
        down_acc=("y", lambda v: v.astype(np.float64) * sdv), y=("y", lambda v: v))
    return g, acc
