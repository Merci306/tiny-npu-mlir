"""End-to-end: model -> npu-opt -> npu-sim, checked against JAX on every
available backend (cpu always; gpu / tpu when JAX sees one)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bisect"))

import diff_bisector as DB  # noqa: E402
from tiny_npu import model as M  # noqa: E402
from tiny_npu import run as R  # noqa: E402


def _backends():
    import jax
    out = ["cpu"]
    for b in ("gpu", "tpu"):
        try:
            if jax.devices(b):
                out.append(b)
        except RuntimeError:
            pass
    return out


BACKENDS = _backends()


def bis(*argv):
    return DB.main(list(argv))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", ["f32", "f16", "int8"])
def test_correct_program(backend, dtype):
    res = bis("--dtype", dtype, "--backend", backend)
    assert res["root"] is None
    assert res["fp_root"] is None
    assert all(r["local"]["ok"] for r in res["rows"])
    assert res["stats"]["race_count"] == 0
    # The output is close to the float model.
    assert res["rows"][-1]["fp_cos"] > 0.99


@pytest.mark.parametrize("fault", ["drop-wait", "tile-bound"])
def test_compiler_fault_is_localized(fault):
    res = bis("--dtype", "int8", "--fault", fault)
    assert res["root"] == "gate_acc"  # first matmul, not anything downstream
    if fault == "drop-wait":
        assert res["stats"]["race_count"] > 0 and res["stats"]["stale_reads"] > 0


def test_overflow_is_numerics_not_compiler():
    res = bis("--dtype", "int8", "--no-clamp", "--act-scale-gain", "0.25")
    assert res["root"] is None  # compiled program is right ...
    assert res["fp_root"] == "qx"  # ... but quantizing x overflows int8


@pytest.mark.parametrize("fault", ["drop-wait", "tile-bound"])
def test_bisect_mode_agrees_and_is_cheaper(fault):
    lin = bis("--dtype", "int8", "--fault", fault)
    bi = bis("--dtype", "int8", "--fault", fault, "--mode", "bisect")
    assert bi["root"] == lin["root"]
    assert bi["sim_runs"] < len(lin["rows"])


@pytest.mark.parametrize("m,k,n,tile", [(48, 96, 80, 64), (16, 256, 512, 64),
                                        (128, 64, 64, 32), (7, 13, 5, 4)])
@pytest.mark.parametrize("double_buffer", [True, False])
def test_matmul_exact_any_shape(m, k, n, tile, double_buffer):
    r = np.random.default_rng(m * 1000 + k + n)
    a = r.integers(-128, 128, (m, k), dtype=np.int8)
    b = r.integers(-128, 128, (k, n), dtype=np.int8)
    g = M.Graph("mm")
    g.matmul("c", g.arg("a", a, "i8"), g.arg("b", b, "i8"), "i32")
    c = R.compile_graph(g, tile=(tile, tile, tile), double_buffer=double_buffer)
    s = R.simulate(g, c, probes=False)
    np.testing.assert_array_equal(s.output, a.astype(np.int64) @ b.astype(np.int64))
    assert s.stats["race_count"] == 0


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs a second JAX backend")
def test_reference_backends_agree():
    w = M.random_weights(256, 512, 1)
    x = np.random.default_rng(1).standard_normal((16, 256)).astype(np.float32)
    g, _ = M.build_mlp(x, w, "int8")
    base = g.reference("cpu")
    for b in BACKENDS[1:]:
        other = g.reference(b)
        for op in g.ops:
            if op.exact:
                np.testing.assert_array_equal(other[op.name], base[op.name])
            else:
                np.testing.assert_allclose(other[op.name], base[op.name], rtol=2e-5, atol=1e-5)


QWEN = os.environ.get("QWEN_DIR")


@pytest.mark.skipif(not QWEN, reason="set QWEN_DIR to a Qwen3 checkpoint directory")
def test_real_qwen_layer_int8():
    res = bis("--dtype", "int8", "--weights", QWEN, "--tokens", "8")
    assert res["root"] is None
    assert res["rows"][-1]["fp_cos"] > 0.98
