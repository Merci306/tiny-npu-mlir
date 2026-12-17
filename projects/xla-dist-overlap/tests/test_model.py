"""End-to-end checks of the JAX model on 8 fake CPU devices and, if present, on GPUs."""
import json
import math
import os
import subprocess
import sys

import pytest

from analyzer.parse_hlo_overlap import analyze_text
from conftest import REPO


def _run(args, env_extra=None, timeout=900):
    env = dict(os.environ)
    env.update(env_extra or {})
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    p = subprocess.run(args, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    return p.stdout


def test_cpu_8_devices_train_and_dump(tmp_path):
    out = tmp_path / "s.json"
    _run([sys.executable, "models/moe_2d_shardy.py", "--platform", "cpu", "--cpu-devices", "8",
          "--mesh", "2x4", "--preset", "tiny", "--steps", "2", "--warmup", "1",
          "--dump-dir", str(tmp_path), "--out", str(out)], {"JAX_PLATFORMS": "cpu"})
    s = json.loads(out.read_text())
    assert s["shardy"] is True and s["n_devices_used"] == 8 and s["platform"] == "cpu"
    assert all(math.isfinite(v) for v in s["loss_first_last"])
    mlir = (tmp_path / "input.stablehlo.mlir").read_text()
    assert "sdy.sharding" in mlir and "sdy.mesh" in mlir
    assert "sdy.manual_computation" in mlir  # shard_map region
    res = analyze_text((tmp_path / "compiled.hlo").read_text())
    kinds = res["summary"]["by_kind"]
    assert {"all-to-all", "all-gather", "reduce-scatter", "all-reduce"} <= set(kinds)


def test_cpu_sharded_matches_single_device():
    out = _run([sys.executable, "tests/moe_equivalence.py", "--platform", "cpu", "--mesh", "2x4"],
               {"JAX_PLATFORMS": "cpu"})
    r = json.loads(out.strip().splitlines()[-1])
    assert r["devices"] == 8
    assert r["fwd_max_abs_err"] < 1e-4 * max(1.0, r["fwd_max_abs"])
    assert r["loss_sharded"] == pytest.approx(r["loss_ref"], rel=1e-5)
    assert r["w1_after_step_max_abs_err"] < 1e-6


def test_dump_stages_cpu(tmp_path):
    _run(["bash", "models/dump_spmd_hlo.sh", str(tmp_path), "--platform", "cpu", "--mesh", "2x4",
          "--preset", "tiny"], {"JAX_PLATFORMS": "cpu"})
    for f in ("01_before_optimizations.hlo", "02_after_shardy_propagation.hlo",
              "03_after_spmd_partitioning.hlo", "06_after_optimizations.hlo", "stages_report.txt"):
        assert (tmp_path / f).exists(), f
    report = (tmp_path / "stages_report.txt").read_text()
    assert "all-to-all" in report
    for f in tmp_path.iterdir():
        if f.suffix in (".hlo", ".mlir"):
            text = f.read_text()
            assert "metadata=" not in text and "source_file" not in text, f.name


def _need_gpus(n_gpus, k):
    if n_gpus < k:
        pytest.skip(f"needs {k} GPUs, found {n_gpus}")


def test_gpu_lhs_creates_async_pairs(tmp_path, n_gpus):
    _need_gpus(n_gpus, 2)
    _run(["bash", "models/dump_spmd_hlo.sh", str(tmp_path), "--mesh", "2x1", "--preset", "small"],
         {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"),
          "EXTRA_XLA_FLAGS": "--xla_gpu_enable_latency_hiding_scheduler=true"})
    res = analyze_text((tmp_path / "06_after_optimizations.hlo").read_text())
    assert res["summary"]["async_collectives"] > 0
    assert (tmp_path / "xla_lhs_schedule_stats.json").exists()
    stats = json.loads((tmp_path / "xla_lhs_schedule_stats.json").read_text())
    assert stats["total_cycles"] > 0


def test_gpu_sharded_matches_single_device(n_gpus):
    _need_gpus(n_gpus, 2)
    out = _run([sys.executable, "tests/moe_equivalence.py", "--platform", "gpu", "--mesh", "2x1"])
    r = json.loads(out.strip().splitlines()[-1])
    assert r["platform"] == "gpu"
    # GPU float32 dots may use TF32: compare loosely
    assert r["fwd_max_abs_err"] < 2e-2 * max(1.0, r["fwd_max_abs"])
    assert r["loss_sharded"] == pytest.approx(r["loss_ref"], rel=1e-2)


def test_gpu_collective_bench_smoke(tmp_path, n_gpus):
    _need_gpus(n_gpus, 2)
    out = tmp_path / "bw.json"
    _run([sys.executable, "bench/collective_bw.py", "--ops", "all_gather,all_to_all", "--sizes", "1M",
          "--reps", "3", "--out", str(out)])
    r = json.loads(out.read_text())
    assert len(r["results"]) == 2 and all(x["busbw_GBps"] > 0 for x in r["results"])
