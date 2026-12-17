"""pytest configuration: backend selection for profiling/oracle_test.py.

    pytest profiling/oracle_test.py                       # auto: GPU if present + CPU paths
    pytest profiling/oracle_test.py --backends=triton     # GPU only
    pytest profiling/oracle_test.py --backends=triton_interpret,tpu_interpret,tpu_export

Backends: triton (Pallas->Triton on GPU), triton_interpret (generic interpret
mode on CPU), tpu_interpret (Mosaic TPU kernels in TPU interpret mode on CPU),
tpu_export (lower the TPU kernels for the TPU platform; no execution).
"""
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ALL_TEST_BACKENDS = ("triton", "triton_interpret", "tpu_interpret",
                     "tpu_export")


def pytest_addoption(parser):
  parser.addoption("--backends", default=None,
                   help="comma separated subset of " + ",".join(ALL_TEST_BACKENDS))


def _selected(config):
  opt = config.getoption("--backends")
  if opt:
    sel = [b.strip() for b in opt.split(",") if b.strip()]
    bad = set(sel) - set(ALL_TEST_BACKENDS)
    if bad:
      raise ValueError(f"unknown backends {bad}")
    return sel
  import jax
  sel = ["triton_interpret", "tpu_interpret", "tpu_export"]
  if any(d.platform == "gpu" for d in jax.devices()):
    sel.insert(0, "triton")
  return sel


def pytest_generate_tests(metafunc):
  if "backend" in metafunc.fixturenames:
    marker = metafunc.definition.get_closest_marker("backends")
    allowed = marker.args[0] if marker else ALL_TEST_BACKENDS
    sel = [b for b in _selected(metafunc.config) if b in allowed]
    metafunc.parametrize("backend", sel)


def pytest_configure(config):
  config.addinivalue_line("markers", "backends(list): backends a test supports")
