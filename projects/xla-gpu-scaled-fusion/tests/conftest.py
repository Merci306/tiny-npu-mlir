import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import pytest  # noqa: E402

from sfusion import device  # noqa: E402


def pytest_report_header(config):
  return f"sfusion device: {device.describe()}"


ON_GPU = jax.default_backend() == "gpu"
CC = device.cuda_cc()

requires_gpu = pytest.mark.skipif(not ON_GPU, reason="needs a CUDA GPU")


def requires_cc(major, minor=None):
  ok = CC is not None and CC[0] == major and (minor is None or CC[1] == minor)
  return pytest.mark.skipif(not ok, reason=f"needs compute capability {major}.{minor or 'x'}, have {CC}")
