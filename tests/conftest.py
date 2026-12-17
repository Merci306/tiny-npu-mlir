import gzip
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "tests", "data")
sys.path.insert(0, REPO)


def read_data(name: str) -> str:
    path = os.path.join(DATA, name)
    if name.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return f.read()
    with open(path) as f:
        return f.read()


def gpu_count() -> int:
    """Number of CUDA GPUs JAX can see, probed in a subprocess (0 if none)."""
    code = ("import jax\n"
            "try:\n    print(len(jax.devices('gpu')))\n"
            "except Exception:\n    print(0)\n")
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("JAX_PLATFORMS", None)
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=300, env=env)
        return int(out.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return 0


@pytest.fixture(scope="session")
def n_gpus() -> int:
    return gpu_count()
