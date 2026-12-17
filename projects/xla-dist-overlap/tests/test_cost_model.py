import json
import os

import pytest

from analyzer.cost_model import MODEL_DIR, DeviceModel, LinkModel, XlaApproxModel, wire_bytes
from analyzer.hlo_parser import parse_instruction
from bench.fit_link_model import fit_alpha_beta


def test_wire_bytes_factors():
    assert wire_bytes("all-gather", 1000, 4) == pytest.approx(750)
    assert wire_bytes("all-reduce", 1000, 4) == pytest.approx(1500)
    assert wire_bytes("collective-permute", 1000, 4) == pytest.approx(1000)
    assert wire_bytes("all-to-all", 1000, 1) == 0


def test_alpha_beta_fit_recovers_parameters():
    sizes = [2 ** k for k in range(12, 28, 2)]
    a, b = 25.0, 4.0  # us, GB/s
    ts = [a + wire_bytes("all-gather", s, 2) / (b * 1e3) for s in sizes]
    fa, fb = fit_alpha_beta("all-gather", 2, sizes, ts)
    assert fa == pytest.approx(a, rel=1e-6) and fb == pytest.approx(b, rel=1e-6)


def test_link_table_interpolation_and_keys():
    table = {"all-to-all": {
        "2@s1": {"size": [1000, 100000], "t_us": [10.0, 100.0], "alpha_us": 9.0, "busbw_GBps": 1.0},
        "2@s2": {"size": [1000, 100000], "t_us": [20.0, 200.0], "alpha_us": 19.0, "busbw_GBps": 0.5},
    }}
    lm = LinkModel(name="t", table=table)
    assert lm.time_us("all-to-all", 1000, 2, 1) == pytest.approx(10.0)  # exact point
    assert lm.time_us("all-to-all", 100000, 2, 2) == pytest.approx(200.0)
    assert lm.time_us("all-to-all", 10000, 2, 1) == pytest.approx(31.6227766)  # log-log midpoint
    # outside the measured range -> alpha-beta of the same key
    assert lm.time_us("all-to-all", 10 ** 7, 2, 1) == pytest.approx(9.0 + 0.5e7 / 1e3)
    # unmeasured kind falls back (ragged-all-to-all -> all-to-all)
    assert lm.time_us("ragged-all-to-all", 1000, 2, 1) == pytest.approx(10.0)
    # unmeasured group size: nearest key's alpha-beta with the right wire factor
    assert lm.time_us("all-to-all", 10 ** 6, 4, 1) == pytest.approx(9.0 + 0.75e6 / 1e3)


def test_device_curve_and_roofline():
    dm = DeviceModel(name="t", matmul_tflops={"bf16": 100.0}, mem_GBps=1000.0, launch_us=2.0,
                     matmul_curve={"bf16": [[1e9, 10.0], [1e12, 100.0]]})
    assert dm.matmul_rate("bf16", 1e12) == pytest.approx(100.0)
    assert dm.matmul_rate("bf16", 1e13) == pytest.approx(100.0)
    assert dm.matmul_rate("bf16", 3.16227766e10) == pytest.approx(31.6227766, rel=1e-6)
    # memory bound op: 1 MB / 1 TB/s = 1 us (+2 us launch)
    assert dm.op_time_us(0, 1e6, "bf16") == pytest.approx(3.0)


def test_xla_tshirt_costs():
    m = XlaApproxModel()
    loop = parse_instruction("%f = f32[8]{0} fusion(%a), kind=kLoop, calls=%c")
    custom = parse_instruction("%g = f32[8]{0} fusion(%a), kind=kCustom, calls=%c")
    cc = parse_instruction('%h = (f32[8]{0}, s8[4]{0}) custom-call(%a), custom_call_target="__cublas$gemm"')
    assert (m.node_cost(loop), m.node_cost(custom), m.node_cost(cc)) == (1000.0, 1.0, 1000.0)


@pytest.mark.parametrize("name", ["device_rtx3090.json", "link_rtx3090_gpus01.json",
                                  "link_rtx3090_gpus0123.json"])
def test_shipped_models_load(name):
    path = os.path.join(MODEL_DIR, name)
    with open(path) as f:
        d = json.load(f)
    assert d["name"]
    if name.startswith("device"):
        dm = DeviceModel.load(path)
        assert 10 < dm.matmul_rate("bf16", 1e13) < 200
    else:
        lm = LinkModel.load(path)
        t = lm.time_us("all-to-all", 16 << 20, 2, 1)
        assert 1000 < t < 10000  # host-staged PCIe: a few GB/s
