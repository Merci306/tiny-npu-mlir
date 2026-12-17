import json
import math

import pytest

from analyzer.cost_model import DeviceModel, LinkModel
from analyzer.hlo_parser import parse_instruction, parse_module
from analyzer.parse_hlo_overlap import Analyzer, analyze_text, format_report, main, parse_groups
from conftest import DATA, read_data

# Simple, hand-checkable models: comm t = 10 us + wire_bytes / (1 GB/s);
# compute t = max(flops / 100 TFLOP/s, bytes / 1 TB/s) + 1 us.
LINK = LinkModel(name="test", table={}, alpha_us=10.0, busbw_GBps=1.0)
DEV = DeviceModel(name="test", matmul_tflops={"bf16": 100.0, "f32": 100.0}, mem_GBps=1000.0, launch_us=1.0)


def _by_name(res):
    return {c["name"]: c for c in res["collectives"]}


def test_handwritten_payloads_groups_and_windows():
    res = analyze_text(read_data("handwritten_overlap.hlo"), DEV, LINK)
    c = _by_name(res)
    ag, a2a, ar = c["ag-start"], c["a2a-start"], c["ar"]
    # iota [2,2]<=[4] -> groups {0,1},{2,3}
    assert (ag["kind"], ag["mode"], ag["n"], ag["stride"]) == ("all-gather", "async", 2, 1)
    assert ag["payload_bytes"] == 2 * 4 * 1024 * 2  # gathered output
    # mesh['dp'=2,'tp'=2] {'dp'} -> n=2, stride = |tp| = 2; generic async-start
    assert (a2a["kind"], a2a["mode"], a2a["n"], a2a["stride"]) == ("all-to-all", "async", 2, 2)
    assert a2a["wrapped_name"] == "all-to-all.7"
    assert a2a["done_name"] == "a2a-done"
    # explicit groups {{0,2},{1,3}}
    assert (ar["kind"], ar["mode"], ar["n"], ar["stride"]) == ("all-reduce", "sync", 2, 2)
    assert ar["payload_bytes"] == 1024
    # the gemm (2*1024^3 FLOP) is the only op between ag-start and ag-done
    assert ag["window_ops"] == 1 and ag["window_flops"] == pytest.approx(2 * 1024 ** 3)
    assert a2a["window_ops"] == 0


def test_handwritten_timeline_numbers():
    res = analyze_text(read_data("handwritten_overlap.hlo"), DEV, LINK)
    c = _by_name(res)
    t_ag = 10 + (16384 / 2) / 1e3
    t_a2a = 10 + (8192 / 2) / 1e3
    t_ar = 10 + 1024 / 1e3
    t_gemm = 2 * 1024 ** 3 / 100e12 * 1e6 + 1
    assert c["ag-start"]["comm_us"] == pytest.approx(t_ag)
    assert c["ag-start"]["exposed_us"] == pytest.approx(0.0)  # gemm (22.5 us) hides 18.2 us
    assert c["a2a-start"]["exposed_us"] == pytest.approx(t_a2a)  # nothing scheduled in between
    assert c["ar"]["exposed_us"] == pytest.approx(t_ar)  # synchronous
    s = res["summary"]
    assert s["comm_us"] == pytest.approx(t_ag + t_a2a + t_ar)
    assert s["exposed_comm_us"] == pytest.approx(t_a2a + t_ar)
    assert s["overlap_ratio"] == pytest.approx(1 - (t_a2a + t_ar) / (t_ag + t_a2a + t_ar))
    t_copy = 2 * 16384 / 1e12 * 1e6 + 1
    assert s["makespan_us"] == pytest.approx(t_gemm + t_a2a + t_ar + t_copy)
    # independent compute of the all-to-all: the gemm and the copy
    assert c["a2a-start"]["independent_compute_us"] == pytest.approx(t_gemm + t_copy)
    assert "empty window" in c["a2a-start"]["reason"]
    worst = sorted(res["collectives"], key=lambda r: -r["exposed_us"])
    assert worst[0]["name"] == "a2a-start"


def test_xla_tshirt_mode():
    res = analyze_text(read_data("handwritten_overlap.hlo"), DEV, LINK, xla_approx=True)
    c = _by_name(res)
    # T-shirt sizes: every async pair 5000 'us'; a kCustom (gemm) fusion costs 1
    assert c["ag-start"]["comm_us"] == 5000
    assert c["ag-start"]["exposed_us"] == pytest.approx(4999)
    assert c["a2a-start"]["exposed_us"] == pytest.approx(5000)


def test_group_formats():
    mod = parse_module("HloModule m, num_partitions=8\n\nENTRY %e (p: f32[8]) -> f32[8] {\n"
                       "  ROOT %p = f32[8]{0} parameter(0)\n}\n")

    def g(attr):
        ins = parse_instruction(f"%x = f32[8]{{0}} all-reduce(%p), {attr}, to_apply=%add")
        return parse_groups(ins, mod)

    assert g("replica_groups=[2,4]<=[8]") == (4, 1)
    assert g("replica_groups=[4,2]<=[2,4]T(1,0)") == (2, 4)
    assert g("replica_groups={{0,4},{1,5},{2,6},{3,7}}") == (2, 4)
    assert g("replica_groups={}") == (8, 1)
    assert g("replica_groups=mesh['dp'=2,'tp'=4] {'tp'}") == (4, 1)
    assert g("replica_groups=mesh['axis_0'=2,'axis_1'=4] {'axis_0'}") == (2, 4)
    assert g("replica_groups=mesh['dp'=2,'tp'=4] {'dp','tp'}") == (8, 1)


def test_cli_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    main([f"{DATA}/handwritten_overlap.hlo", "--top", "2", "--json", str(out)])
    text = capsys.readouterr().out
    assert "top-2 unhidden collectives" in text and "theoretical overlap ratio" in text
    res = json.loads(out.read_text())
    assert res["summary"]["collectives"] == 3


def test_real_cpu_export_is_all_synchronous():
    """8 fake CPU devices, mesh 2x4, tiny preset (models/dump_spmd_hlo.sh)."""
    res = analyze_text(read_data("cpu_tiny_2x4_after_optimizations.hlo.gz"), DEV, LINK)
    s = res["summary"]
    assert s["is_scheduled"] and s["num_partitions"] == 8
    kinds = s["by_kind"]
    assert kinds["all-to-all"]["count"] == 12  # as exported by XLA:CPU for 2 layers, fwd + bwd
    assert {k: v["async_count"] for k, v in kinds.items()} == {k: 0 for k in kinds}
    assert s["overlap_ratio"] == pytest.approx(0.0)
    # the CPU backend runs bf16/f32 all-reduces; every collective has a payload
    assert all(c["payload_bytes"] > 0 for c in res["collectives"])


def test_real_gpu_export_with_lhs():
    """RTX 3090 x2, mesh 2x1 (EP=2), gpu preset, LHS on (experiments/sweep_lhs.py)."""
    res = analyze_text(read_data("gpu_2x1_lhs_after_optimizations.hlo.gz"), DEV, LINK)
    s = res["summary"]
    assert s["num_partitions"] == 2
    a2a = [c for c in res["collectives"] if c["kind"] == "all-to-all"]
    assert len(a2a) == 8
    # dispatch buffer [E=8, C=2560, d=1024] bf16 = 40 MiB per device
    assert all(c["payload_bytes"] == 40 * 2 ** 20 for c in a2a)
    pairs = [c for c in res["collectives"] if c["mode"] == "async"]
    assert len(pairs) >= 8
    assert all(c["done_index"] > c["start_index"] for c in pairs)
    assert any(c["window_flops"] > 1e11 for c in pairs)  # some pairs hide big expert GEMMs
    assert format_report(res).count("\n") > 10
