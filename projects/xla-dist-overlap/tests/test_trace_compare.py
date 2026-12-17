import gzip
import json

import pytest

from analyzer.trace_compare import Kernel, load_trace, measure, subtract, union


def _trace(tmp_path):
    """GPU0: compute 0-100, nccl 50-150 -> 50 us exposed.  GPU1: nccl 0-40 fully under compute 0-60."""
    meta = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "/device:GPU:0"}},
        {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "/device:GPU:1"}},
        {"ph": "M", "name": "process_name", "pid": 9, "args": {"name": "/host:CPU"}},
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 7, "args": {"name": "Stream #7(Compute)"}},
    ]
    ev = [
        {"ph": "X", "pid": 1, "tid": 7, "ts": 0, "dur": 100, "name": "gemm_fusion_dot_1",
         "args": {"hlo_op": "gemm_fusion_dot.1"}},
        {"ph": "X", "pid": 1, "tid": 8, "ts": 50, "dur": 100,
         "name": "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)", "args": {"hlo_op": "all_to_all.3"}},
        {"ph": "X", "pid": 2, "tid": 7, "ts": 0, "dur": 60, "name": "gemm_fusion_dot_1",
         "args": {"hlo_op": "gemm_fusion_dot.1"}},
        {"ph": "X", "pid": 2, "tid": 8, "ts": 0, "dur": 40,
         "name": "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)", "args": {"hlo_op": "all_to_all.3"}},
        {"ph": "X", "pid": 9, "tid": 1, "ts": 0, "dur": 1000, "name": "host work", "args": {}},
    ]
    p = tmp_path / "perfetto_trace.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": meta + ev}, f)
    return str(p)


def test_interval_helpers():
    assert union([(0, 5), (3, 8), (10, 12)]) == [[0, 8], [10, 12]]
    assert subtract([[0, 10]], [[2, 3], [5, 7]]) == [[0, 2], [3, 5], [7, 10]]
    assert subtract([[0, 10]], [[-5, 20]]) == []


def test_measure_exposed_and_overlap(tmp_path):
    ks = load_trace(_trace(tmp_path))
    assert len(ks) == 4  # host events are ignored
    m = measure(ks, steps=1)
    g0, g1 = m["devices"]["/device:GPU:0"], m["devices"]["/device:GPU:1"]
    assert g0["comm_busy_us"] == 100 and g0["exposed_comm_us"] == 50
    assert g0["overlap_ratio"] == pytest.approx(0.5)
    assert g1["exposed_comm_us"] == 0
    c = m["collectives"]["all_to_all.3"]
    assert c["dur_us_min"] == 40 and c["dur_us_max"] == 100
    assert m["mean"]["exposed_comm_us"] == 25


def test_nsys_csv(tmp_path):
    p = tmp_path / "gputrace.csv"
    p.write_text(
        "Generating SQLite file...\n"
        "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),"
        "Bytes (MB),Throughput (MBps),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name\n"
        "1000,100000,1,1,1,1,1,1,1,32,0,0,,,,,NVIDIA GeForce RTX 3090 (0),1,,7,gemm\n"
        "51000,100000,2,1,1,1,1,1,1,32,0,0,,,,,NVIDIA GeForce RTX 3090 (0),1,,8,ncclDevKernel_AllGather\n")
    ks = load_trace(str(p))
    assert [k.name for k in ks] == ["gemm", "ncclDevKernel_AllGather"]
    m = measure(ks, steps=1)
    d = next(iter(m["devices"].values()))
    assert d["exposed_comm_us"] == pytest.approx(50.0)
