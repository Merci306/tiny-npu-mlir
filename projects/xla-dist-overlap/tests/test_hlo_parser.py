from analyzer.hlo_parser import (parse_instruction, parse_module, parse_shape, sanitize_hlo_text,
                                 split_top_level)
from conftest import read_data


def test_array_and_tuple_shapes():
    s = parse_shape("bf16[4,1024]{1,0}")
    assert s.dtype == "bf16" and s.dims == (4, 1024) and s.bytes() == 8192
    t = parse_shape("((bf16[4,2]{1,0}), f32[3]{0}, /*index=2*/s32[])")
    assert t.is_tuple and len(t.tuple_shapes) == 3
    assert t.bytes() == 4 * 2 * 2 + 3 * 4 + 4
    assert parse_shape("f32[]").elements() == 1
    assert parse_shape("bf16[8,128]{1,0:T(8,128)(2,1)}").dims == (8, 128)


def test_split_top_level_respects_brackets_and_strings():
    parts = split_top_level('a={1,2}, b="x,y", c=mesh[\'dp\'=2,\'tp\'=4] {\'dp\'}, d=f(1,2)')
    assert parts == ['a={1,2}', 'b="x,y"', "c=mesh['dp'=2,'tp'=4] {'dp'}", "d=f(1,2)"]


def test_instruction_with_tuple_output_reference():
    ins = parse_instruction('%s = ((bf16[8,4]{1,0}), bf16[8,4]{1,0}) async-start(%custom-call.9#0), '
                            'calls=%async_computation.1, backend_config={"a":{"is_sync":false}}')
    assert ins.opcode == "async-start"
    assert ins.operands == ["custom-call.9#0"]
    assert ins.called() == ["async_computation.1"]
    assert ins.backend_config() == {"a": {"is_sync": False}}


def test_module_structure_handwritten():
    mod = parse_module(read_data("handwritten_overlap.hlo"))
    assert mod.is_scheduled and mod.num_partitions == 4
    assert mod.entry == "main"
    entry = mod.entry_computation()
    assert [i.name for i in entry.instrs][:4] == ["p0", "p1", "p2", "p3"]
    assert entry.root.name == "t"
    assert set(mod.computations) == {"add", "wrapped_a2a", "fused_dot", "main"}


def test_sanitize_removes_paths_and_metadata():
    raw = ("HloModule m, is_scheduled=true\n\nFileNames\n1 \"/srv/builder/secret/model.py\"\n\n"
           "StackFrames\n1 {file_location_id=1 parent_frame_id=1}\n\n"
           "ENTRY %main (p: f32[2]) -> f32[2] {\n"
           "  ROOT %p = f32[2]{0} parameter(0), metadata={op_name=\"x\" source_file=\"/srv/builder/a.py\" "
           "source_line=3 stack_frame_id=1}\n}\n")
    clean = sanitize_hlo_text(raw)
    assert "/srv/builder" not in clean and "metadata" not in clean and "FileNames" not in clean
    assert "ROOT %p = f32[2]{0} parameter(0)" in clean
    mlir = 'func.func @main() loc("/srv/builder/a.py":3:1)\n#loc1 = loc("/srv/builder/b.py":1:2)\n'
    assert "/srv/builder" not in sanitize_hlo_text(mlir)
