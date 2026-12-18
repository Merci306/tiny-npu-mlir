"""Generate the HLO modules used by the ragged-dot experiments.

  corr.hlo        full.hlo with its four parameters replaced by in-graph philox
                  draws, so the module has no parameters and --print_literals
                  prints only the output (Triton vs dense comparison)
  rd_<case>.hlo   the gate/up ragged dot alone, with constant group_sizes

full.hlo is the module JAX hands to XLA for one Qwen3-30B-A3B MoE layer
(T=512, K=8, E=128; produced by qwen3_moe_prefill_torchax.py with
--xla_dump_to, file module_0025.jit_call_torch.before_optimizations.txt).
Prints the number of (M-tile, expert) visits block_m=32 makes per N-tile.
"""
import json, os, random, re, sys

SRC = os.environ.get("QWEN3_HLO", "full.hlo")
E, T, K, H, I = 128, 512, 8, 2048, 768
M = T * K


def gen_param(name, shape, key, scale):
    dims = ",".join(map(str, shape))
    lay = "{" + ",".join(map(str, reversed(range(len(shape))))) + "}"
    u = f"u32[{dims}]{lay}"
    f = f"f32[{dims}]{lay}"
    return f"""
  %{name}_key = u64[2]{{0}} constant({{{key}, 0}})
  %{name}_rng = (u64[2]{{0}}, {u}) rng-bit-generator(%{name}_key), algorithm=rng_philox
  %{name}_bits = {u} get-tuple-element(%{name}_rng), index=1
  %{name}_c9 = u32[] constant(9)
  %{name}_c9b = {u} broadcast(%{name}_c9), dimensions={{}}
  %{name}_sh = {u} shift-right-logical(%{name}_bits, %{name}_c9b)
  %{name}_one = u32[] constant(1065353216)
  %{name}_oneb = {u} broadcast(%{name}_one), dimensions={{}}
  %{name}_or = {u} or(%{name}_sh, %{name}_oneb)
  %{name}_f = {f} bitcast-convert(%{name}_or)
  %{name}_h = f32[] constant(1.5)
  %{name}_hb = {f} broadcast(%{name}_h), dimensions={{}}
  %{name}_c = {f} subtract(%{name}_f, %{name}_hb)
  %{name}_s = f32[] constant({scale})
  %{name}_sb = {f} broadcast(%{name}_s), dimensions={{}}
  %{name}_m = {f} multiply(%{name}_c, %{name}_sb)
  %{name} = bf16[{dims}]{lay} convert(%{name}_m)"""


def make_corr():
    txt = open(SRC).read()
    lines = txt.split("\n")
    assert lines[0].startswith("HloModule")
    lines[0] = "HloModule corr"
    body = "\n".join(lines[1:])
    m = re.search(r"ENTRY (%\S+) ", body)
    entry = m.group(1)
    body = body.replace("ENTRY " + entry, entry, 1)
    gen = "".join([
        gen_param("p0", [T, H], 11, 1.7),
        gen_param("p1", [H, E], 12, 0.07),
        gen_param("p2", [E, H, 2 * I], 13, 0.07),
        gen_param("p3", [E, I, H], 14, 0.07),
    ])
    new_entry = f"""
ENTRY %gen_main () -> bf16[{T},{H}] {{{gen}
  ROOT %out = bf16[{T},{H}]{{1,0}} call(%p0, %p1, %p2, %p3), to_apply={entry}
}}
"""
    open("corr.hlo", "w").write(lines[0] + "\n" + body + "\n" + new_entry)


def make_rd(name, gs, n=2 * I, k=H):
    assert sum(gs) == M and len(gs) == E, (name, sum(gs), len(gs))
    c = ", ".join(map(str, gs))
    open(f"rd_{name}.hlo", "w").write(f"""HloModule rd_{name}

ENTRY %main (lhs: bf16[{M},{k}], rhs: bf16[{E},{k},{n}]) -> bf16[{M},{n}] {{
  %lhs = bf16[{M},{k}]{{1,0}} parameter(0)
  %rhs = bf16[{E},{k},{n}]{{2,1,0}} parameter(1)
  %gs = s32[{E}]{{0}} constant({{{c}}})
  ROOT %rd = bf16[{M},{n}]{{1,0}} ragged-dot(%lhs, %rhs, %gs), lhs_contracting_dims={{1}}, rhs_contracting_dims={{1}}, lhs_ragged_dims={{0}}, rhs_group_dims={{0}}
}}
""")
    return gs


def visits(gs, bm=32):
    """(M-tile, expert) pairs = K loops the kernel runs per N-tile (each one streams that expert's weights)."""
    v, s = 0, 0
    for g in gs:
        if g > 0:
            v += (s + g - 1) // bm - s // bm + 1
        s += g
    return v


def padded_tiles(gs, bm=32):
    return sum((g + bm - 1) // bm for g in gs)


cases = {}
cases["aligned"] = [32] * E
cases["shift16"] = [16] + [32] * (E - 2) + [48]
random.seed(0)
cnt = [0] * E
for _ in range(T):
    for e in random.sample(range(E), K):
        cnt[e] += 1
cases["uniform_rand"] = cnt
# Skewed routing: Zipf-like popular experts.
random.seed(1)
w = [1.0 / (i + 1) ** 0.8 for i in range(E)]
random.shuffle(w)
cnt = [0] * E
for _ in range(T):
    chosen = set()
    while len(chosen) < K:
        chosen.add(random.choices(range(E), weights=w)[0])
    for e in chosen:
        cnt[e] += 1
cases["zipf"] = cnt

if __name__ == "__main__":
    make_corr()
    info = {}
    for k, gs in cases.items():
        make_rd(k, gs)
        info[k] = dict(visits=visits(gs), padded_tiles=padded_tiles(gs),
                       empty=sum(1 for g in gs if g == 0), max=max(gs), min=min(gs))
    print(json.dumps(info, indent=1))
