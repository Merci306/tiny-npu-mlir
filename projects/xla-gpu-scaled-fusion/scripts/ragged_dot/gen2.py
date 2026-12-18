"""Round-2 modules: the down-projection ragged dot, and gs.hlo.

gs.hlo keeps only the x / w_router parameters of full.hlo and returns the
group sizes, to see the routing that run_hlo_module's fake inputs produce.
"""
import re
from gen import make_rd, cases, SRC

# Ragged dot with the down-projection shape: [4096, 768] x [128, 768, 2048].
for k in ["aligned", "uniform_rand"]:
    make_rd("down_" + k, cases[k], n=2048, k=768)

txt = open(SRC).read()
lines = txt.split("\n")
lines[0] = "HloModule gs"
i = next(j for j, l in enumerate(lines) if l.startswith("ENTRY"))
head, ent = lines[1:i], lines[i:]
ent[0] = "ENTRY %main.23 (args_0_.1: bf16[512,2048], args_1_.1: bf16[2048,128]) -> s32[128] {"
out = [ent[0]]
for l in ent[1:]:
    if "%args_2_.1 =" in l or "%args_3_.1 =" in l:
        continue
    if "%scatter-add.5 =" in l:
        out.append(l.replace("%scatter-add.5 =", "ROOT %scatter-add.5 =", 1))
        out.append("}")
        break
    out.append(l)
open("gs.hlo", "w").write("\n".join([lines[0]] + head + out) + "\n")
