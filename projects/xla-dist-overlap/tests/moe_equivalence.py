#!/usr/bin/env python3
"""Sharded MoE vs. the same model on one device (used by tests/test_model.py).

With capacity_factor = n_experts / top_k no token can be dropped, so the
2D-sharded program must compute the same function as the 1x1 one; any error in
dispatch/combine (all-to-all split/concat axes, all-gather/reduce-scatter
pairing) shows up as a large difference.

    python tests/moe_equivalence.py --platform cpu --mesh 2x4
"""
import argparse
import dataclasses
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="cpu")
    ap.add_argument("--mesh", default="2x4")
    args = ap.parse_args()
    if args.platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                                   + " --xla_force_host_platform_device_count=8").strip()
    import jax
    import numpy as np

    from models.moe_2d_shardy import PRESETS, build, make_mesh

    base = PRESETS["tiny"]
    cfg = dataclasses.replace(base, capacity_factor=base.n_experts / base.top_k)
    dp, tp = (int(v) for v in args.mesh.split("x"))
    out = {}
    for mode in ("fwd", "train"):
        f1, mk1, _ = build(cfg, make_mesh(1, 1), mode)
        fn, _, sh = build(cfg, make_mesh(dp, tp), mode)
        params, x, y = mk1()
        # the train step donates its params: never let the two programs share buffers
        p_n = jax.device_put(jax.tree.map(lambda a: a.copy(), params), sh["params"])
        x_n, y_n = jax.device_put(x, sh["act"]), jax.device_put(y, sh["act"])
        if mode == "fwd":
            ref = np.asarray(f1(params, x, y))
            got = np.asarray(fn(p_n, x_n, y_n))
            out["fwd_max_abs_err"] = float(np.max(np.abs(ref - got)))
            out["fwd_max_abs"] = float(np.max(np.abs(ref)))
        else:
            p1, l1 = f1(params, x, y)
            pn, ln = fn(p_n, x_n, y_n)
            out["loss_ref"], out["loss_sharded"] = float(l1), float(ln)
            w_ref = np.asarray(p1["layers"][0]["w1"])
            w_got = np.asarray(pn["layers"][0]["w1"])
            out["w1_after_step_max_abs_err"] = float(np.max(np.abs(w_ref - w_got)))
    out["devices"] = dp * tp
    out["platform"] = jax.devices()[0].platform
    print(json.dumps(out))


if __name__ == "__main__":
    main()
