"""One Qwen3-30B-A3B MoE layer (prefill, T=512) through torchax + jax.lax.ragged_dot.

This is the script whose XLA dump (module_0025...before_optimizations.txt) is
hlo_cases/ragged_dot/full.hlo. Environment used: torch 2.8.0+cpu, torchax 0.0.13,
jax/jaxlib 0.10.2 with the cuda13 plugin, XLA_PYTHON_CLIENT_PREALLOCATE=false.
Adding these 7 lines shifts the line numbers in full.hlo's stack frames by 7.
"""
import time
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
import torchax
from torchax.interop import call_jax, jax_jit


def pack_hf_qwen3_moe_weights(hf_moe_block):
    """For a real HuggingFace Qwen3MoeSparseMoeBlock: stack and pre-transpose the weights offline into the ragged_dot layout."""
    experts = hf_moe_block.experts
    w_router = hf_moe_block.gate.weight.detach().t().contiguous()  # [H, E]
    w_gate_up = torch.stack(
        [
            torch.cat([e.gate_proj.weight.detach(), e.up_proj.weight.detach()], dim=0)
            .t()
            .contiguous()
            for e in experts
        ],
        dim=0,
    )  # [E, H, 2*I]
    w_down = torch.stack(
        [e.down_proj.weight.detach().t().contiguous() for e in experts],
        dim=0,
    )  # [E, I, H]
    return w_router, w_gate_up, w_down


def qwen3_moe_prefill_eager_oracle(x, w_router, w_gate_up, w_down, K=8):
    """CPU FP32 per-expert reference (checks the numerics of the ragged_dot version)."""
    x_f = x.float()
    w_r = w_router.float()
    w_gu = w_gate_up.float()
    w_d = w_down.float()

    T, H = x_f.shape
    E = w_r.shape[1]
    probs = F.softmax(x_f @ w_r, dim=-1)
    topk_w, topk_idx = torch.topk(probs, K, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    out = torch.zeros((T, H), dtype=torch.float32)
    for e in range(E):
        token_ids, slot_ids = torch.where(topk_idx == e)
        if token_ids.numel() == 0:
            continue
        xe = x_f[token_ids]                                # [m_e, H]
        gu = xe @ w_gu[e]                                  # [m_e, 2*I]
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u                                # [m_e, I]
        ye = act @ w_d[e]                                  # [m_e, H]
        out.index_add_(0, token_ids, ye * topk_w[token_ids, slot_ids].unsqueeze(-1))
    return out


def make_qwen3_moe_prefill_fn(E: int, K: int):
    def qwen3_moe_prefill(x, w_router, w_gate_up, w_down):
        T, H = x.shape

        # 1. Router + FP32 softmax + top-k renormalization (Qwen3 norm_topk_prob semantics)
        logits = x @ w_router                                              # [T, E]
        probs = F.softmax(logits.to(torch.float32), dim=-1)
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)                    # [T, K]
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

        # 2. Group rows by expert id with argsort (static bound M = T * K)
        flat_idx = topk_idx.reshape(-1)                                    # [M]
        perm = torch.argsort(flat_idx)                                     # [M]
        token_idx = torch.div(perm, K, rounding_mode="floor")              # [M]
        sorted_x = x.index_select(0, token_idx)                            # [M, H]

        # 3. group_sizes of static length [E], then XLA's native ragged_dot (mode 1)
        group_sizes = call_jax(
            lambda idx: jnp.bincount(idx, length=E).astype(jnp.int32),
            flat_idx,
        )                                                                  # [E]
        gate_up = call_jax(
            jax.lax.ragged_dot, sorted_x, w_gate_up, group_sizes
        )                                                                  # [M, 2*I]

        # 4. SwiGLU + the second ragged_dot (down projection)
        gate, up = gate_up.chunk(2, dim=-1)
        act = F.silu(gate) * up                                            # [M, I]
        down = call_jax(
            jax.lax.ragged_dot, act, w_down, group_sizes
        )                                                                  # [M, H]

        # 5. Inverse permutation in O(M), restore token order, deterministic weighted sum
        inv_perm = call_jax(
            lambda p: jnp.zeros_like(p).at[p].set(jnp.arange(p.shape[0], dtype=p.dtype)),
            perm,
        )                                                                  # [M]
        unsorted = down.index_select(0, inv_perm).view(T, K, H)            # [T, K, H]
        return (unsorted * topk_w.unsqueeze(-1)).sum(dim=1)                # [T, H]

    return qwen3_moe_prefill


def main():
    # One Qwen3-30B-A3B MoE layer (prefill bucket T=512, M = T * K = 4096)
    T, H, I, E, K = 512, 2048, 768, 128, 8
    print("JAX devices:", jax.devices())

    torch.manual_seed(0)
    x_cpu = (torch.randn(T, H) * 0.5).to(torch.bfloat16)
    w_router_cpu = (torch.randn(H, E) * 0.02).to(torch.bfloat16)
    w_gate_up_cpu = (torch.randn(E, H, 2 * I) * 0.02).to(torch.bfloat16)
    w_down_cpu = (torch.randn(E, I, H) * 0.02).to(torch.bfloat16)

    # Reference result on the CPU first
    y_ref = qwen3_moe_prefill_eager_oracle(
        x_cpu, w_router_cpu, w_gate_up_cpu, w_down_cpu, K=K
    )

    env = torchax.default_env()
    with env:
        x = x_cpu.to("jax")
        w_router = w_router_cpu.to("jax")
        w_gate_up = w_gate_up_cpu.to("jax")
        w_down = w_down_cpu.to("jax")

        fn = jax_jit(make_qwen3_moe_prefill_fn(E=E, K=K))

        # Step 1: first call compiles (and dumps HLO/LLVM/PTX when --xla_dump_to is set)
        t0 = time.perf_counter()
        y = fn(x, w_router, w_gate_up, w_down)
        y_jax = y.jax() if hasattr(y, "jax") else y._elem
        jax.block_until_ready(y_jax)
        t1 = time.perf_counter()

        # Step 2: second call hits the compilation cache (no recompilation)
        t2 = time.perf_counter()
        y2 = fn(x, w_router, w_gate_up, w_down)
        y2_jax = y2.jax() if hasattr(y2, "jax") else y2._elem
        jax.block_until_ready(y2_jax)
        t3 = time.perf_counter()

        print(f"Output: {y.shape} {y.dtype} {y.device}")
        print(f"Step 1 (compile + run): {(t1 - t0) * 1e3:.2f} ms")
        print(f"Step 2 (cached run):    {(t3 - t2) * 1e3:.2f} ms")

    # Compare with the oracle (through fp32 to avoid ml_dtypes.bfloat16 / from_numpy issues)
    y_out = torch.from_numpy(np.array(jax.device_get(y_jax).astype(jnp.float32)))
    max_abs = (y_out - y_ref).abs().max().item()
    cos_sim = F.cosine_similarity(y_out.flatten(), y_ref.flatten(), dim=0).item()
    print(f"Oracle check -> max_abs_err={max_abs:.5f}, cosine_sim={cos_sim:.6f}")


if __name__ == "__main__":
    main()
