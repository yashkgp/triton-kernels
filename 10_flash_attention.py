"""
Lesson 10: Flash Attention (forward, single-head, optional causal mask)

Goal: compute attention output O = softmax(Q @ K^T / sqrt(d)) @ V
      without ever materializing the full N x N attention matrix.

The trick (online softmax + tiling): process Q in row-blocks of size
BLOCK_M. For each Q block, iterate over K/V in column-blocks of size
BLOCK_N. Maintain running stats:

    m_i  : running per-row max of the logits so far     (BLOCK_M,)
    l_i  : running per-row sum of exp(logits - m_i)     (BLOCK_M,)
    acc  : running per-row weighted sum of V            (BLOCK_M, d)

When a new K/V block arrives with logits S, we update m_i to the new
max. That means everything we've already accumulated under the old m_i
is now off by a factor of exp(m_old - m_new) — we have to rescale acc
and l_i by that factor. Then we add the new block's contribution.

At the end: O = acc / l_i.

Shapes for this lesson: Q, K, V are (seq_len, head_dim). Single head,
no batch. With causal=True, row i can only attend to keys 0 through i.

References: Dao et al., "FlashAttention" (2022). Triton's official
attention tutorial is the gold-standard implementation; this is a
stripped-down version for learning.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE


@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qm, stride_qd,
    stride_kn, stride_kd,
    stride_vn, stride_vd,
    stride_om, stride_od,
    N, D,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HEAD: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HEAD)
    offs_n = tl.arange(0, BLOCK_N)

    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < N
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    # running stats
    #   m_i starts at -inf so the very first iteration's rescale factor
    #   alpha = exp(-inf - m_new) = 0 — which is exactly what we want, since
    #   there are no prior contributions to keep.
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D_HEAD], dtype=tl.float32)

    # iterate over K/V blocks
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + offs_n
        n_mask = n_offs < N

        k_ptrs = K_ptr + n_offs[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + n_offs[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

        # S = Q @ K^T  -> (BLOCK_M, BLOCK_N)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        # Mask before the row max so future keys cannot affect either
        # the softmax denominator or the rescaling of earlier tiles.
        valid = n_mask[None, :]
        if CAUSAL:
            valid = valid & (n_offs[None, :] <= offs_m[:, None])
        s = tl.where(valid, s, -float("inf"))

        # update running max + rescale factor for the old stats
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)          # how much to shrink the old contributions

        # local softmax numerators against the new max
        p = tl.exp(s - m_new[:, None])
        p_sum = tl.sum(p, axis=1)

        # rescale running stats, THEN add the new block's contribution
        l_i = alpha * l_i + p_sum
        acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new

    # normalize
    out = acc / l_i[:, None]
    o_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out, mask=q_mask)


def flash_attn_triton(q, k, v, block_m=32, block_n=32, *, causal=False):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    N, D = q.shape
    out = torch.empty_like(q)
    sm_scale = 1.0 / (D ** 0.5)
    grid = (triton.cdiv(N, block_m),)
    flash_attn_fwd_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        N, D, sm_scale,
        BLOCK_M=block_m, BLOCK_N=block_n, D_HEAD=D, CAUSAL=causal,
    )
    return out


def flash_attn_torch(q, k, v, *, causal=False):
    """Reference: the materialized-matrix way, exactly what flash avoids."""
    sm_scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = (q @ k.transpose(-2, -1)) * sm_scale
    if causal:
        future = torch.ones_like(scores, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, -float("inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(9)
    N, D = 64, 32          # small so the reference fits comfortably
    q = torch.randn(N, D)
    k = torch.randn(N, D)
    v = torch.randn(N, D)

    expected = flash_attn_torch(q, k, v)
    print(f"[ref] O[0, :4] = {expected[0, :4].tolist()}")
    print(f"[ref] O.norm() = {expected.norm().item():.4f}")

    if TRITON_AVAILABLE:
        got = flash_attn_triton(q, k, v)
        assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
