"""
Lesson 08: Rotary Position Embeddings (RoPE)

Goal: apply rotary embeddings to a tensor of shape (seq_len, head_dim).
      RoPE rotates pairs of features by an angle that depends on the
      position — gives the model a sense of "where am I in the sequence"
      without an additive embedding.

Math (per position p, for a feature pair (a, b) with rotation angle θ):
    a' = a*cos(θ) - b*sin(θ)
    b' = a*sin(θ) + b*cos(θ)

The question is *which pairs*. Two conventions in the wild:
    1) interleaved: (x[0], x[1]), (x[2], x[3]), ...   (GPT-J style)
    2) halves:      (x[:d/2], x[d/2:])                (LLaMA / HF style)

These give DIFFERENT outputs from the same x. I want llama's convention
because that's what the hf reference uses.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE


def make_rope_tables(seq_len, head_dim, base=10000.0):
    """Precompute cos/sin tables of shape (seq_len, head_dim // 2)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half).float() / half))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, inv_freq)            # (seq_len, half)
    return torch.cos(freqs), torch.sin(freqs)


@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    x_row_stride, out_row_stride, ct_row_stride,
    head_dim,
    BLOCK_HALF: tl.constexpr,    # head_dim // 2, power of 2
):
    row = tl.program_id(axis=0)
    half_offs = tl.arange(0, BLOCK_HALF)
    half = head_dim // 2
    mask = half_offs < half

    # halves layout (llama / hf): pair x[i] with x[half + i]
    x_row = x_ptr + row * x_row_stride
    out_row = out_ptr + row * out_row_stride
    a = tl.load(x_row + half_offs, mask=mask)             # first half
    b = tl.load(x_row + half + half_offs, mask=mask)      # second half

    cos_v = tl.load(cos_ptr + row * ct_row_stride + half_offs, mask=mask)
    sin_v = tl.load(sin_ptr + row * ct_row_stride + half_offs, mask=mask)

    a_new = a * cos_v - b * sin_v
    b_new = a * sin_v + b * cos_v

    tl.store(out_row + half_offs, a_new, mask=mask)
    tl.store(out_row + half + half_offs, b_new, mask=mask)


def rope_triton(x, cos, sin):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    seq_len, head_dim = x.shape
    assert head_dim % 2 == 0
    BLOCK_HALF = triton.next_power_of_2(head_dim // 2)
    out = torch.empty_like(x)
    rope_kernel[(seq_len,)](
        x, cos, sin, out,
        x.stride(0), out.stride(0), cos.stride(0),
        head_dim, BLOCK_HALF=BLOCK_HALF,
    )
    return out


def rope_torch(x, cos, sin):
    """LLaMA / HF convention: split into halves, rotate as (first, second).
    See e.g. transformers.models.llama.modeling_llama.apply_rotary_pos_emb."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(7)
    seq_len, head_dim = 16, 64
    x = torch.randn(seq_len, head_dim)
    cos, sin = make_rope_tables(seq_len, head_dim)

    expected = rope_torch(x, cos, sin)
    print(f"[ref] pos=0 first 4: {expected[0, :4].tolist()}")
    print(f"[ref] pos=5 first 4: {expected[5, :4].tolist()}")

    if TRITON_AVAILABLE:
        got = rope_triton(x, cos, sin)
        assert torch.allclose(got, expected, atol=1e-5)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
