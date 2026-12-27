"""
Lesson 07: RMSNorm (LLaMA-style)

Goal: per-row root-mean-square normalization. used by llama and a bunch
      of other modern llms instead of layernorm — cheaper (no mean) and
      empirically about as good.

Math (no bias, no mean subtraction):
    rms(x) = sqrt( (1/N) sum x_i^2 + eps )
    y      = (x / rms(x)) * weight

This is mostly layernorm-without-the-mean-step. I'll adapt my
layernorm kernel.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE


@triton.jit
def rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr,
    x_row_stride, out_row_stride,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_row = x_ptr + row * x_row_stride
    out_row = out_ptr + row * out_row_stride
    x = tl.load(x_row + col_offsets, mask=mask, other=0.0)

    # no mean subtraction — that's the whole point. just E[x^2].
    sq = tl.where(mask, x * x, 0.0)
    msq = tl.sum(sq, axis=0) / n_cols
    inv_rms = tl.rsqrt(msq + eps)
    y = x * inv_rms

    w = tl.load(w_ptr + col_offsets, mask=mask, other=0.0)
    tl.store(out_row + col_offsets, y * w, mask=mask)


def rmsnorm_triton(x, weight, eps=1e-6):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    rmsnorm_kernel[(n_rows,)](
        x, weight, out,
        x.stride(0), out.stride(0),
        n_cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


def rmsnorm_torch(x, weight, eps=1e-6):
    # llama RMSNorm reference implementation
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(6)
    n_rows, n_cols = 4, 512
    x = torch.randn(n_rows, n_cols)
    weight = torch.randn(n_cols)

    expected = rmsnorm_torch(x, weight)
    print(f"[ref] row 0 first 4: {expected[0, :4].tolist()}")

    if TRITON_AVAILABLE:
        got = rmsnorm_triton(x, weight)
        assert torch.allclose(got, expected, atol=1e-4)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
