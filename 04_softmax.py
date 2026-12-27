"""
Lesson 04: Row-wise softmax

Goal: softmax over the last dim of a 2d tensor (rows). one program per
      row. for now I'm assuming the row fits in BLOCK_SIZE — no row
      tiling yet. that's a follow-up.

Math: softmax(x_i) = exp(x_i) / sum_j exp(x_j)
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE


@triton.jit
def softmax_kernel(
    x_ptr, out_ptr,
    x_row_stride, out_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_row_ptr = x_ptr + row * x_row_stride
    out_row_ptr = out_ptr + row * out_row_stride

    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=-float("inf"))
    # subtract the row-max for numerical stability. exp(0) = 1, anything
    # less is in (0, 1] — no chance of overflowing fp32.
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    numerator = tl.exp(x_shifted)
    denominator = tl.sum(numerator, axis=0)
    softmax_out = numerator / denominator
    tl.store(out_row_ptr + col_offsets, softmax_out, mask=mask)


def softmax_triton(x):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert x.dim() == 2
    n_rows, n_cols = x.shape
    # pick a BLOCK_SIZE big enough to hold a whole row
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        x, out, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


def softmax_torch(x):
    return torch.softmax(x, dim=-1)


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(3)
    # deliberately large logits so the unstable version would overflow
    x = torch.randn(8, 256) * 10

    expected = softmax_torch(x)
    print(f"[ref] first row sum (should be 1.0): {expected[0].sum().item():.4f}")
    print(f"[ref] max prob in row 0: {expected[0].max().item():.4f}")

    if TRITON_AVAILABLE:
        got = softmax_triton(x)
        assert torch.allclose(got, expected, atol=1e-5)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
