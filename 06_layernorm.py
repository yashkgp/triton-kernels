"""
Lesson 06: LayerNorm (forward)

Goal: per-row layernorm. for each row:
    mean = (1/N) sum x
    var  = (1/N) sum (x - mean)^2
    y    = (x - mean) / sqrt(var) * weight + bias

This matches torch.nn.LayerNorm with elementwise_affine=True. one
program per row, like softmax. row must fit in BLOCK_SIZE.
"""
import torch
import torch.nn.functional as F
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE


@triton.jit
def layernorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_row_stride, out_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_row = x_ptr + row * x_row_stride
    out_row = out_ptr + row * out_row_stride

    x = tl.load(x_row + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / n_cols
    centered = x - mean
    # mask the squared term so OOB lanes don't contribute
    sq = tl.where(mask, centered * centered, 0.0)
    var = tl.sum(sq, axis=0) / n_cols

    # eps under the sqrt — handles flat rows (var = 0) without NaN-ing.
    # rsqrt for one less op than 1/sqrt.
    inv_std = tl.rsqrt(var + eps)
    y = centered * inv_std

    w = tl.load(w_ptr + col_offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + col_offsets, mask=mask, other=0.0)
    y = y * w + b
    tl.store(out_row + col_offsets, y, mask=mask)


def layernorm_triton(x, weight, bias, eps=1e-5):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    layernorm_kernel[(n_rows,)](
        x, weight, bias, out,
        x.stride(0), out.stride(0),
        n_cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


def layernorm_torch(x, weight, bias, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), weight=weight, bias=bias, eps=eps)


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(5)
    n_rows, n_cols = 4, 256
    x = torch.randn(n_rows, n_cols)
    weight = torch.randn(n_cols)
    bias = torch.randn(n_cols)

    expected = layernorm_torch(x, weight, bias)
    print(f"[ref] row 0 mean (should be ~bias.mean()): {expected[0].mean().item():.4f}")
    print(f"[ref] row 0 std  (should be ~|weight|.mean()): {expected[0].std().item():.4f}")

    if TRITON_AVAILABLE:
        got = layernorm_triton(x, weight, bias)
        assert torch.allclose(got, expected, atol=1e-4)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
