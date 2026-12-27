"""
Lesson 03: Sum reduction

Goal: reduce a 1d tensor to a single scalar. introduces tl.sum and the
      cross-block accumulation problem — when there are multiple program
      instances, each contributes a partial sum, and they all need to
      end up in the same scalar output.

This is also my first kernel with a single-element output. interesting.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE

BLOCK_SIZE = 1024


@triton.jit
def sum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    partial = tl.sum(x, axis=0)
    # atomic add so all programs contribute. caller has to zero the
    # output buffer first.
    tl.atomic_add(out_ptr, partial)


def sum_triton(x):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    out = torch.zeros(1, device=x.device, dtype=x.dtype)   # MUST be zeroed
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    sum_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out[0]


def sum_torch(x):
    return x.sum()


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(2)
    n = 10_000
    x = torch.randn(n)

    expected = sum_torch(x)
    print(f"[ref] sum = {expected.item():.4f}")

    if TRITON_AVAILABLE:
        got = sum_triton(x)
        # generous tolerance — fp32 add isn't associative
        assert torch.allclose(got, expected, atol=1e-3)
        print(f"[triton] sum = {got.item():.4f}  ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
