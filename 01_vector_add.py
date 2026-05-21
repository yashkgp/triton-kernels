"""
Lesson 01: Vector addition

Goal: get the basic triton pattern working — program_id, BLOCK_SIZE,
      tl.arange, tl.load, tl.store. add two 1d tensors elementwise.

This is the hello-world. I'm going to try the obvious thing first.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK_SIZE = 1024


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # i'm testing with n_elements divisible by BLOCK_SIZE so the tail is
    # exact. no mask needed for that, right?
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    tl.store(out_ptr + offsets, x + y)


def vector_add_triton(x, y):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert x.is_contiguous() and y.is_contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


def vector_add_torch(x, y):
    return x + y


if __name__ == "__main__":
    torch.manual_seed(0)
    # multiple of BLOCK_SIZE on purpose for now
    n = 8192
    x = torch.randn(n)
    y = torch.randn(n)

    expected = vector_add_torch(x, y)
    print(f"[ref] first 4: {expected[:4].tolist()}")

    if TRITON_AVAILABLE:
        got = vector_add_triton(x, y)
        assert torch.allclose(got, expected, atol=1e-6)
        print("[triton] matches reference ✓")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
