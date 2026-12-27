"""
Lesson 01: Vector addition

Goal: get the basic triton pattern working — program_id, BLOCK_SIZE,
      tl.arange, tl.load, tl.store. add two 1d tensors elementwise.

What I bumped into: the tail block. when n_elements isn't a multiple
of BLOCK_SIZE, the last program reads past the end of the tensor. fix
is a mask on both load and store.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE

BLOCK_SIZE = 1024


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements           # tail lanes get masked off
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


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
    torch.set_default_device(DEVICE)
    torch.manual_seed(0)
    # picked a size that's deliberately not a multiple of BLOCK_SIZE,
    # so the mask actually gets exercised
    n = 8765
    x = torch.randn(n)
    y = torch.randn(n)

    expected = vector_add_torch(x, y)
    print(f"[ref] first 4: {expected[:4].tolist()}")

    if TRITON_AVAILABLE:
        got = vector_add_triton(x, y)
        assert torch.allclose(got, expected, atol=1e-6)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
