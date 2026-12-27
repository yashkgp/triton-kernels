"""
Lesson 02: Fused add + ReLU

Goal: do x + y followed by ReLU in a single kernel — no intermediate
      tensor for the sum. shows the point of triton: fusion.

In pytorch this is `torch.relu(x + y)`. The win from fusing is one less
memory round-trip — without fusion you'd write the sum to a temporary
buffer, then read it back to apply relu.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE

BLOCK_SIZE = 1024


@triton.jit
def add_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    z = tl.maximum(x + y, 0.0)             # add first, THEN clamp
    tl.store(out_ptr + offsets, z, mask=mask)


def add_relu_triton(x, y):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    add_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


def add_relu_torch(x, y):
    return torch.relu(x + y)


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(1)
    n = 4096
    x = torch.randn(n)
    y = torch.randn(n)

    expected = add_relu_torch(x, y)
    print(f"[ref] first 4: {expected[:4].tolist()}")

    if TRITON_AVAILABLE:
        got = add_relu_triton(x, y)
        assert torch.allclose(got, expected, atol=1e-6)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
