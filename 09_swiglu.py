"""
Lesson 09: SwiGLU activation (LLaMA FFN)

Goal: fuse the SwiGLU op used in llama's mlp block. shapes assume the
      two linear projections have already happened — kernel takes the
      already-projected `gate` and `up` tensors.

Math:
    SwiGLU(gate, up) = SiLU(gate) * up
    SiLU(x)          = x * sigmoid(x)
                     = x / (1 + exp(-x))

So the kernel is element-wise. One element per lane, mask the tail.
This is the easiest of the llm kernels but i still found a way to mess
it up.
"""
import torch
import torch.nn.functional as F
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE

BLOCK_SIZE = 1024


@triton.jit
def swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    g = tl.load(gate_ptr + offsets, mask=mask)
    u = tl.load(up_ptr + offsets, mask=mask)
    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))   <-- negative!
    silu_g = g / (1.0 + tl.exp(-g))
    out = silu_g * u
    tl.store(out_ptr + offsets, out, mask=mask)


def swiglu_triton(gate, up):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert gate.shape == up.shape
    out = torch.empty_like(gate)
    n = gate.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    swiglu_kernel[grid](gate, up, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


def swiglu_torch(gate, up):
    return F.silu(gate) * up


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(8)
    gate = torch.randn(2, 4096)
    up = torch.randn(2, 4096)

    expected = swiglu_torch(gate, up)
    print(f"[ref] first 4: {expected.flatten()[:4].tolist()}")

    if TRITON_AVAILABLE:
        got = swiglu_triton(gate, up)
        assert torch.allclose(got, expected, atol=1e-5)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
