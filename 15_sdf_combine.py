"""
Lesson 15: Combining SDFs (booleans + smooth minimum)

Goal: given the signed distances of two shapes evaluated at the same N
      points, combine them into a single field. This is how you build a
      scene out of primitives. We compute four combinations per point:

    union(a, b)        = min(a, b)
    intersection(a, b) = max(a, b)
    subtraction(a, b)  = max(-a, b)         (carve shape A out of shape B)
    smooth union       = polynomial smin(a, b, k)

The smooth minimum rounds the seam where two shapes meet instead of leaving
a hard crease. Inigo Quilez's polynomial form:

    h = clamp(0.5 + 0.5*(a - b)/k, 0, 1)
    smin = mix(a, b, h) - k*h*(1 - h)       mix(a,b,h) = a*(1-h) + b*h

As k -> 0 it collapses back to a hard min; the -k*h*(1-h) term is the blend
that rounds the join.

New triton idea: a branch-free blend built from tl.minimum / tl.maximum and
a clamp (two nested min/max). It is the divergence-free way to express what
would otherwise be an if/else over which surface is closer.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 256


@triton.jit
def sdf_combine_kernel(
    A_ptr, B_ptr, Uni_ptr, Inter_ptr, Sub_ptr, Smin_ptr,
    k, N,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A_ptr + offs, mask=mask)
    b = tl.load(B_ptr + offs, mask=mask)

    uni = tl.minimum(a, b)
    inter = tl.maximum(a, b)
    sub = tl.maximum(-a, b)

    # polynomial smooth-min:  h = clamp(0.5 + 0.5*(a-b)/k, 0, 1)
    h = 0.5 + 0.5 * (a - b) / k
    h = tl.minimum(tl.maximum(h, 0.0), 1.0)
    smin = (a * (1.0 - h) + b * h) - k * h * (1.0 - h)

    tl.store(Uni_ptr + offs, uni, mask=mask)
    tl.store(Inter_ptr + offs, inter, mask=mask)
    tl.store(Sub_ptr + offs, sub, mask=mask)
    tl.store(Smin_ptr + offs, smin, mask=mask)


def sdf_combine_triton(a, b, k=0.3):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert a.is_contiguous() and b.is_contiguous()
    N = a.numel()
    outs = [torch.empty_like(a) for _ in range(4)]
    grid = (triton.cdiv(N, BLOCK),)
    sdf_combine_kernel[grid](a, b, outs[0], outs[1], outs[2], outs[3], float(k), N, BLOCK=BLOCK)
    return outs


def sdf_combine_torch(a, b, k=0.3):
    uni = torch.minimum(a, b)
    inter = torch.maximum(a, b)
    sub = torch.maximum(-a, b)
    h = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0)
    smin = (a * (1.0 - h) + b * h) - k * h * (1.0 - h)
    return [uni, inter, sub, smin]


if __name__ == "__main__":
    torch.manual_seed(15)
    N = 10000
    # two overlapping sphere fields: distance to spheres offset on x.
    P = (torch.rand(N, 3) - 0.5) * 4.0
    a = (P - torch.tensor([-0.5, 0.0, 0.0])).norm(dim=-1) - 1.0
    b = (P - torch.tensor([0.5, 0.0, 0.0])).norm(dim=-1) - 1.0
    a, b = a.contiguous(), b.contiguous()

    exp = sdf_combine_torch(a, b)
    names = ["union", "intersect", "subtract", "smooth_union"]
    for nm, d in zip(names, exp):
        print(f"[ref] {nm:13s}: inside={ (d < 0).sum().item() } pts, min d={d.min():.4f}")

    if TRITON_AVAILABLE:
        got = sdf_combine_triton(a, b)
        for nm, g, e in zip(names, got, exp):
            assert torch.allclose(g, e, atol=1e-5, rtol=1e-5), f"{nm} mismatch"
        # the smooth union should never be larger than the hard union
        assert (got[3] <= got[0] + 1e-5).all()
        print("[triton] matches reference ✓ (booleans + smooth union)")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
