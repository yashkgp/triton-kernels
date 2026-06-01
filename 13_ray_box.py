"""
Lesson 13: Ray-box intersection (the slab method)

Goal: intersect N rays against a single axis-aligned bounding box (AABB)
      given by its min and max corners. For each ray report the entry
      distance t (or a miss). This is the test at the heart of every BVH
      node, so it is worth getting branch-free and fast.

The slab method treats the box as the intersection of three axis-aligned
"slabs" (one per axis). For each axis the ray enters the slab at t1 and
leaves at t2:

    t1 = (box_min - O) * invD
    t2 = (box_max - O) * invD          invD = 1 / D   (precomputed reciprocal)

Per axis the near/far crossings are min(t1, t2) / max(t1, t2). The ray is
inside ALL three slabs only between

    tmin = max over axes of the near crossings
    tmax = min over axes of the far crossings

and it actually hits the box iff tmax >= max(tmin, 0).

New triton idea: a fully branch-free kernel built from tl.minimum /
tl.maximum reductions, plus the classic "multiply by 1/D instead of
dividing" trick. The min/max formulation even handles a component of D
being 0 correctly via +/- inf, with no special-casing.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 128
MISS = float("inf")


@triton.jit
def ray_box_kernel(
    O_ptr, D_ptr, T_ptr,
    bminx, bminy, bminz,
    bmaxx, bmaxy, bmaxz,
    N, row_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    base = offs * row_stride
    ox = tl.load(O_ptr + base + 0, mask=mask)
    oy = tl.load(O_ptr + base + 1, mask=mask)
    oz = tl.load(O_ptr + base + 2, mask=mask)
    dx = tl.load(D_ptr + base + 0, mask=mask)
    dy = tl.load(D_ptr + base + 1, mask=mask)
    dz = tl.load(D_ptr + base + 2, mask=mask)

    invx = 1.0 / dx
    invy = 1.0 / dy
    invz = 1.0 / dz

    # x slab
    t1 = (bminx - ox) * invx
    t2 = (bmaxx - ox) * invx
    tmin = tl.minimum(t1, t2)
    tmax = tl.maximum(t1, t2)
    # y slab
    t1 = (bminy - oy) * invy
    t2 = (bmaxy - oy) * invy
    tmin = tl.maximum(tmin, tl.minimum(t1, t2))
    tmax = tl.minimum(tmax, tl.maximum(t1, t2))
    # z slab
    t1 = (bminz - oz) * invz
    t2 = (bmaxz - oz) * invz
    tmin = tl.maximum(tmin, tl.minimum(t1, t2))
    tmax = tl.minimum(tmax, tl.maximum(t1, t2))

    hit = tmax >= tl.maximum(tmin, 0.0)
    # entry distance: if the origin is inside the box tmin < 0, report 0
    t_entry = tl.maximum(tmin, 0.0)
    tl.store(T_ptr + offs, tl.where(hit, t_entry, MISS), mask=mask)


def ray_box_triton(O, D, box_min, box_max):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert O.is_contiguous() and D.is_contiguous()
    N = O.shape[0]
    T = torch.empty(N, device=O.device, dtype=O.dtype)
    grid = (triton.cdiv(N, BLOCK),)
    ray_box_kernel[grid](
        O, D, T,
        *(float(c) for c in box_min),
        *(float(c) for c in box_max),
        N, O.stride(0),
        BLOCK=BLOCK,
    )
    return T


def ray_box_torch(O, D, box_min, box_max):
    """Vectorized slab test reference."""
    bmin = torch.tensor(box_min, dtype=O.dtype)
    bmax = torch.tensor(box_max, dtype=O.dtype)
    inv = 1.0 / D
    t1 = (bmin - O) * inv
    t2 = (bmax - O) * inv
    tmin = torch.minimum(t1, t2).amax(dim=-1)
    tmax = torch.maximum(t1, t2).amin(dim=-1)
    hit = tmax >= tmin.clamp_min(0.0)
    t_entry = tmin.clamp_min(0.0)
    return torch.where(hit, t_entry, torch.full_like(t_entry, MISS))


if __name__ == "__main__":
    torch.manual_seed(13)
    N = 6000
    box_min, box_max = (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)

    O = torch.empty(N, 3)
    O[:, 0] = (torch.rand(N) - 0.5) * 4.0
    O[:, 1] = (torch.rand(N) - 0.5) * 4.0
    O[:, 2] = -4.0
    D = torch.randn(N, 3) * 0.1
    D[:, 2] = 1.0
    D = D / D.norm(dim=-1, keepdim=True)

    expected = ray_box_torch(O, D, box_min, box_max)
    n_hit = torch.isfinite(expected).sum().item()
    print(f"[ref] {n_hit}/{N} rays hit the box; nearest entry t = {expected[torch.isfinite(expected)].min():.4f}")

    if TRITON_AVAILABLE:
        got = ray_box_triton(O, D, box_min, box_max)
        finite = torch.isfinite(expected)
        assert (torch.isfinite(got) == finite).all(), "hit/miss masks disagree"
        assert torch.allclose(got[finite], expected[finite], atol=1e-4, rtol=1e-4)
        print("[triton] matches reference ✓")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
