"""
Lesson 11: Ray-sphere intersection

Goal: the "hello world" of ray tracing. Shoot N rays at a single sphere
      and, for each ray, find the nearest positive hit distance t (or mark
      it a miss). One program handles a block of rays.

Math (analytic quadratic): a point on the ray is O + t*D. Substitute into
|P - C|^2 = r^2 and you get a*t^2 + 2*half_b*t + c = 0 with

    a      = D . D
    half_b = D . (O - C)
    c      = (O - C).(O - C) - r^2

The discriminant half_b^2 - a*c decides it: < 0 is a miss, otherwise the
nearest root is t = (-half_b - sqrt(disc)) / a. We keep it only if t > 0
(a positive root in front of the ray origin).

New triton idea vs the ML kernels: there are no "rows" here, just a flat
list of rays. The whole hit/miss decision is done with masks and tl.where
(predication) instead of branches — that is the core SIMT idiom. Each ray
runs the identical fixed-cost arithmetic.

We treat O and D as (N, 3) row-major tensors and load the three columns
with strided offsets (stride 3 for contiguous), the same pointer-arithmetic
trick as the matmul lesson but in 1d.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 128
MISS = float("inf")     # sentinel t for "no hit"


@triton.jit
def ray_sphere_kernel(
    O_ptr, D_ptr, T_ptr,
    cx, cy, cz, r,          # sphere center + radius (runtime scalars)
    N, row_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)        # which rays this program owns
    mask = offs < N

    base = offs * row_stride
    ox = tl.load(O_ptr + base + 0, mask=mask)
    oy = tl.load(O_ptr + base + 1, mask=mask)
    oz = tl.load(O_ptr + base + 2, mask=mask)
    dx = tl.load(D_ptr + base + 0, mask=mask)
    dy = tl.load(D_ptr + base + 1, mask=mask)
    dz = tl.load(D_ptr + base + 2, mask=mask)

    # oc = O - C
    ocx = ox - cx
    ocy = oy - cy
    ocz = oz - cz

    a = dx * dx + dy * dy + dz * dz
    half_b = ocx * dx + ocy * dy + ocz * dz
    c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
    disc = half_b * half_b - a * c

    # sqrt of a clamped disc so the masked-off (miss) lanes don't produce NaNs
    sqrt_disc = tl.sqrt(tl.where(disc > 0.0, disc, 0.0))
    safe_a = tl.where(a > 0.0, a, 1.0)      # OOB lanes have a==0; avoid 0/0
    t = (-half_b - sqrt_disc) / safe_a

    hit = (disc > 0.0) & (t > 0.0)
    t_out = tl.where(hit, t, MISS)
    tl.store(T_ptr + offs, t_out, mask=mask)


def ray_sphere_triton(O, D, center, radius):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert O.is_contiguous() and D.is_contiguous()
    N = O.shape[0]
    T = torch.empty(N, device=O.device, dtype=O.dtype)
    cx, cy, cz = (float(v) for v in center)
    grid = (triton.cdiv(N, BLOCK),)
    ray_sphere_kernel[grid](
        O, D, T,
        cx, cy, cz, float(radius),
        N, O.stride(0),
        BLOCK=BLOCK,
    )
    return T


def ray_sphere_torch(O, D, center, radius):
    """Vectorized reference: the same quadratic, solved for every ray."""
    C = torch.tensor(center, dtype=O.dtype)
    oc = O - C
    a = (D * D).sum(-1)
    half_b = (oc * D).sum(-1)
    c = (oc * oc).sum(-1) - radius * radius
    disc = half_b * half_b - a * c
    sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
    t = (-half_b - sqrt_disc) / a
    hit = (disc > 0.0) & (t > 0.0)
    return torch.where(hit, t, torch.full_like(t, MISS))


if __name__ == "__main__":
    torch.manual_seed(11)
    N = 5000
    center, radius = (0.0, 0.0, 0.0), 1.0

    # origins on a plane at z = -3 looking +z, with some spread so a mix of
    # rays hit and miss the unit sphere.
    O = torch.randn(N, 3) * 0.8
    O[:, 2] = -3.0
    D = torch.zeros(N, 3)
    D[:, 2] = 1.0
    D = D + torch.randn(N, 3) * 0.05      # jitter the directions a little
    D = D / D.norm(dim=-1, keepdim=True)

    expected = ray_sphere_torch(O, D, center, radius)
    n_hit = torch.isfinite(expected).sum().item()
    print(f"[ref] {n_hit}/{N} rays hit; nearest t = {expected[torch.isfinite(expected)].min():.4f}")

    if TRITON_AVAILABLE:
        got = ray_sphere_triton(O, D, center, radius)
        same_mask = torch.isfinite(got) == torch.isfinite(expected)
        finite = torch.isfinite(expected)
        assert same_mask.all(), "hit/miss masks disagree"
        assert torch.allclose(got[finite], expected[finite], atol=1e-4, rtol=1e-4)
        print("[triton] matches reference ✓")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
