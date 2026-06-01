"""
Lesson 14: Signed distance functions (SDF primitives)

Goal: for N sample points in 3d, evaluate the signed distance to four
      classic primitives at once — sphere, box, torus, plane. A signed
      distance function returns the distance to the surface, negative
      inside and positive outside. These are the building blocks of the
      ray-marching renderer in the next few lessons.

The distance functions (Inigo Quilez's reference forms):

    sphere(p, r)      = |p| - r
    box(p, b)         = |max(q,0)| + min(max(q.x,q.y,q.z), 0),  q = |p| - b
    torus(p, R, r)    = |(|p.xz| - R, p.y)| - r
    plane(p, n, h)    = p . n + h        (n is a unit normal)

New triton idea: a pure, loop-free per-point kernel. No reductions across
points, no atomics — every lane computes four closed-form expressions from
its own coordinate. This is the cleanest possible "map a function over a
grid of points" kernel, and it is exactly reproducible elementwise in torch.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 256


@triton.jit
def sdf_primitives_kernel(
    P_ptr, Sphere_ptr, Box_ptr, Torus_ptr, Plane_ptr,
    sphere_r,
    bx, by, bz,                 # box half-extents
    torus_R, torus_r,
    nx, ny, nz, plane_h,        # plane normal (assumed unit) + offset
    N, row_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    base = offs * row_stride
    px = tl.load(P_ptr + base + 0, mask=mask)
    py = tl.load(P_ptr + base + 1, mask=mask)
    pz = tl.load(P_ptr + base + 2, mask=mask)

    # --- sphere ---
    d_sphere = tl.sqrt(px * px + py * py + pz * pz) - sphere_r

    # --- box ---  q = |p| - b
    qx = tl.abs(px) - bx
    qy = tl.abs(py) - by
    qz = tl.abs(pz) - bz
    # outside distance: length of max(q, 0)
    mqx = tl.maximum(qx, 0.0)
    mqy = tl.maximum(qy, 0.0)
    mqz = tl.maximum(qz, 0.0)
    outside = tl.sqrt(mqx * mqx + mqy * mqy + mqz * mqz)
    # inside distance: min(max component, 0)
    inside = tl.minimum(tl.maximum(qx, tl.maximum(qy, qz)), 0.0)
    d_box = outside + inside

    # --- torus --- (R, r) around the y axis, ring in the xz plane
    ringx = tl.sqrt(px * px + pz * pz) - torus_R
    d_torus = tl.sqrt(ringx * ringx + py * py) - torus_r

    # --- plane --- (n already unit length)
    d_plane = px * nx + py * ny + pz * nz + plane_h

    tl.store(Sphere_ptr + offs, d_sphere, mask=mask)
    tl.store(Box_ptr + offs, d_box, mask=mask)
    tl.store(Torus_ptr + offs, d_torus, mask=mask)
    tl.store(Plane_ptr + offs, d_plane, mask=mask)


def sdf_primitives_triton(P, sphere_r, box_b, torus, plane_n, plane_h):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert P.is_contiguous()
    N = P.shape[0]
    out = [torch.empty(N, device=P.device, dtype=P.dtype) for _ in range(4)]
    grid = (triton.cdiv(N, BLOCK),)
    sdf_primitives_kernel[grid](
        P, out[0], out[1], out[2], out[3],
        float(sphere_r),
        *(float(c) for c in box_b),
        float(torus[0]), float(torus[1]),
        *(float(c) for c in plane_n), float(plane_h),
        N, P.stride(0),
        BLOCK=BLOCK,
    )
    return out


def sdf_primitives_torch(P, sphere_r, box_b, torus, plane_n, plane_h):
    """Elementwise reference for the four SDFs."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    d_sphere = P.norm(dim=-1) - sphere_r

    b = torch.tensor(box_b, dtype=P.dtype)
    q = P.abs() - b
    outside = q.clamp_min(0.0).norm(dim=-1)
    inside = q.amax(dim=-1).clamp_max(0.0)
    d_box = outside + inside

    ring = torch.sqrt(x * x + z * z) - torus[0]
    d_torus = torch.sqrt(ring * ring + y * y) - torus[1]

    n = torch.tensor(plane_n, dtype=P.dtype)
    d_plane = P @ n + plane_h
    return [d_sphere, d_box, d_torus, d_plane]


if __name__ == "__main__":
    torch.manual_seed(14)
    N = 10000
    P = (torch.rand(N, 3) - 0.5) * 4.0

    sphere_r = 1.0
    box_b = (0.8, 0.5, 0.6)
    torus = (1.0, 0.25)              # (R, r)
    plane_n = (0.0, 1.0, 0.0)        # ground plane y = -1
    plane_h = 1.0

    exp = sdf_primitives_torch(P, sphere_r, box_b, torus, plane_n, plane_h)
    names = ["sphere", "box", "torus", "plane"]
    for nm, d in zip(names, exp):
        print(f"[ref] {nm:6s}: inside={ (d < 0).sum().item() } pts, min d={d.min():.4f}")

    if TRITON_AVAILABLE:
        got = sdf_primitives_triton(P, sphere_r, box_b, torus, plane_n, plane_h)
        for nm, g, e in zip(names, got, exp):
            assert torch.allclose(g, e, atol=1e-5, rtol=1e-5), f"{nm} mismatch"
        print("[triton] matches reference ✓ (all four primitives)")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
