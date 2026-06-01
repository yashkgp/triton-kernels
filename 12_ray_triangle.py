"""
Lesson 12: Ray-triangle intersection (Moller-Trumbore)

Goal: intersect N rays against a single triangle (v0, v1, v2). For each
      ray report the hit distance t and the barycentric coordinates (u, v)
      of the hit point, or mark a miss.

The Moller-Trumbore algorithm (1997) solves the 3x3 system

    O + t*D = v0 + u*(v1 - v0) + v*(v2 - v0)

for (t, u, v) by Cramer's rule, without ever storing the triangle's plane
equation. The barycentric weights make the inside-test almost free: the
point is inside the triangle iff u >= 0, v >= 0 and u + v <= 1.

    e1 = v1 - v0,  e2 = v2 - v0
    p  = D x e2,   det = e1 . p          (det ~ 0  => ray parallel to tri)
    s  = O - v0,   u = (s . p) / det
    q  = s x e1,   v = (D . q) / det,   t = (e2 . q) / det

New triton idea: this is the SIMT lesson on "early-out -> mask". In scalar
code you'd `return MISS` the moment u < 0; here every lane runs the whole
computation and we just AND the rejection conditions into one hit mask.
Lots of cross/dot products done component-wise in registers.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 128
MISS = float("inf")
EPS = 1e-7


@triton.jit
def ray_triangle_kernel(
    O_ptr, D_ptr, T_ptr, U_ptr, V_ptr,
    v0x, v0y, v0z,
    v1x, v1y, v1z,
    v2x, v2y, v2z,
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

    # edges (these are scalars, shared by every ray)
    e1x = v1x - v0x; e1y = v1y - v0y; e1z = v1z - v0z
    e2x = v2x - v0x; e2y = v2y - v0y; e2z = v2z - v0z

    # p = D x e2
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x

    det = e1x * px + e1y * py + e1z * pz
    safe_det = tl.where(tl.abs(det) > EPS, det, 1.0)   # guard the divides
    inv_det = 1.0 / safe_det

    # s = O - v0
    sx = ox - v0x; sy = oy - v0y; sz = oz - v0z

    u = (sx * px + sy * py + sz * pz) * inv_det

    # q = s x e1
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x

    v = (dx * qx + dy * qy + dz * qz) * inv_det
    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det

    hit = (tl.abs(det) > EPS) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > EPS)
    tl.store(T_ptr + offs, tl.where(hit, t, MISS), mask=mask)
    tl.store(U_ptr + offs, tl.where(hit, u, 0.0), mask=mask)
    tl.store(V_ptr + offs, tl.where(hit, v, 0.0), mask=mask)


def ray_triangle_triton(O, D, v0, v1, v2):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert O.is_contiguous() and D.is_contiguous()
    N = O.shape[0]
    T = torch.empty(N, device=O.device, dtype=O.dtype)
    U = torch.empty(N, device=O.device, dtype=O.dtype)
    V = torch.empty(N, device=O.device, dtype=O.dtype)
    grid = (triton.cdiv(N, BLOCK),)
    ray_triangle_kernel[grid](
        O, D, T, U, V,
        *(float(c) for c in v0),
        *(float(c) for c in v1),
        *(float(c) for c in v2),
        N, O.stride(0),
        BLOCK=BLOCK,
    )
    return T, U, V


def ray_triangle_torch(O, D, v0, v1, v2):
    """Vectorized Moller-Trumbore reference."""
    v0 = torch.tensor(v0, dtype=O.dtype)
    v1 = torch.tensor(v1, dtype=O.dtype)
    v2 = torch.tensor(v2, dtype=O.dtype)
    e1, e2 = v1 - v0, v2 - v0
    p = torch.cross(D, e2.expand_as(D), dim=-1)
    det = (e1 * p).sum(-1)
    safe_det = torch.where(det.abs() > EPS, det, torch.ones_like(det))
    inv_det = 1.0 / safe_det
    s = O - v0
    u = (s * p).sum(-1) * inv_det
    q = torch.cross(s, e1.expand_as(s), dim=-1)
    v = (D * q).sum(-1) * inv_det
    t = (e2 * q).sum(-1) * inv_det
    hit = (det.abs() > EPS) & (u >= 0) & (v >= 0) & (u + v <= 1.0) & (t > EPS)
    zeros = torch.zeros_like(t)
    return (
        torch.where(hit, t, torch.full_like(t, MISS)),
        torch.where(hit, u, zeros),
        torch.where(hit, v, zeros),
    )


if __name__ == "__main__":
    torch.manual_seed(12)
    N = 4000
    v0, v1, v2 = (-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)

    # rays fired from z=-2 toward +z, scattered across the xy plane so some
    # land inside the triangle and some miss.
    O = torch.empty(N, 3)
    O[:, 0] = (torch.rand(N) - 0.5) * 3.0
    O[:, 1] = (torch.rand(N) - 0.5) * 3.0
    O[:, 2] = -2.0
    D = torch.zeros(N, 3)
    D[:, 2] = 1.0

    t_e, u_e, v_e = ray_triangle_torch(O, D, v0, v1, v2)
    n_hit = torch.isfinite(t_e).sum().item()
    print(f"[ref] {n_hit}/{N} rays hit the triangle; all hits at t = {t_e[torch.isfinite(t_e)].unique().tolist()}")

    if TRITON_AVAILABLE:
        t_g, u_g, v_g = ray_triangle_triton(O, D, v0, v1, v2)
        finite = torch.isfinite(t_e)
        assert (torch.isfinite(t_g) == finite).all(), "hit/miss masks disagree"
        assert torch.allclose(t_g[finite], t_e[finite], atol=1e-4, rtol=1e-4)
        assert torch.allclose(u_g[finite], u_e[finite], atol=1e-4, rtol=1e-4)
        assert torch.allclose(v_g[finite], v_e[finite], atol=1e-4, rtol=1e-4)
        print("[triton] matches reference ✓ (t, u, v all agree)")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
