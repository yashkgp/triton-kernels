"""
Lesson 17: SDF normals by finite differences + diffuse lighting

Goal: given N points on (or near) a surface, recover the surface normal and
      apply simple Lambert shading. The normal of an SDF is the normalized
      gradient of the field, and we estimate that gradient with central
      finite differences — nudging the point by +/- h along each axis and
      differencing the SDF:

    n ~ normalize( sdf(p+ex)-sdf(p-ex),
                   sdf(p+ey)-sdf(p-ey),
                   sdf(p+ez)-sdf(p-ez) )

That's 6 SDF evaluations per point. The shade is then

    color = ambient + diffuse * max(dot(n, light_dir), 0)

New triton idea: calling a @triton.jit helper (the SDF) many times per lane
and combining the results — multi-tap finite-difference gradients in a
kernel. For the unit-sphere SDF the true normal is just normalize(p), so we
can check the finite-difference normal against that closed form, not only
against a torch reimplementation.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 256
H = 1e-3                 # finite-difference step


@triton.jit
def _sphere_sdf(x, y, z):
    return tl.sqrt(x * x + y * y + z * z) - 1.0


@triton.jit
def sdf_normals_kernel(
    P_ptr, Nrm_ptr, Shade_ptr,
    lx, ly, lz,              # (unit) light direction
    ambient, diffuse,
    h, N, row_stride,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    base = offs * row_stride
    px = tl.load(P_ptr + base + 0, mask=mask)
    py = tl.load(P_ptr + base + 1, mask=mask)
    pz = tl.load(P_ptr + base + 2, mask=mask)

    # 6-tap central differences
    gx = _sphere_sdf(px + h, py, pz) - _sphere_sdf(px - h, py, pz)
    gy = _sphere_sdf(px, py + h, pz) - _sphere_sdf(px, py - h, pz)
    gz = _sphere_sdf(px, py, pz + h) - _sphere_sdf(px, py, pz - h)

    inv_len = 1.0 / tl.sqrt(gx * gx + gy * gy + gz * gz)
    nx = gx * inv_len
    ny = gy * inv_len
    nz = gz * inv_len

    ndotl = nx * lx + ny * ly + nz * lz
    shade = ambient + diffuse * tl.maximum(ndotl, 0.0)

    nbase = offs * 3
    tl.store(Nrm_ptr + nbase + 0, nx, mask=mask)
    tl.store(Nrm_ptr + nbase + 1, ny, mask=mask)
    tl.store(Nrm_ptr + nbase + 2, nz, mask=mask)
    tl.store(Shade_ptr + offs, shade, mask=mask)


def sdf_normals_triton(P, light, ambient=0.1, diffuse=0.9, h=H):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert P.is_contiguous()
    N = P.shape[0]
    nrm = torch.empty(N, 3, dtype=P.dtype)
    shade = torch.empty(N, dtype=P.dtype)
    grid = (triton.cdiv(N, BLOCK),)
    sdf_normals_kernel[grid](
        P, nrm, shade,
        *(float(c) for c in light),
        float(ambient), float(diffuse),
        float(h), N, P.stride(0),
        BLOCK=BLOCK,
    )
    return nrm, shade


def _sphere_sdf_torch(p):
    return p.norm(dim=-1) - 1.0


def sdf_normals_torch(P, light, ambient=0.1, diffuse=0.9, h=H):
    """Same central-difference normal + Lambert shade, vectorized."""
    ex = torch.tensor([h, 0.0, 0.0]); ey = torch.tensor([0.0, h, 0.0]); ez = torch.tensor([0.0, 0.0, h])
    gx = _sphere_sdf_torch(P + ex) - _sphere_sdf_torch(P - ex)
    gy = _sphere_sdf_torch(P + ey) - _sphere_sdf_torch(P - ey)
    gz = _sphere_sdf_torch(P + ez) - _sphere_sdf_torch(P - ez)
    g = torch.stack([gx, gy, gz], dim=-1)
    n = g / g.norm(dim=-1, keepdim=True)
    L = torch.tensor(light, dtype=P.dtype)
    shade = ambient + diffuse * (n @ L).clamp_min(0.0)
    return n, shade


if __name__ == "__main__":
    torch.manual_seed(17)
    N = 8000
    # points exactly on the unit sphere: random directions, length 1
    dirs = torch.randn(N, 3)
    P = (dirs / dirs.norm(dim=-1, keepdim=True)).contiguous()

    light = torch.tensor([0.577, 0.577, 0.577])     # ~normalized (1,1,1)
    n_e, shade_e = sdf_normals_torch(P, light.tolist())

    # for a unit sphere the analytic normal is just the point itself
    analytic = P
    max_err = (n_e - analytic).norm(dim=-1).max().item()
    print(f"[ref] finite-diff normal vs analytic normalize(p): max error = {max_err:.2e}")
    print(f"[ref] shade range = [{shade_e.min():.3f}, {shade_e.max():.3f}]")

    if TRITON_AVAILABLE:
        n_g, shade_g = sdf_normals_triton(P, light.tolist())
        assert torch.allclose(n_g, n_e, atol=1e-4, rtol=1e-4), "normals disagree"
        assert torch.allclose(shade_g, shade_e, atol=1e-4, rtol=1e-4), "shade disagrees"
        # and the kernel's finite-diff normal also tracks the analytic one
        assert (n_g - analytic).norm(dim=-1).max() < 1e-2
        print("[triton] matches reference ✓ (normals + shading, and matches analytic normal)")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
