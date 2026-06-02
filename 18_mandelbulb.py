"""
Lesson 18: Mandelbulb distance estimator

Goal: evaluate the distance estimator (DE) of the power-8 Mandelbulb at N
      sample points. Plugged into the lesson-16 marching loop this renders
      the famous fractal; here we just compute the DE so it can be checked
      against a reference.

The Mandelbulb iterates  z -> z^n + c  (n = 8) using the spherical "power":
square the radius to the n-th, multiply the two angles by n, convert back
to cartesian, add c. A running derivative dr tracks how fast nearby points
diverge, giving the Green's-function distance estimate

    DE = 0.5 * log(r) * r / dr

THE TWIST FOR TRITON: the textbook form needs acos / atan2 / pow, none of
which are available in the CPU interpreter (and they are slow intrinsics on
GPU too). Since n = 8 is a power of two, we instead raise both spherical
angles to the 8th by applying the double-angle identities three times
(2^3 = 8):

    cos 2a = 2 cos^2 a - 1      sin 2a = 2 sin a cos a

starting from cos/sin of theta and phi read straight off the coordinates
(cos th = z/r, sin th = |xy|/r, cos ph = x/|xy|, sin ph = y/|xy|). And r^k
is done as exp(k*log r). So the whole DE uses only sqrt/exp/log + arithmetic.

New triton idea: a fractal iteration — a bounded loop with a per-lane
"bailout" freeze (the heaviest-divergence kernel in the set), built entirely
from the handful of math intrinsics that exist everywhere.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 256
ITERS = 8
POWER = 8.0
BAILOUT = 2.0
TINY = 1e-9


@triton.jit
def mandelbulb_kernel(
    C_ptr, DE_ptr,
    N, row_stride,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    base = offs * row_stride
    cx = tl.load(C_ptr + base + 0, mask=mask)
    cy = tl.load(C_ptr + base + 1, mask=mask)
    cz = tl.load(C_ptr + base + 2, mask=mask)

    zx = cx
    zy = cy
    zz = cz
    dr = tl.zeros([BLOCK], dtype=tl.float32) + 1.0

    for _ in range(ITERS):
        r = tl.sqrt(zx * zx + zy * zy + zz * zz)
        running = r <= BAILOUT
        rr = tl.maximum(r, TINY)
        rxy = tl.maximum(tl.sqrt(zx * zx + zy * zy), TINY)

        # cos/sin of theta (from +z axis) and phi (in xy plane)
        ct = zz / rr
        st = rxy / rr
        cp = zx / rxy
        sp = zy / rxy
        # raise both angles to the 8th power via 3 double-angle steps
        for _ in range(3):
            ct, st = 2.0 * ct * ct - 1.0, 2.0 * st * ct
            cp, sp = 2.0 * cp * cp - 1.0, 2.0 * sp * cp

        log_r = tl.log(rr)
        zr = tl.exp(POWER * log_r)                       # r^8
        new_dr = POWER * tl.exp((POWER - 1.0) * log_r) * dr + 1.0   # 8*r^7*dr + 1

        nzx = zr * st * cp + cx
        nzy = zr * st * sp + cy
        nzz = zr * ct + cz

        zx = tl.where(running, nzx, zx)
        zy = tl.where(running, nzy, zy)
        zz = tl.where(running, nzz, zz)
        dr = tl.where(running, new_dr, dr)

    r = tl.maximum(tl.sqrt(zx * zx + zy * zy + zz * zz), TINY)
    de = 0.5 * tl.log(r) * r / dr
    tl.store(DE_ptr + offs, de, mask=mask)


def mandelbulb_triton(C):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert C.is_contiguous()
    N = C.shape[0]
    de = torch.empty(N, dtype=C.dtype)
    grid = (triton.cdiv(N, BLOCK),)
    mandelbulb_kernel[grid](C, de, N, C.stride(0), BLOCK=BLOCK)
    return de


def mandelbulb_torch(C):
    """Reference: identical double-angle DE, vectorized."""
    z = C.clone()
    dr = torch.ones(len(C), dtype=C.dtype)
    for _ in range(ITERS):
        r = z.norm(dim=-1)
        running = r <= BAILOUT
        rr = r.clamp_min(TINY)
        rxy = torch.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2).clamp_min(TINY)
        ct, st = z[:, 2] / rr, rxy / rr
        cp, sp = z[:, 0] / rxy, z[:, 1] / rxy
        for _ in range(3):
            ct, st = 2 * ct * ct - 1, 2 * st * ct
            cp, sp = 2 * cp * cp - 1, 2 * sp * cp
        log_r = torch.log(rr)
        zr = torch.exp(POWER * log_r)
        new_dr = POWER * torch.exp((POWER - 1) * log_r) * dr + 1
        nz = torch.stack([zr * st * cp, zr * st * sp, zr * ct], dim=-1) + C
        z = torch.where(running.unsqueeze(-1), nz, z)
        dr = torch.where(running, new_dr, dr)
    r = z.norm(dim=-1).clamp_min(TINY)
    return 0.5 * torch.log(r) * r / dr


def mandelbulb_canonical(C):
    """Textbook acos/atan2/pow form — an independent ground truth."""
    z = C.clone()
    dr = torch.ones(len(C), dtype=C.dtype)
    for _ in range(ITERS):
        r = z.norm(dim=-1)
        running = r <= BAILOUT
        rr = r.clamp_min(TINY)
        theta = torch.acos((z[:, 2] / rr).clamp(-1, 1))
        phi = torch.atan2(z[:, 1], z[:, 0])
        new_dr = POWER * rr ** (POWER - 1) * dr + 1
        zr = rr ** POWER
        th, ph = theta * POWER, phi * POWER
        nz = zr.unsqueeze(-1) * torch.stack(
            [torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), torch.cos(th)],
            dim=-1) + C
        z = torch.where(running.unsqueeze(-1), nz, z)
        dr = torch.where(running, new_dr, dr)
    r = z.norm(dim=-1).clamp_min(TINY)
    return 0.5 * torch.log(r) * r / dr


if __name__ == "__main__":
    torch.manual_seed(18)
    N = 6000
    C = ((torch.rand(N, 3) - 0.5) * 2.4).contiguous()    # bulb lives in [-1.2, 1.2]^3

    expected = mandelbulb_torch(C)
    canon = mandelbulb_canonical(C)
    print(f"[ref] DE range = [{expected.min():.4f}, {expected.max():.4f}]")
    print(f"[ref] inside-ish (DE<0.01): {(expected < 0.01).sum().item()} pts")
    print(f"[ref] double-angle vs textbook acos/atan2: max diff = {(expected - canon).abs().max():.2e}")

    if TRITON_AVAILABLE:
        got = mandelbulb_triton(C)
        assert torch.allclose(got, expected, atol=1e-4, rtol=1e-3)
        print("[triton] matches reference ✓")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
