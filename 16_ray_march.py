"""
Lesson 16: Ray marching / sphere tracing

Goal: render a depth image of an SDF scene without any triangles. Each
      pixel shoots one ray from the camera and "sphere traces" it: step
      forward by the current distance-to-surface, query the SDF again,
      repeat. Because the SDF gives the distance to the *nearest* surface,
      a step of that size is guaranteed not to overshoot — hence the name.

The per-ray loop:

    t = 0
    repeat up to MAX_STEPS:
        d = sdf(origin + t*dir)
        if d < EPS:        we've hit the surface  -> stop
        if t > MAX_DIST:   ray escaped to infinity -> stop
        t += d

Scene here = a unit sphere sitting on a ground plane (union via min).

New triton idea: a bounded, data-dependent loop. Different rays converge
after different numbers of steps, but in SIMT every lane runs all MAX_STEPS
iterations and we simply freeze a lane's t once it has converged or escaped
(tl.where instead of an early `break`). That fixed step cap is what makes a
divergent per-pixel loop terminate — the canonical ray-marching pattern.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE

BLOCK = 256
MAX_STEPS = 96
MAX_DIST = 30.0
SURF_EPS = 1e-4
MISS = float("inf")

# scene constants
SPHERE_R = 1.0
PLANE_Y = -1.0          # ground plane at y = -1


@triton.jit
def _scene_sdf(x, y, z):
    # unit sphere at origin
    d_sphere = tl.sqrt(x * x + y * y + z * z) - 1.0
    # ground plane y = -1  (signed distance is just y - plane_y)
    d_plane = y - (-1.0)
    return tl.minimum(d_sphere, d_plane)


@triton.jit
def ray_march_kernel(
    Depth_ptr,
    H, W,
    camx, camy, camz,           # camera position
    focal,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    n_pix = H * W
    mask = offs < n_pix

    row = offs // W
    col = offs % W

    # pixel -> normalized device coords in [-1, 1], y flipped so row 0 is top
    aspect = W.to(tl.float32) / H.to(tl.float32)
    u = ((col.to(tl.float32) + 0.5) / W.to(tl.float32) * 2.0 - 1.0) * aspect
    v = -((row.to(tl.float32) + 0.5) / H.to(tl.float32) * 2.0 - 1.0)

    # ray direction: camera looks down -z
    dx = u
    dy = v
    dz = -focal
    inv_len = 1.0 / tl.sqrt(dx * dx + dy * dy + dz * dz)
    dx = dx * inv_len
    dy = dy * inv_len
    dz = dz * inv_len

    t = tl.zeros([BLOCK], dtype=tl.float32)
    for _ in range(MAX_STEPS):
        px = camx + t * dx
        py = camy + t * dy
        pz = camz + t * dz
        d = _scene_sdf(px, py, pz)
        marching = (d > SURF_EPS) & (t < MAX_DIST)
        t = tl.where(marching, t + d, t)

    # final hit test: distance at the stopping point
    px = camx + t * dx
    py = camy + t * dy
    pz = camz + t * dz
    d = _scene_sdf(px, py, pz)
    hit = (d < SURF_EPS * 10.0) & (t < MAX_DIST)

    tl.store(Depth_ptr + offs, tl.where(hit, t, MISS), mask=mask)


def ray_march_triton(H, W, cam=(0.0, 0.0, 5.0), focal=1.5):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    depth = torch.empty(H * W, dtype=torch.float32)
    grid = (triton.cdiv(H * W, BLOCK),)
    ray_march_kernel[grid](
        depth, H, W,
        float(cam[0]), float(cam[1]), float(cam[2]), float(focal),
        BLOCK=BLOCK,
    )
    return depth.view(H, W)


def _scene_sdf_torch(p):
    d_sphere = p.norm(dim=-1) - 1.0
    d_plane = p[..., 1] - (-1.0)
    return torch.minimum(d_sphere, d_plane)


def ray_march_torch(H, W, cam=(0.0, 0.0, 5.0), focal=1.5):
    """Same sphere-tracing loop, vectorized over all pixels."""
    cam = torch.tensor(cam, dtype=torch.float32)
    row = torch.arange(H).view(H, 1).expand(H, W).reshape(-1).float()
    col = torch.arange(W).view(1, W).expand(H, W).reshape(-1).float()
    aspect = W / H
    u = ((col + 0.5) / W * 2 - 1) * aspect
    v = -((row + 0.5) / H * 2 - 1)
    d = torch.stack([u, v, torch.full_like(u, -focal)], dim=-1)
    d = d / d.norm(dim=-1, keepdim=True)

    t = torch.zeros(H * W)
    for _ in range(MAX_STEPS):
        p = cam + t.unsqueeze(-1) * d
        dist = _scene_sdf_torch(p)
        marching = (dist > SURF_EPS) & (t < MAX_DIST)
        t = torch.where(marching, t + dist, t)
    p = cam + t.unsqueeze(-1) * d
    dist = _scene_sdf_torch(p)
    hit = (dist < SURF_EPS * 10) & (t < MAX_DIST)
    return torch.where(hit, t, torch.full_like(t, MISS)).view(H, W)


def _ascii(depth):
    """tiny visual sanity check: '#' where a ray hit, ' ' where it missed."""
    rows = []
    for r in depth:
        rows.append("".join("#" if torch.isfinite(v) else " " for v in r))
    return "\n".join(rows)


if __name__ == "__main__":
    H, W = 24, 48
    expected = ray_march_torch(H, W)
    n_hit = torch.isfinite(expected).sum().item()
    print(f"[ref] {n_hit}/{H*W} pixels hit; depth range "
          f"[{expected[torch.isfinite(expected)].min():.3f}, "
          f"{expected[torch.isfinite(expected)].max():.3f}]")
    print(_ascii(expected))

    if TRITON_AVAILABLE:
        got = ray_march_triton(H, W)
        finite = torch.isfinite(expected)
        assert (torch.isfinite(got) == finite).all(), "hit/miss masks disagree"
        assert torch.allclose(got[finite], expected[finite], atol=1e-3, rtol=1e-3)
        print("[triton] matches reference ✓")
    else:
        print("[triton] not installed on this machine — kernel is read-only here.")
