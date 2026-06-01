# triton-kernels

learning log for writing gpu kernels in triton from scratch — vector add at
one end, a mandelbulb distance estimator at the other. the files are short
and the bugs are real.

lessons 01–10 are the ML curriculum (ending in flash attention). lessons
11–18 are a detour into 3d rendering — ray tracing and signed-distance-field
ray marching — because the same block/SIMT primitives that power attention
also draw pictures, and the divergence lessons are more vivid when the output
is an image.

## what this is

each numbered file is one kernel i wrote. every kernel is paired with a pure
pytorch reference that spells out the algorithm and serves as the ground
truth. the test harness at the bottom of each file calls both and checks
`torch.allclose` — when triton is available.

i'm learning, so the first commit for each lesson is usually wrong in some
way (off-by-one mask, missing softmax stability, swapped strides, forgotten
online-softmax rescale, etc.) and the follow-up commit fixes it. the git log
is the journal.

## how to read it

```
git log --oneline                # see the arc
git log -p 04_softmax.py         # see how one lesson evolved
```

then walk the files in order. 01 → 05 are foundational, 06 → 09 are
normalization + activations used in modern llms, 10 is flash attention.
11 → 13 are ray-tracing primitives, 14 → 18 build a signed-distance-field
ray marcher culminating in a mandelbulb.

## running on macos (the honest part)

triton has no macos wheels — `pip install triton` fails on apple silicon and
on intel macs. so the triton kernels here are read-only on this machine.
what does run on the mac is the pytorch reference for each lesson, which is
enough to convince yourself the algorithm is right.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 01_vector_add.py
```

each file prints `[ref] ...` for the reference output and either `[triton]
matches reference ✓` (linux+cuda) or `[triton] not installed on this machine
— kernel is read-only here.` (mac).

to actually execute the kernels: linux + cuda, or a cuda docker container on
a linux host, or colab. paste the kernel into a notebook, give it inputs,
run it.

### running the kernels on cpu (no gpu needed)

on linux you can `pip install triton` (it also ships inside the linux torch
wheel) and run every kernel through triton's **cpu interpreter** — no gpu
required. it executes the kernel body (loads, masks, loops, `tl.dot`, the
online-softmax rescale, the marching loop) on cpu via numpy and the same
`torch.allclose` check fires:

```
TRITON_INTERPRET=1 python3 16_ray_march.py
```

this validates kernel *logic*, not gpu codegen/perf. caveats of the
interpreter: no bf16 (cast to fp32 first) and weak support for indirect
scatter/gather — which is why the rendering lessons here are all per-ray /
per-pixel with fixed output locations (a z-buffer with `atomic_min` would
need a real gpu). every kernel 01–18 passes under the interpreter.

## curriculum

| # | kernel | new ideas |
|---|---|---|
| 01 | vector add | program_id, BLOCK_SIZE, masks |
| 02 | fused add+relu | composing element-wise ops |
| 03 | reduction sum | `tl.sum`, atomic add into output |
| 04 | softmax (row-wise) | multiple loads, numerical stability |
| 05 | matmul | 2d grid, accumulator, K-loop |
| 06 | layernorm | two-pass mean/var, `rsqrt` |
| 07 | rmsnorm (llama-style) | norm without mean subtraction |
| 08 | rope (rotary pos emb) | pair-wise rotation, sin/cos tables |
| 09 | swiglu | two projections, gated activation |
| 10 | flash attention (fwd) | tiled QK^T, online softmax |
| 11 | ray-sphere intersection | one program per ray, predication over branches |
| 12 | ray-triangle (Möller–Trumbore) | cross/dot in registers, early-out → mask |
| 13 | ray-box (slab method) | branch-free min/max, the `1/d` reciprocal trick |
| 14 | sdf primitives | loop-free closed-form fields (sphere/box/torus/plane) |
| 15 | sdf combine + smooth-min | branchless blend (`min`/`max`/clamp) |
| 16 | ray marching (sphere tracing) | bounded data-dependent loop, divergence |
| 17 | sdf normals + lighting | multi-tap finite-difference gradients |
| 18 | mandelbulb DE | fractal iteration, double-angle to dodge acos/atan2 |
