# triton-kernels

learning log for writing gpu kernels in triton from scratch — vector add at
one end, a simplified flash attention forward at the other. the files are
short and the bugs are real.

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

to actually *execute* the kernels on this mac — no gpu, no x86 emulation
(triton ships an arm64 linux wheel) — build the container and run them in
triton's cpu interpreter:

```
docker build -t triton-mac .
docker run --rm -v "$PWD":/work -w /work triton-mac bash run_in_docker.sh
```

this runs every lesson with `TRITON_INTERPRET=1` and checks each kernel
against its pytorch reference — all 10 pass. note the interpreter *runs* the
kernels but doesn't *gpu-compile* them; real PTX/cubin needs an nvidia host
(same image with `--gpus all`, or colab).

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
