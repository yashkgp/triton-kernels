# Triton kernels from scratch

Ten GPU programming lessons, from vector addition to single-head FlashAttention.
Each pairs a Triton kernel with a PyTorch reference. The Git history keeps my
first attempts and their fixes, so you can see exactly how a kernel went wrong.

## Start with a bug

What happens when the largest attention score arrives in the **second** tile?
The running maximum changes. Every term from the first tile was scaled using the
old maximum, so both the weighted sum of values and the softmax denominator
need the same correction, `exp(old_max - new_max)`.

```sh
git show 82dae57 -- 10_flash_attention.py
```

Read [the kernel](10_flash_attention.py) alongside the
[regression tests](test_kernels.py). Try sequence length 33 with 32-column
tiles. Only one key in the second tile is valid. With `causal=True`, only the
last query can use it.

## Run the lessons

### Docker on macOS or Linux

From a checkout, run the kernels in Triton's CPU interpreter and compare them
with PyTorch. The runner exits on the first failed lesson.

```sh
docker build -t triton-lessons .
docker run --rm -v "$PWD":/work:ro -w /work triton-lessons bash run_in_docker.sh
```

The interpreter checks the arithmetic, indexing and masks. It cannot establish
GPU throughput, compilation success or race freedom. The CI workflow runs the
same checks on Linux.

### Python 3.11+ with PyTorch

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 04_softmax.py
python -m unittest -v test_kernels
```

- **macOS or PyTorch alone** runs the reference and compares the attention
  implementation with PyTorch SDPA. The kernel tests report skips.
- **Linux CPU with Triton** runs the full suite with `bash run_in_docker.sh`
  after `python -m pip install triton`.
- **Linux with CUDA** needs a CUDA-enabled PyTorch build and compatible Triton.
  Leave `TRITON_INTERPRET` unset and run `python -m unittest -v test_kernels`.
  Check that the kernel tests run without skips. The examples select CUDA when
  available. Matrix products use IEEE FP32 for the comparison.

## Curriculum

Use `git show <fix>` to inspect a change without checking out a broken kernel.

| Lesson | What goes wrong | Fix |
|---|---|---|
| [01 · Vector add](01_vector_add.py) | A tail block reads past the input | `1b2424e` |
| [02 · Fused add + ReLU](02_fused_add_relu.py) | Applying ReLU before addition changes the result | `474a50d` |
| [03 · Sum reduction](03_reduction_sum.py) | Programs race to update a shared output | `59284e7` |
| [04 · Softmax](04_softmax.py) | Large logits overflow the exponential | `afc5760` |
| [05 · Tiled matmul](05_matmul.py) | Swapping strides reads the wrong elements | `6192218` |
| [06 · LayerNorm](06_layernorm.py) | A constant row has zero variance | `5ee1d25` |
| [07 · RMSNorm](07_rmsnorm.py) | Subtracting the mean changes the operation | `335c2ff` |
| [08 · RoPE](08_rope.py) | Interleaved pairs disagree with the Llama layout | `0931a66` |
| [09 · SwiGLU](09_swiglu.py) | A sign error flips the gate | `e24c425` |
| [10 · FlashAttention](10_flash_attention.py) | A new maximum invalidates the previous scale | `82dae57` |

## Scope and contributions

These are teaching implementations. Use contiguous FP32 inputs for the examples.
Row-wise kernels assume a row fits in one program. Attention is forward only,
single head, with a power-of-two head dimension (tested with 32) and optional
causal masking.

A small, useful contribution is a regression case with the shape, seed and
PyTorch result that exposed a bug. Include the command and whether you ran
the CPU interpreter or CUDA. For performance results, report GPU, dtype,
shapes, software versions, warm-up and repeated timings alongside correctness.

## License

[MIT](LICENSE) © 2026 Yash Jain
