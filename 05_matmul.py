"""
Lesson 05: Blocked matmul

Goal: C = A @ B for 2d tensors. M, N, K. each program computes a
      BLOCK_M x BLOCK_N tile of C by looping over the K dimension
      in chunks of BLOCK_K.

This is the first time I have a 2d program grid and a K-loop inside
the kernel. The pointer arithmetic is where my brain melts a bit.

Layout (row-major in memory):
    A : (M, K)   stride_am=K, stride_ak=1
    B : (K, N)   stride_bk=N, stride_bn=1
    C : (M, N)   stride_cm=N, stride_cn=1

Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N)). each program owns one
BLOCK_M x BLOCK_N tile of C and accumulates over the K dimension.

Picked BLOCK_M=BLOCK_N=64, BLOCK_K=32 — fits comfortably in shared
memory on most GPUs. real production code uses @triton.autotune to
sweep over these; that's a later lesson.
"""
import torch
from _compat import triton, tl, TRITON_AVAILABLE, DEVICE

BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 32


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # rows of A,C
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # cols of B,C
    offs_k = tl.arange(0, BLOCK_K)

    # A is M x K row-major. A[i, k] lives at:
    #   a_ptr + i * stride_am + k * stride_ak
    # stride_am steps one row (= K for contiguous), stride_ak steps one col (= 1).
    # ROW index pairs with ROW stride. say it again.
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # accumulate in fp32 even if inputs are fp16/bf16 — losing precision
    # in the K-reduction is the easiest way to ruin a matmul.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_mask = (offs_k + k_start) < K
        a_mask = (offs_am[:, None] < M) & k_mask[None, :]
        b_mask = k_mask[:, None] & (offs_bn[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak       # walk A along K
        b_ptrs += BLOCK_K * stride_bk       # walk B along K

    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def matmul_triton(a, b):
    assert TRITON_AVAILABLE, "triton not available on this machine"
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c


def matmul_torch(a, b):
    return a @ b


if __name__ == "__main__":
    torch.set_default_device(DEVICE)
    torch.manual_seed(4)
    M, K, N = 128, 96, 192
    a = torch.randn(M, K)
    b = torch.randn(K, N)

    expected = matmul_torch(a, b)
    print(f"[ref] C[0,0] = {expected[0, 0].item():.4f}, shape = {tuple(expected.shape)}")

    if TRITON_AVAILABLE:
        got = matmul_triton(a, b)
        assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)
        print("[triton] matches reference ✓")
    else:
        print("[triton] reference only — use CUDA or TRITON_INTERPRET=1 with Triton installed.")
