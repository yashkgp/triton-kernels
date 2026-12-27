"""Regression cases for the mistakes in the lesson history."""

from importlib import import_module
import unittest

import torch
from torch.testing import assert_close

from _compat import DEVICE, TRITON_AVAILABLE

attention = import_module("10_flash_attention")


class AttentionReference(unittest.TestCase):
    def test_reference_matches_pytorch_sdpa(self):
        torch.manual_seed(10)
        q, k, v = torch.randn(3, 67, 32)
        for causal in (False, True):
            with self.subTest(causal=causal):
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q[None], k[None], v[None], is_causal=causal,
                )
                assert_close(attention.flash_attn_torch(q, k, v, causal=causal), expected[0])


@unittest.skipUnless(TRITON_AVAILABLE, "requires Triton interpreter or CUDA")
class KernelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enterContext(torch.device(DEVICE))

    def test_vector_tail(self):
        add = import_module("01_vector_add")
        for n in (1, 1023, 1024, 1025):
            x, y = torch.randn(2, n)
            assert_close(add.vector_add_triton(x, y), x + y)

    def test_relu_after_add(self):
        relu = import_module("02_fused_add_relu")
        x, y = torch.tensor([[-3., 2., -1.], [2., -4., 3.]])
        assert_close(relu.add_relu_triton(x, y), torch.relu(x + y))

    def test_reduction_multiple_blocks(self):
        reduction = import_module("03_reduction_sum")
        x = torch.ones(2049)
        assert_close(reduction.sum_triton(x), x.sum())

    def test_softmax_extreme_logits_and_padding(self):
        softmax = import_module("04_softmax")
        x = torch.tensor([[1000., 999., -1000.], [-1000., -1000., -1000.]])
        assert_close(softmax.softmax_triton(x), x.softmax(dim=-1))

    def test_strided_matmul_partial_tiles(self):
        matmul = import_module("05_matmul")
        a, b = torch.randn(35, 65).T, torch.randn(71, 35).T
        assert_close(matmul.matmul_triton(a, b), a @ b, atol=1e-4, rtol=1e-4)

    def test_layernorm_flat_rows(self):
        norm = import_module("06_layernorm")
        args = torch.full((3, 67), 4.), torch.randn(67), torch.randn(67)
        assert_close(norm.layernorm_triton(*args), norm.layernorm_torch(*args))

    def test_rmsnorm_retains_mean(self):
        norm = import_module("07_rmsnorm")
        x = torch.ones(2, 67)
        x[0].zero_()
        assert_close(norm.rmsnorm_triton(x, torch.ones(67)), x)

    def test_rotary_halves_and_position_zero(self):
        rope = import_module("08_rope")
        x = torch.randn(5, 66)
        tables = rope.make_rope_tables(*x.shape)
        out = rope.rope_triton(x, *tables)
        assert_close(out[0], x[0])
        assert_close(out, rope.rope_torch(x, *tables))

    def test_swiglu_both_signs(self):
        swiglu = import_module("09_swiglu")
        gate = torch.linspace(-10., 10., 1025)
        up = torch.randn_like(gate)
        assert_close(swiglu.swiglu_triton(gate, up), swiglu.swiglu_torch(gate, up))

    def test_attention_partial_tiles_and_causal_mask(self):
        for n in (1, 31, 32, 33, 67):
            q, k, v = torch.randn(3, n, 32)
            for causal in (False, True):
                with self.subTest(n=n, causal=causal):
                    got = attention.flash_attn_triton(q, k, v, causal=causal)
                    expected = attention.flash_attn_torch(q, k, v, causal=causal)
                    assert_close(got, expected, atol=1e-4, rtol=1e-4)
