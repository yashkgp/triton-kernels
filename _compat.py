"""tiny import shim so the lesson files parse without triton installed.

triton has no macOS wheels — on this arm64 mac, `import triton` fails. but i
still want the @triton.jit decorator to be valid syntax so the files can be
imported and the pytorch reference impls can run. on a linux+cuda box this
file is a no-op: real triton wins.

the trick: when triton isn't available, replace `triton` and `tl` with a stub
that returns itself for any attribute access, and makes `@triton.jit` a pass-
through decorator. function bodies inside @triton.jit never execute locally
(they'd be nonsense without a gpu) — the launcher path is gated on
TRITON_AVAILABLE.
"""

import os

import torch

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if not INTERPRET and torch.cuda.is_available() else "cpu"

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    TRITON_AVAILABLE = INTERPRET or DEVICE == "cuda"
except ImportError:
    TRITON_AVAILABLE = False

    class _Stub:
        # supports both `@triton.jit` and `@triton.jit(...)` decorator forms
        def jit(self, fn=None, **kwargs):
            if fn is None:
                return lambda f: f
            return fn

        # implement cdiv for real — launchers call it even when only the
        # reference path runs, to print the intended grid shape
        def cdiv(self, a, b):
            return (a + b - 1) // b

        def __getattr__(self, name):
            return self

        def __call__(self, *a, **kw):
            return self

        def __getitem__(self, key):
            return self

    triton = _Stub()
    tl = _Stub()
