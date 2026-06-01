# Run the Triton kernels on an Apple Silicon Mac via a native linux/arm64
# container. Triton ships a manylinux aarch64 wheel, so this needs NO x86
# emulation — pip pulls the ARM Linux wheel directly.
#
# There's still no NVIDIA GPU, so kernels can't be *GPU-compiled*. But with
# TRITON_INTERPRET=1 (set in run_in_docker.sh) every @triton.jit kernel runs
# in Triton's CPU interpreter, so the test harness actually executes the
# Triton path and checks it against the PyTorch reference.
FROM python:3.12-slim

# libgomp1 is needed by some torch/triton ops (OpenMP runtime)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch numpy triton

# fail the build early if triton can't even import on this arch
RUN python -c "import triton, torch; print('OK triton', triton.__version__, '| torch', torch.__version__)"

WORKDIR /work
CMD ["bash"]
