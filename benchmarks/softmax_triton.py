"""Row-wise softmax in Triton, checked against a PyTorch reference.

Standard formulation: one program per row, numerically stable via max
subtraction. Benchmarks use triton.testing.do_bench and report median /
p95 latency. Runs only on CUDA hardware.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _softmax_kernel(x_ptr, y_ptr, x_stride, y_stride, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        exp = tl.exp(x)
        y = exp / tl.sum(exp, axis=0)
        tl.store(y_ptr + row * y_stride + cols, y, mask=mask)


def softmax_triton(x):
    assert x.is_cuda and x.ndim == 2, "expected a 2D CUDA tensor"
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)
    _softmax_kernel[(n_rows,)](x, y, x.stride(0), y.stride(0), n_cols, BLOCK=block)
    return y


def check_correctness():
    torch.manual_seed(0)
    for shape in [(128, 512), (1024, 1024), (37, 1000), (4096, 2048)]:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(softmax_triton(x), torch.softmax(x, dim=-1), rtol=1e-5, atol=1e-6)
        print(f"correctness OK for shape {shape}")


def benchmark():
    for shape in [(1024, 1024), (4096, 2048), (8192, 4096)]:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        ms = triton.testing.do_bench(lambda: softmax_triton(x), quantiles=[0.5, 0.95])
        ref_ms = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1), quantiles=[0.5, 0.95])
        print(f"shape={shape} triton median={ms[0]:.4f} ms p95={ms[1]:.4f} ms | torch median={ref_ms[0]:.4f} ms p95={ref_ms[1]:.4f} ms")


def main():
    if triton is None:
        raise SystemExit("Triton is not installed; run: pip install triton")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark needs a GPU.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    check_correctness()
    benchmark()


if __name__ == "__main__":
    main()
