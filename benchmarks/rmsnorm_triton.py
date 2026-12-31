"""Row-wise RMSNorm in Triton, checked against a PyTorch reference.

One program per row: y = x * rsqrt(mean(x^2) + eps) * weight.
Benchmarks use triton.testing.do_bench and report median / p95 latency.
Runs only on CUDA hardware.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, x_stride, y_stride, n_cols, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / n_cols
        y = x * tl.rsqrt(ms + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * y_stride + cols, y * w, mask=mask)


def rmsnorm_triton(x, weight, eps=1e-6):
    assert x.is_cuda and x.ndim == 2, "expected a 2D CUDA tensor"
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)
    _rmsnorm_kernel[(n_rows,)](x, weight, y, x.stride(0), y.stride(0), n_cols, eps, BLOCK=block)
    return y


def rmsnorm_reference(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def check_correctness():
    torch.manual_seed(0)
    for shape in [(128, 512), (1024, 1024), (37, 1000), (64, 768), (4096, 2048)]:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        w = torch.randn(shape[1], device="cuda", dtype=torch.float32)
        torch.testing.assert_close(rmsnorm_triton(x, w), rmsnorm_reference(x, w), rtol=1e-5, atol=1e-6)
        print(f"correctness OK for shape {shape}")


def benchmark():
    for shape in [(1024, 1024), (4096, 2048), (8192, 4096), (128, 1000)]:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        w = torch.randn(shape[1], device="cuda", dtype=torch.float32)
        ms = triton.testing.do_bench(lambda: rmsnorm_triton(x, w), quantiles=[0.5, 0.95])
        ref_ms = triton.testing.do_bench(lambda: rmsnorm_reference(x, w), quantiles=[0.5, 0.95])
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
