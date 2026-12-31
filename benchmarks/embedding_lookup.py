"""Embedding lookup (gather) in Triton vs. torch.nn.functional.embedding.

One program per token id copies the corresponding embedding row.
Benchmarks use triton.testing.do_bench and report median / p95 latency.
Runs only on CUDA hardware.
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _embedding_kernel(ids_ptr, table_ptr, out_ptr, table_stride, out_stride, dim, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = tl.load(ids_ptr + row)
        cols = tl.arange(0, BLOCK)
        mask = cols < dim
        vals = tl.load(table_ptr + token * table_stride + cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * out_stride + cols, vals, mask=mask)


def embedding_triton(ids, table):
    assert ids.is_cuda and table.is_cuda, "expected CUDA tensors"
    n_tokens = ids.numel()
    dim = table.shape[1]
    out = torch.empty((n_tokens, dim), device=table.device, dtype=table.dtype)
    block = triton.next_power_of_2(dim)
    _embedding_kernel[(n_tokens,)](ids, table, out, table.stride(0), out.stride(0), dim, BLOCK=block)
    return out


def check_correctness():
    torch.manual_seed(0)
    # (vocab, dim, n_tokens); includes non-power-of-two dims and token counts.
    for vocab, dim, n_tokens in [(1000, 128, 37), (32000, 1024, 1024), (50257, 768, 1000), (128256, 4096, 128)]:
        table = torch.randn(vocab, dim, device="cuda", dtype=torch.float32)
        ids = torch.randint(0, vocab, (n_tokens,), device="cuda")
        torch.testing.assert_close(embedding_triton(ids, table), F.embedding(ids, table), rtol=0, atol=0)
        print(f"correctness OK for vocab={vocab} dim={dim} tokens={n_tokens}")


def benchmark():
    for vocab, dim, n_tokens in [(32000, 1024, 1024), (128256, 4096, 4096), (50257, 768, 1000)]:
        table = torch.randn(vocab, dim, device="cuda", dtype=torch.float32)
        ids = torch.randint(0, vocab, (n_tokens,), device="cuda")
        ms = triton.testing.do_bench(lambda: embedding_triton(ids, table), quantiles=[0.5, 0.95])
        ref_ms = triton.testing.do_bench(lambda: F.embedding(ids, table), quantiles=[0.5, 0.95])
        print(f"vocab={vocab} dim={dim} tokens={n_tokens} triton median={ms[0]:.4f} ms p95={ms[1]:.4f} ms | torch median={ref_ms[0]:.4f} ms p95={ref_ms[1]:.4f} ms")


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
