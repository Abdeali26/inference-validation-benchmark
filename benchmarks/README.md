# Benchmarks

Reproducible microbenchmarks for ML inference kernels, with correctness checked against a reference implementation before any timing number is reported.

## Public hardware note

All benchmarks in this directory are intended to run on publicly available hardware (for example, a consumer or cloud GPU) with public software stacks (PyTorch and Triton). No proprietary or internal data, models, or code are used. Always record the GPU model, driver, PyTorch version, and Triton version alongside any result you publish, since numbers are not comparable across hardware or versions.

## How to run

Requirements: Python 3.10+, PyTorch with CUDA support, and Triton.

```bash
pip install torch triton
python benchmarks/softmax_triton.py
```

If CUDA is not available, the script exits with a clear message instead of producing misleading numbers.

## Correctness vs. reference

Every kernel is first compared against a straightforward PyTorch reference implementation on the same inputs (for example, `torch.softmax` for the softmax kernel). The check uses `torch.testing.assert_close` with explicit tolerances and covers multiple shapes, including non-power-of-two sizes. Timing only runs after correctness passes.

## Reporting: median and p95

Report median and p95 latency, not just the mean or the best run:

- **Median** reflects typical performance and is robust to outliers.
- **p95** reflects tail behavior, which is what production SLOs usually constrain.

Use a warmup phase, synchronize before and after timing, and run enough repetitions that the median is stable. Triton's `triton.testing.do_bench` harness handles warmup and synchronization and can return quantiles directly. Report the input shapes, dtype, and hardware with every number.
