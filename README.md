# inference-validation-benchmark

Reproducible benchmarks and a validation checklist for ML inference optimizations — from a faster kernel to a cheaper, reliable service.

## The problem

An optimization can look great in a microbenchmark and still fail in production. It may be wrong on edge cases, slow on real input shapes, unstable under load, or too small a win to change cost per query.

This repo helps you answer one question before you ship:

> Is this optimization correct, robust, and actually worth it?

## What is here

| Benchmark | Question it answers | Report | Script |
| --- | --- | --- | --- |
| Kernel latency | Is the kernel faster, and by how much at p50/p99? | Baseline vs. optimized latency, speedup, hardware, shapes | [`benchmarks/kernel_latency.py`](benchmarks/kernel_latency.py) |
| End-to-end latency | Does the gain survive the full request path? | p50/p99 latency, throughput, batch and sequence settings | [`benchmarks/e2e_latency.py`](benchmarks/e2e_latency.py) |
| Numerical correctness | Does the output still match the reference? | Max/mean error, tolerance, failing shapes | [`benchmarks/correctness.py`](benchmarks/correctness.py) |
| Cost per query | Does the speedup reduce serving cost? | Cost before/after, utilization, assumptions | [`benchmarks/cost_model.py`](benchmarks/cost_model.py) |

No results are claimed here. Run the benchmarks on your own hardware and report what you measured.

## Quick start

```bash
git clone https://github.com/Abdeali26/inference-validation-benchmark.git
cd inference-validation-benchmark
pip install -r requirements.txt

python benchmarks/kernel_latency.py --help
python benchmarks/correctness.py --help
python benchmarks/e2e_latency.py --help
python benchmarks/cost_model.py --help
```

Start with correctness. A fast but wrong kernel is not an optimization.

## Validation checklist

Before shipping, work through [`CHECKLIST.md`](CHECKLIST.md). In short:

- [ ] Correctness checked against a reference, including edge-case shapes
- [ ] Latency measured end to end, not only in the kernel
- [ ] p50 and p99 reported, with warmup and enough repetitions
- [ ] Throughput and memory checked at realistic batch sizes
- [ ] Cost impact estimated with stated assumptions
- [ ] Rollback plan and monitoring in place

## Reporting results

A useful report names:

- hardware, driver, framework, and library versions
- model, precision, batch size, and input shapes
- baseline and optimized numbers, with p50/p99 where relevant
- correctness tolerance and worst observed error
- anything that did not improve, or got worse

Please do not report internal or proprietary fleet numbers. Public, reproducible numbers only.

## Contributing and roadmap

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Planned work lives in [`ROADMAP.md`](ROADMAP.md).

## Citation

If this repo helps your work, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

MIT. See [`LICENSE`](LICENSE).
