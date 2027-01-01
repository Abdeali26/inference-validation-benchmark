# inference-validation-benchmark

Reproducible benchmarks and a validation checklist for ML inference optimizations — from a faster kernel to a cheaper, reliable service.

## The problem

An optimization can look great in a microbenchmark and still fail in production. It may be wrong on edge cases, slow on real input shapes, unstable under load, or too small a win to change cost per query.

This repo helps you answer one question before you ship:

> Is this optimization correct, robust, and actually worth it?

## Benchmarks

| Benchmark | Question it answers | What it reports | Where |
| --- | --- | --- | --- |
| Triton softmax vs. PyTorch | Is the custom kernel correct and faster? | Max absolute error; median and p95 latency (ms); speedup | [`benchmarks/softmax_triton.py`](benchmarks/softmax_triton.py) |
| Validation checklist | Is the win real end to end, and safe to ship? | Correctness, latency, throughput, memory, cost, and rollout checks | [`CHECKLIST.md`](CHECKLIST.md) |

No results are claimed here. Run the benchmark on your own hardware and report what you measured. See [`benchmarks/README.md`](benchmarks/README.md) for how the softmax benchmark works.

## Quick start

You need a CUDA-capable GPU, PyTorch, and Triton.

```bash
git clone https://github.com/Abdeali26/inference-validation-benchmark.git
cd inference-validation-benchmark
pip install torch triton

python benchmarks/softmax_triton.py --help
python benchmarks/softmax_triton.py --rows 4096 --cols 1024
```

Start with correctness. A fast but wrong kernel is not an optimization.

## Validation checklist

Before shipping, work through [`CHECKLIST.md`](CHECKLIST.md). In short:

- [ ] Correctness checked against a reference, including edge-case shapes
- [ ] Latency measured end to end, not only in the kernel
- [ ] Median and tail latency reported, with warmup and enough repetitions
- [ ] Throughput and memory checked at realistic batch sizes
- [ ] Cost impact estimated with stated assumptions
- [ ] Rollback plan and monitoring in place

## Reporting results

A useful report names:

- hardware, driver, framework, and library versions
- model, precision, batch size, and input shapes
- baseline and optimized numbers, with median and tail latency
- correctness tolerance and worst observed error
- anything that did not improve, or got worse

Please do not report internal or proprietary fleet numbers. Public, reproducible numbers only.

## Contributing and roadmap

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Planned work lives in [`ROADMAP.md`](ROADMAP.md).

## Citation

If this repo helps your work, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

MIT. See [`LICENSE`](LICENSE).
