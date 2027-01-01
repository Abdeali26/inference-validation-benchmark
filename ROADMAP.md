# Roadmap

A short, honest list of what comes next. Order may change as people use the repo.

## Now

- [x] Softmax kernel benchmark (correctness, median/p95 latency, speedup)
- [x] Validation checklist from kernel win to fleet cost
- [x] Citation file and contribution guide

## Next

- [ ] More kernel benchmarks (for example matmul and fused attention patterns)
- [ ] A shared result-report template (hardware, versions, shapes, error, latency)
- [ ] Example reports on public hardware, with commands to reproduce them
- [ ] Tests that run the correctness checks on small shapes

## Later

- [ ] End-to-end serving benchmark (throughput and tail latency under load)
- [ ] Cost-per-query worked example with stated assumptions
- [ ] Guidance for other accelerators and frameworks

## Non-goals

- Claiming speedups without a baseline and a correctness check
- Publishing internal or proprietary fleet numbers
- A large framework — small, readable scripts win

Want something here? Open an issue. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
