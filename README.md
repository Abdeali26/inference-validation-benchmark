# inference-validation-benchmark

Reproducible benchmarks and a validation checklist for ML inference optimizations — from kernel speedup to fleet savings. This repository collects a practical, hardware-agnostic way to decide whether an inference optimization is actually ready to ship: not just faster in a microbenchmark, but correct, robust across input shapes, and cheaper per query in production.

## Checklist

Before shipping an inference optimization, validate:

- [ ] **Correctness** — outputs match a reference implementation within an agreed numerical tolerance across representative and edge-case inputs.
- [ ] **Tail latency** — p50, p95, and p99 latency improve (or at least do not regress), not just mean latency.
- [ ] **Shape variance** — performance and correctness hold across the range of batch sizes, sequence lengths, and input shapes seen in production, including ragged/uneven shapes.
- [ ] **Memory pressure** — peak memory, fragmentation, and behavior under memory pressure are measured; no OOM regressions at production concurrency.
- [ ] **Cost-per-query** — end-to-end cost per query (compute, memory, and fleet utilization) improves, not only kernel time.
- [ ] **Canary / rollback** — the change is rolled out behind a canary with clear success metrics, automatic rollback triggers, and a tested rollback path.

## Benchmarks

- Triton kernels on public hardware — coming soon. Benchmarks will be reproducible on publicly available hardware with documented shapes, tolerances, and measurement methodology.

## Talk / Article

- Link placeholder: talk / article coming soon.
