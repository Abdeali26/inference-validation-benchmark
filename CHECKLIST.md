# Inference Optimization Validation Checklist

Use this checklist before shipping an ML inference optimization. An optimization is ready only when every row passes or has an explicitly accepted exception.

| Area | What to check | How to measure | Pass criteria |
| --- | --- | --- | --- |
| Correctness | Outputs match a reference implementation | `torch.testing.assert_close` vs. reference across representative and edge-case inputs | Within agreed rtol/atol on all shapes |
| Tail latency | p50 / p95 / p99 latency, not just mean | Warmup + synchronized timing; `do_bench` quantiles | Median and p95 improve or do not regress |
| Shape variance | Batch sizes, sequence lengths, ragged shapes | Sweep production shape distribution incl. non-power-of-two sizes | Correct and fast across the sweep, no cliff |
| Memory pressure | Peak memory, fragmentation, OOM headroom | Peak allocated memory at production concurrency | No OOM regression; headroom preserved |
| Cost-per-query | End-to-end cost, not only kernel time | Compute + memory + fleet utilization per query | Cost-per-query improves at target load |
| Canary / rollback | Safe rollout and reversal | Canary metrics, automatic rollback triggers, tested rollback | Canary passes; rollback rehearsed |

## Notes

- Record hardware, driver, framework, and library versions with every result.
- Benchmark on publicly available hardware when publishing numbers.
- A kernel speedup that does not move cost-per-query or tail latency is not yet a production win.
