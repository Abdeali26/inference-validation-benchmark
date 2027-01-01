# Contributing

Thanks for helping make inference claims easier to check. Small, focused changes are best.

## Good contributions

- A new benchmark that checks correctness before speed
- A fix for a shape, dtype, or hardware case that fails today
- Clearer docs, examples, or checklist items
- A reproducible result report on public hardware

## Before you open a pull request

1. Open an issue first for a new benchmark, so we can agree on what it should measure.
2. Keep the change small and explain the problem it solves.
3. Run the benchmark you touched and paste the command you used.
4. Report hardware, driver, PyTorch and Triton versions, shapes, and dtype.
5. Include correctness (max error and tolerance) next to any speedup.

## Rules for numbers

- Public, reproducible numbers only. No internal or proprietary fleet data.
- Always show the baseline next to the optimized result.
- Report median and tail latency, not only the best run.
- Say what got worse, not only what got better.

## Style

- Keep scripts runnable from the command line with `--help`.
- Prefer plain Python and clear names over clever code.
- Update the README benchmark table when you add a benchmark.
