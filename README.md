# decode-attention-benchmark

How fast should one step of decode attention run on a processor, and how fast does it really run?

When a language model writes text, every new token compares its query with all keys and values stored so far. This repository predicts the time of that step from the memory bandwidth and arithmetic rate of the machine (a roofline model), measures it with PyTorch, and explains the difference.

![Roofline and predicted versus measured time](results/roofline.png)

Top: the measured limits of the machine and the rate of every call. Bottom: predicted time (line) and measured median with quartiles (bars).

## Results

Intel Core i5-11600K (six cores, 12 MiB L3 cache), Linux under WSL2, single precision, 32 heads of dimension 128. `plain` is the formula written with matrix operations, `sdpa` is PyTorch's built-in function. Times are medians in milliseconds; spread is the interquartile range divided by the median; the ratio is measured divided by predicted time.

| cache length | threads | implementation | data in | predicted | measured | spread | ratio |
|---:|---:|---|---|---:|---:|---:|---:|
| 128 | 1 | sdpa | L3 | 0.078 | 0.089 | 32 % | 1.14 |
| 128 | 6 | plain | L3 | 0.031 | 0.133 | 57 % | 4.25 |
| 256 | 1 | plain | L3 | 0.284 | 0.468 | 26 % | 1.65 |
| 256 | 6 | sdpa | L3 | 0.082 | 0.120 | 46 % | 1.46 |
| 512 | 6 | sdpa | DRAM | 0.632 | 0.701 | 43 % | 1.11 |
| 2048 | 1 | plain | DRAM | 3.320 | 4.124 | 9 % | 1.24 |
| 16384 | 6 | plain | DRAM | 20.199 | 26.772 | 87 % | 1.33 |
| 32768 | 1 | sdpa | DRAM | 53.103 | 62.734 | 4 % | 1.18 |
| 32768 | 6 | sdpa | DRAM | 40.397 | 44.942 | 8 % | 1.11 |

All 36 configurations are in `results/results.json`.

- **Memory is the limit.** Decode attention does about 0.5 operations per byte. In every configuration the predicted compute time is about 20 percent of the predicted memory time or less.
- **The model is good for long caches.** When the data does not fit in the L3 cache (512 tokens and more), the measured time is 1.05 to 1.45 times the prediction.
- **It is too optimistic for short caches.** At 128 and 256 tokens the ratio goes up to 4.25. At 128 tokens the model misses the fixed cost of a call: with one thread it accounts for about 90 percent of the gap for `plain` and all of it for `sdpa`, with six threads for a little more than half. At 256 tokens one thread reads at 18 to 20 GB/s, which is the speed of DRAM, although the data would fit in L3. Other programs share that cache, which may be the reason; this was not tested.
- **The built-in function is mostly faster.** `sdpa` beats `plain` in 17 of 18 pairs: up to 2.5 times at 128 tokens, where its smaller fixed cost counts, and at most 1.3 times from 512 tokens on. Seven of these wins are below 10 percent.
- **More threads help little on this machine.** Six threads raise the DRAM bandwidth only from 20.2 to 26.6 GB/s, and long caches run only 1.3 to 1.7 times faster.

## Method

1. **Ceilings** (`machine.py`): read bandwidth at 25, 50 and 75 percent of each cache level and in DRAM, and the rate of a large matrix product, with one and six threads. Each ceiling is the fastest of seven samples.
2. **Model** (`model.py`): predicted time = max(bytes / bandwidth, operations / peak rate). The bandwidth is the one measured on the smallest working set that holds the data. For batch `B`, heads `H`, head dimension `D`, cache length `L` and element size `s`, one call moves `s B H D (2 L + 2)` bytes and needs `4 B H L D + 6 B H L` operations.
3. **Measurement** (`timing.py`, `benchmark.py`): three warm-up calls, then timed calls for half a second, at least seven and at most 200; the median is reported, not the best run.
4. **Checks**: both implementations are compared with a double-precision NumPy reference (tolerance `1e-6 + 1e-5 |reference|`), and no median may be faster than the ceiling used to predict it.

## How to reproduce

```
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
python run.py
pytest
```

`python run.py` writes `results/results.json` and `results/roofline.png`. It takes under one minute (34 seconds in the stored run) and between 1 and 2 GiB of memory. The fields of the results file are described in `src/decode_attention_benchmark/schema.py`. Use `--quick` for a short run, which writes to `results/quick/`, and `pytest -m slow` for the end-to-end test.

## Limits

- One run on one desktop processor, with other programs open. The spread is above 25 percent in 16 of 36 configurations, so small differences mean nothing.
- The ceilings are measured, not strict limits: single calls beat the prediction by up to 18 percent, medians never do.
- No GPU and no hand-written kernels.
- WSL2 decides which physical cores run the threads, so the six-thread ceilings are probably too low.
- The L1 and L2 bandwidths are lower bounds, because the read loop may be slower than the cache. No prediction depends on them.
- Repeated calls keep the data in the cache; in a real model other layers would push it out.

## License

MIT, see `LICENSE`.
