# decode-attention-benchmark

This repository asks two questions about one building block of a language model, single-token decode attention over a key-value cache: how fast should one call run on this processor, and how fast does it really run? The first answer comes from a roofline model built on the measured memory bandwidth and arithmetic rate of the machine. The second comes from timing the same call written as plain PyTorch matrix operations and through PyTorch's built-in scaled dot-product attention. The two answers are compared for cache lengths from 128 to 32768 tokens.

## Machine

The measurements are made on an 11th Gen Intel Core i5-11600K, a desktop processor with six physical cores and twelve logical processors (L1 data cache 48 KiB and L2 cache 512 KiB per core, L3 cache 12 MiB shared), under Linux in WSL2. The study concerns a processor, so it needs no GPU and none was used. The machine was in ordinary use while the measurements ran, so background load from other programs was present. The load average at the start of each run is stored in `machine.load_average_at_start`.

## Results

The numbers in this section come from the run stored in `results/`, which version 0.2.0 of the code produced.

The stored run took 34 seconds and began with a one-minute load average of 1.19. With one thread, the measured read bandwidth at 25, 50 and 75 percent of each cache was 113, 112 and 114 GB/s for L1, 101, 98.5 and 92.0 GB/s for L2 and 71.1, 54.0 and 29.6 GB/s for L3, and 20.2 GB/s for DRAM. With six threads it was 284, 285 and 209 GB/s for L1, 192, 196 and 177 GB/s for L2, 166, 135 and 102 GB/s for L3, and 26.6 GB/s for DRAM. The peak arithmetic rate was 134 GFLOP/s with one thread and 377 GFLOP/s with six threads.

These ceilings have three known weaknesses. First, the one-thread L1 values are at most 1.23 times the L2 values, which suggests that the read loop, not the cache, limits them, so they are lower bounds. Second, the six-thread L1 and L2 values are only 1.8 to 2.6 times the one-thread values; a 512 MiB sample at these rates lasts about 2 to 3 ms, so thread start-up and background load weigh on it. Third, the six-thread peak rate is only 2.8 times the one-thread rate. This run does not explain why: `effective_threads` is 5.88, so the threads were busy, and a lower all-core clock frequency, WSL2 scheduling and background load are candidates. The clock frequency was not recorded. None of the L1, L2 and peak values decides any of the 36 predictions.

The table shows 12 of the 36 configurations, including the worst ratio and the largest spread. Shape `B = 1`, `H = 32`, `D = 128`, single precision; times in milliseconds; spread is the interquartile range divided by the median.

| cache length | threads | implementation | level | predicted | measured median | spread | ratio |
|---:|---|---|---|---:|---:|---:|---:|
| 128 | 1 | plain | L3 | 0.078 | 0.146 | 61 % | 1.86 |
| 128 | 1 | sdpa | L3 | 0.078 | 0.089 | 32 % | 1.14 |
| 128 | 6 | plain | L3 | 0.031 | 0.133 | 57 % | 4.25 |
| 256 | 1 | plain | L3 | 0.284 | 0.468 | 26 % | 1.65 |
| 256 | 6 | plain | L3 | 0.082 | 0.212 | 39 % | 2.58 |
| 256 | 6 | sdpa | L3 | 0.082 | 0.120 | 46 % | 1.46 |
| 512 | 6 | sdpa | DRAM | 0.632 | 0.701 | 43 % | 1.11 |
| 2048 | 1 | plain | DRAM | 3.320 | 4.124 | 9 % | 1.24 |
| 4096 | 6 | sdpa | DRAM | 5.051 | 5.694 | 43 % | 1.13 |
| 16384 | 6 | plain | DRAM | 20.199 | 26.772 | 87 % | 1.33 |
| 32768 | 1 | sdpa | DRAM | 53.103 | 62.734 | 4 % | 1.18 |
| 32768 | 6 | sdpa | DRAM | 40.397 | 44.942 | 8 % | 1.11 |

![Roofline and predicted versus measured time](results/roofline.png)

The figure has one column per thread count. The upper panels show the roofs of the ceilings the model used and the achieved rate of every call. The lower panels show the predicted time and the measured median with its interquartile range against cache length.

**Where the model holds.** Decode attention performs about 0.5 operations per byte, far below the ridge point of this processor, so memory limits it: in every configuration the compute time of the model is 4 to 20 percent of the memory time. In this run, when the key-value cache does not fit in L3 (lengths 512 to 32768, 16.8 MB to 1.07 GB), the measured median is 1.11 to 1.45 times the prediction with one thread and 1.05 to 1.33 times with six threads. Part of the one-thread gap is the access pattern: the `matrix_vector` read family, which reads memory the way `q K^T` does, reaches only 16.6 of the 20.2 GB/s the model uses.

**Where it fails.** For lengths 128 and 256 (4.2 and 8.4 MB, inside the 12 MiB L3) the ratios range from 1.14 to 4.25. At length 128 the fixed cost of a call, which the model leaves out (12 to 61 microseconds at length one), is 20 to 43 percent of the measured time. At length 256 the one-thread calls reach only 18.0 and 19.8 GB/s, close to the 20.2 GB/s DRAM ceiling and below the 29.6 GB/s L3 ceiling measured on 9 MiB, 75 percent of L3. In this run the one-thread L3 rate falls from 71.1 GB/s at 3 MiB to 54.0 at 6 MiB and 29.6 at 9 MiB, which is consistent with part of a working set near the capacity of a cache shared with the rest of the machine being read from DRAM; a call of 8.4 MB fills 67 percent of L3. With six threads, plain gains 9 percent at length 128 (133 against 146 microseconds) and a factor of 2.2 at length 256 (212 against 468 microseconds), while the model divides the bytes by the six-thread L3 ceilings of 135 and 102 GB/s, which gives the ratios 4.25 and 2.58.

**Checks.** No check failed in this run: no call exceeded the ceiling the model used for it, and no read bandwidth rose by more than 10 percent from one working set to the next larger one. Both implementations agree with the float64 reference to within 1.7e-7 everywhere. In this run, with the order of the implementations alternating, plain is 0.4 to 24 percent slower than sdpa with one thread at all seven DRAM lengths; with spreads of up to 37 percent, one run does not establish a consistent difference. With six threads the differences change sign, from 2 percent faster to 26 percent slower, and the records involved have spreads of up to 87 percent.

## Method

1. **Cache sizes** (`machine.py`). The size of every data cache level and the number of logical processors sharing it are read from `/sys/devices/system/cpu/cpu0/cache`; the run stops if they are missing. The process is restricted to one logical processor per physical core, so `t` threads run on `t` distinct cores. The capacity reachable by `t` threads counts one instance of a private cache per thread and one instance of a shared cache.
2. **Ceilings** (`machine.py`). Each cache level is measured with working sets of 25, 50 and 75 percent of its reachable capacity, and DRAM with four times the largest cache, at least about 256 MiB. Read bandwidth is the highest of three families: a compiled Numba loop in which every thread sums its own contiguous chunk as four streams with independent accumulators, repeated `torch.sum`, and repeated `torch.mv` of the array viewed as a matrix of 128 columns, which is the access pattern of the scores `q K^T`. The loop may be slower than L1 and L2, so the rates there are lower bounds. Copy bandwidth uses `Tensor.copy_` and counts one read and one write per element. The peak arithmetic rate comes from a 2048 by 2048 single-precision matrix product; the processor time of the process divided by the wall time during it is stored as `effective_threads`. A ceiling is an upper bound, so each one is the fastest of seven samples; a bandwidth sample moves at least 512 MiB, and a peak sample is one matrix product. Everything is measured with one thread and with six threads.
3. **Model** (`model.py`). For batch `B`, heads `H`, head dimension `D`, cache length `L` and element size `s`:
   - operations: `4 B H L D + 6 B H L` (two matrix-vector products, and six operations per score for scale, maximum, subtraction, exponential, sum and division);
   - bytes: `s B H D (2 L + 2)` (keys, values, query and output, each moved once);
   - predicted time: `max(bytes / bandwidth, operations / peak)`, with the read bandwidth measured on the smallest working set that holds the bytes. A call larger than 75 percent of the reachable L3 therefore uses the DRAM ceiling. The working set of the ceiling used is stored as `ceiling_working_set_bytes`.
4. **Implementations** (`attention.py`). `plain` writes out `softmax(q K^T / sqrt(D)) V` with `matmul`, `amax`, `exp` and `sum`; `sdpa` calls `torch.nn.functional.scaled_dot_product_attention`. The shape is `B = 1`, `H = 32`, `D = 128` in single precision.
5. **Timing** (`timing.py`, `benchmark.py`). Three untimed warm-up calls, then timed calls until at least seven calls and half a second have accumulated, at most 200. The order of the two implementations alternates from one cache length to the next. The results use the median and report the quartiles and the relative interquartile range, not the best run. The same calls with a cache of length one are stored as `machine.call_overhead`; they show the fixed cost per call.
6. **Correctness** (`attention.py`). Every implementation, thread count and cache length is compared with a float64 NumPy reference, which the tests check against scalar loops. The stated tolerance is `|output - reference| <= 1e-6 + 1e-5 |reference|` elementwise. The outputs are weighted means of standard normal values and shrink as the cache grows; where they are about 0.01, the bound is about 1e-4 of the output. `run.py` exits with status 1 if any configuration is outside the tolerance.
7. **Plausibility checks** (`machine.py`, `benchmark.py`). Read bandwidth must not rise as the working set grows; a working set may read up to 10 percent faster than the next smaller one, which is treated as measurement noise. No call may run faster than the ceiling the model used for it (`ceiling_exceeded`). Violations are stored in `checks` and do not stop the run.

## Results file

`results/results.json` follows the JSON Schema in `src/decode_attention_benchmark/schema.py` and is validated before it is written. Rates are in bytes or operations per second. The top level holds `schema_version`, `created_utc`, `run_seconds`, `environment` (software versions), `settings`, `machine`, `configurations` and `checks`. `machine` holds the processor name, core counts, caches, processors used, load average, `ceilings` per thread count (peak rate and, per memory level and working set, read bandwidth of every family and copy bandwidth) and `call_overhead`. Each record in `configurations` and `call_overhead` contains:

| field | meaning |
|---|---|
| `implementation`, `threads`, `batch`, `heads`, `head_dim`, `cache_length`, `element_bytes` | the configuration |
| `operations`, `bytes`, `arithmetic_intensity` | model counts for one call |
| `memory_level`, `ceiling_working_set_bytes` | level chosen by the model and the working set its ceiling was measured on |
| `bandwidth_bytes_per_s`, `peak_operations_per_s` | the ceilings the model used |
| `memory_time_s`, `compute_time_s`, `predicted_s` | model times; the prediction is the larger one |
| `measured` | `median_s`, `p25_s`, `p75_s`, `min_s`, `max_s`, `repeats`, `relative_iqr` |
| `ratio` | measured median divided by predicted time |
| `achieved_bytes_per_s`, `achieved_operations_per_s` | model counts divided by the measured median |
| `ceiling_exceeded` | true if either achieved rate is above the ceiling the model used |
| `max_abs_error`, `within_tolerance` | comparison with the float64 reference |

## How to reproduce

```
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
python run.py
pytest
pytest -m slow
```

`python run.py` writes `results/results.json` and `results/roofline.png`; it does not change this README. The wall time of the run is stored in `run_seconds`. Options: `--quick` runs three cache lengths with fewer samples, `--threads 1 4` selects the thread counts, and `--output DIR` changes the output directory. The longest cache needs about 1 GiB of memory. The ceilings are fastest samples, but the attention timings are medians and are slowed by other load, so close heavy programs first. `pytest` checks the stored results against the current schema, so it fails until `python run.py` has been run with the current version. `pytest -m slow` runs the shortened experiment into a temporary directory.

## Limits

- One desktop processor under WSL2 and one stored run of 34 seconds at a one-minute load average of 1.19. The study was planned for an ordinary laptop processor, but no laptop was measured. The numbers describe this run on this machine only; a rerun on an idle machine may change them.
- No accelerator and no hand-written attention kernels: both implementations are PyTorch library calls, and compiled code is used only to measure bandwidth.
- The ceilings come from simple streaming kernels and library calls. Taking the fastest sample of the best family brings them close to upper bounds but does not guarantee it; the checks report when they are not.
- Background load was present, and under WSL2 the host can move virtual processors between physical cores and change the clock frequency, which is not recorded.
- Repeated calls on the same tensors keep small caches warm; in real decoding other layers evict the cache between steps.
- Single precision only, one shape, and equal numbers of query and key-value heads; grouped-query attention is not modelled.

## License

MIT; see `LICENSE`.
