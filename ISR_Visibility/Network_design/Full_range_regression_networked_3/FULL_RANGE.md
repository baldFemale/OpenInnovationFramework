# Full-range visibility regression

Use `Visibility_extent_onset_selection_regression_full.py` with `FullRange.py` and `FullRange.cpp` in this folder. The job compiles the numerical routines once with `c++` (override with `CXX`). Use Python 3.9+, NumPy 1.20+, a C++17 compiler and macOS or Linux. The existing runner and its Slurm file remain independent.

## Run the two additional problem sizes

Use the fixed-dimension scripts for N = 14 and N = 22. Each covers its full grid and skips N = 18. Keep the two Python entry points, shared Python runner, `FullRange.py`, `FullRange.cpp`, `slurm_full`, `slurm_N14` and `slurm_N22` together. Run from this directory.

```bash
python3 -B Visibility_extent_onset_selection_regression_N14.py --dry-run
python3 -B Visibility_extent_onset_selection_regression_N22.py --dry-run
```

Submit each dimension as a separate Slurm job. Each requests one task, 100 CPUs, 200 GB and a 72-hour limit.

```bash
sbatch slurm_N14
sbatch slurm_N22
```

The default result folders begin with `full_range_N14_results_` and `full_range_N22_results_`. The original baseline runner remains separate. Running the combined `_full.py` file without arguments includes the N = 18 baseline and starts 81,891 configurations.

## Workload

All three sizes use exactly half the dimensions for each solver's knowledge and K from N/2 through N − 1. Every configuration uses **100 independent landscapes and five fresh crowds per landscape** by default. Only these five crowds share a landscape. This gives 500 rows per configuration and 300 periods per crowd.

| N | K | Known dimensions | Solutions per landscape | Configurations | Landscapes | Crowd runs |
|---|---|---|---|---|---|---|
| 14 | 7–13 | 7 | 16,384 | 21,231 | 2,123,100 | 10,615,500 |
| 18 | 9–17 | 9 | 262,144 | 27,297 | 2,729,700 | 13,648,500 |
| 22 | 11–21 | 11 | 4,194,304 | 33,363 | 3,336,300 | 16,681,500 |

The two new runs together cover 54,594 configurations and 27,297,000 crowds. The N = 18 row describes the combined runner's design. Verify coverage before pooling previously collected baseline data, since the original Python script used a different grid and sampling settings.

## Assess runtime

To finish a complete dimension within 72 hours, the average wall time per configuration including overhead must stay below **12.21 seconds for N = 14** or **7.77 seconds for N = 22**. Each `SAVED` log entry reports the running mean for the current invocation, including compilation and checkpoint writes. A pilot spread over all K values gives a better indication than timing the first few low-K configurations.

These optional pilot jobs use the same 100 landscapes and five resets per configuration as production. They select 13 and 19 configurations, respectively, covering every K, all three crowd sizes and intervals, and both ordering rules. Keep pilot results separate from the full runs to avoid double counting.

```bash
sbatch slurm_N14 --shards 1751 --shard 139 --seed 42 --output pilot14
sbatch slurm_N22 --shards 1751 --shard 139 --seed 42 --output pilot22
```

Python controls the grid, draws, event sampling, repetitions, parallel workers, normalization and output. C++ performs local search, peer screening, continuations and exact rank calculations. The job compiles once. The worker count defaults to the Slurm CPU allocation or four locally.

For a single-worker computation estimate, run the following command on the intended hardware. Each repeat samples one visibility condition for every combination of K, crowd size and visibility interval, then runs all five crowds on one independent landscape. The projected 100-worker time assumes ideal scaling and excludes file writes, scheduling and worker synchronization.

```bash
python3 -B benchmark_full_range.py --project-runtime --repeats 3 --seed 42
```

The optional checker uses the original Python classes. The benchmark compares Python/NumPy and C++ on identical draws at both K endpoints for N = 14 and N = 22. The last command isolates the exhaustive scan only.

```bash
python3 -B check_full_range.py
python3 -B benchmark_full_range.py --repeats 2
python3 -B benchmark_full_range.py --repeats 2 --rule soft
python3 -B benchmark_full_range.py --project-scans --repeats 5
```

## Split or resume a run

If a single job is too close to its time limit, the following optional array divides N = 22 into four disjoint parts, with one task active at a time. Use it in place of the single N = 22 job.

```bash
RESULTS_ROOT=batch22 sbatch --array=0-3%1 slurm_N22 --seed 42
```

Use a separate output folder per job. Resume from the last saved configuration by repeating the same settings with `--output` pointing to the previous folder. For an array, reuse the same `RESULTS_ROOT` and array size. The seed is stored in `progress.json`. Single-dimension N = 18 and N = 22 checkpoints keep their existing landscape IDs and seeded draws. Start a fresh folder for the revised combined grid. To resume an older 300-landscape job, specify `--landscapes 300`.

N = 14 uses a new range of IDs. Each configuration has a block of 300 possible IDs and the default run uses repetitions 0–99. To add independent batches, use the same seed and `--first-repetition 100` or `--first-repetition 200` in separate output folders. Count unique landscape IDs when checking coverage because IDs have gaps.

## Measurement and analysis

- The original discrete extents and onsets are listed at the top of the runner. Each N, K, crowd size (100, 200, 300) and interval (5, 10, 20) has one zero-extent benchmark and 14 positive extents × 12 onsets × 2 rules. Zero extent leaves onset and performance selection undefined. The interval is inactive in this benchmark.
- Exchanges follow local search at onset + interval, then every interval through period 300. Onset 290 and interval 20 yield **no exposure**. Across the combined grid, these 2,268 positive-extent configurations retain their assigned treatments, with `exposure_count=0` and a blank first exposure. Distinguish assigned visibility from realized exposure in the analysis.
- Random screening draws a fresh order per receiver. Soft prioritization ranks the same fixed contributors by objective fitness, using one common random tie order per exchange. Both use a frozen snapshot and stop at the first strict perceived improvement.
- The runner samples ⌈adoptions / 10⌉ events uniformly without replacement per crowd. Rounding up keeps at least one event for every adopting crowd. Each sampled event has 50 independent 30-step continuations using the receiver's domain and no further peer exposure. The starting state counts toward best fitness. Mean adopted fitness uses all events. Both adoption-based outcomes are missing when no one adopts.
- Each NK row uses a random key and the bits of its own dimension and K dependencies to generate a repeatable pseudorandom contribution on demand. This changes the random number generator relative to the original precomputed tables. Search uses raw contributions. A complete scan gives the minimum, maximum and count strictly above each crowd's best final fitness. The same positive linear normalization applies to all solutions, preserving ranks. Gains are divided by the fitness range. Global peak hits describe final holdings.
- The CSV retains the original fields and adds sampling percentage, realized sample size, continuations and continuation horizon. Every configuration has a separate trajectory pickle. The original two-batch merger and R Markdown checks assume the old grid. For disjoint parts, concatenate CSVs with one header and check uniqueness of `(landscape_id, solver_reset)`. Include N, crowd size and interval in coverage checks. Absolute ranks have different ranges across N.
