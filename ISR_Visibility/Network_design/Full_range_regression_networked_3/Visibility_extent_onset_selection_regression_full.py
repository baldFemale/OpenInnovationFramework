#!/usr/bin/env python3
"""Full factorial visibility regression. Use --dry-run to check the workload first.

Keep FullRange.py and FullRange.cpp beside this script. Every independent
landscape scans all 2**N solutions for exact fitness normalization and rank.
"""
import argparse
import csv
import datetime
import fcntl
import json
import os
import pickle
import secrets
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import groupby, product
from pathlib import Path

from FullRange import build_library, load_library, run_landscape


# Manuscript design. Keep the original discrete extent and onset levels.
DIMENSIONS = (14, 18, 22)
# Preserve earlier landscape IDs and seeds. The previous grid used 9 K values
# for N=18, 13 for the retired N=27, and 11 for N=22. Give N=14 fresh IDs.
FIRST_K_BLOCK = {18: 0, 22: 9 + 13, 14: 9 + 13 + 11}
CROWD_SIZES = (100, 200, 300)
INTERVALS = (5, 10, 20)
EXTENTS = (0., .02, .04, .06, .08, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)
ONSETS = (0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290)
RULES = ("random", "soft")
LANDSCAPES = 100  # Independent landscapes per configuration by default.
LANDSCAPE_ID_STRIDE = 300  # Preserve IDs, seeded draws and optional later batches.
RESETS = 5
PERIODS = 300
GENERATIVE_SAMPLE_PERCENT = 10  # Round up to a whole number of adoption events.
GENERATIVE_HORIZON = 30
GENERATIVE_REPLICATIONS = 50

CSV_NAME = "visibility_extent_onset_selection_runs.csv"
SERIES = "adopted_solution_fitness_across_time"
FIELDS = (
    "Extent Onset SelectionRule PerformanceSelection K landscape_id landscape_repetition "
    "solver_reset N knowledge_breadth agent_num search_iteration visibility_interval "
    "breakthrough_fitness breakthrough_rank global_peak_hit unique_solution_count "
    "pairwise_diversity adopted_solution_fitness generative_potential adoption_count "
    "exposure_count first_exposure_period generative_sample_size generative_replications "
    "generative_horizon generative_sample_percent"
).split()


def configurations():
    """One zero-extent benchmark per N, K, crowd size and interval."""
    for N in DIMENSIONS:
        breadth = N // 2
        for K, m, interval, extent in product(range(breadth, N), CROWD_SIZES, INTERVALS, EXTENTS):
            treatments = product(ONSETS, RULES) if extent else [(None, "none")]
            for onset, rule in treatments:
                yield {
                    "N": N, "K": K, "agent_num": m, "knowledge_breadth": breadth,
                    "search_iteration": PERIODS, "visibility_interval": interval,
                    "Extent": extent, "Onset": onset, "SelectionRule": rule,
                    "PerformanceSelection": int(rule == "soft") if extent else None,
                    "generative_sample_percent": GENERATIVE_SAMPLE_PERCENT,
                    "generative_replications": GENERATIVE_REPLICATIONS,
                    "generative_horizon": GENERATIVE_HORIZON,
                }


def indexed_configurations():
    """Assign stable IDs before filtering by dimension or splitting into jobs."""
    treatments = 1 + (len(EXTENTS) - 1) * len(ONSETS) * len(RULES)
    cells_per_k = len(CROWD_SIZES) * len(INTERVALS) * treatments
    for n, cells in groupby(configurations(), key=lambda c: c["N"]):
        yield from enumerate(cells, start=FIRST_K_BLOCK[n] * cells_per_k)


def parse_args(fixed_n=None):
    description = __doc__ if fixed_n is None else f"Visibility regression for N={fixed_n} only."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dry-run", action="store_true", help="Print counts without compiling or simulating.")
    dimensions = DIMENSIONS if fixed_n is None else (fixed_n,)
    parser.add_argument("--n", type=int, choices=dimensions, default=fixed_n)
    parser.add_argument("--k", type=int)
    parser.add_argument("--agent-num", type=int, choices=CROWD_SIZES)
    parser.add_argument("--interval", type=int, choices=INTERVALS)
    parser.add_argument("--extent", type=float, choices=EXTENTS)
    parser.add_argument("--onset", type=int, choices=ONSETS)
    parser.add_argument("--rule", choices=(*RULES, "none"))
    parser.add_argument("--landscapes", type=int, default=LANDSCAPES,
                        help="Independent landscapes per configuration (default: %(default)s).")
    parser.add_argument("--first-repetition", type=int, default=0, help="Zero-based landscape offset.")
    parser.add_argument("--shards", type=int, default=1, help="Split filtered configurations evenly across jobs.")
    parser.add_argument("--shard", type=int, default=0, help="Zero-based job number.")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    parser.add_argument("--seed", type=int, help="Use the same seed to reproduce a batch.")
    parser.add_argument("--output", type=Path, help="New output directory, or resume an identical batch here.")
    args = parser.parse_args()
    if not (0 <= args.first_repetition < args.first_repetition + args.landscapes <= LANDSCAPE_ID_STRIDE):
        parser.error(f"Repetitions must lie in 0..{LANDSCAPE_ID_STRIDE - 1}.")
    if not 0 <= args.shard < args.shards or args.workers < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Check shard, worker count and seed.")
    return args


def selected(args):
    # Number before filtering so IDs and seeded draws are stable across disjoint jobs.
    filters = dict(N=args.n, K=args.k, agent_num=args.agent_num, visibility_interval=args.interval,
                   Extent=args.extent, Onset=args.onset, SelectionRule=args.rule)
    filters = {k: v for k, v in filters.items() if v is not None}
    matches = ((i, c) for i, c in indexed_configurations()
               if all(c[k] == v for k, v in filters.items()))
    return [(i, c) for j, (i, c) in enumerate(matches) if j % args.shards == args.shard]


def sync(file):
    file.flush()
    os.fsync(file.fileno())


def checkpoint(folder, state):
    pending = folder / "progress.json.tmp"
    with pending.open("w") as f:
        json.dump(state, f, indent=2)
        sync(f)
    pending.replace(folder / "progress.json")


def prepare(folder, args):
    settings = {k: v for k, v in vars(args).items() if k not in ("workers", "output", "dry_run", "seed")}
    settings.update(dimensions=list(DIMENSIONS), crowd_sizes=list(CROWD_SIZES), intervals=list(INTERVALS),
                    extents=list(EXTENTS), onsets=list(ONSETS), rules=list(RULES), periods=PERIODS,
                    resets=RESETS, landscape_id_stride=LANDSCAPE_ID_STRIDE, generative_horizon=GENERATIVE_HORIZON,
                    generative_replications=GENERATIVE_REPLICATIONS,
                    sample_fraction=GENERATIVE_SAMPLE_PERCENT / 100, rounding="ceil")
    path = folder / CSV_NAME
    if (folder / "progress.json").exists():
        with (folder / "progress.json").open() as f:
            state = json.load(f)
        # Older checkpoints used landscape_count for the ID spacing. The actual
        # number of repetitions is recorded separately in settings["landscapes"].
        if "landscape_count" in state["settings"]:
            state["settings"]["landscape_id_stride"] = state["settings"].pop("landscape_count")
        # Only the unchanged single-dimension jobs can resume across grid changes.
        prior = state["settings"]["dimensions"]
        if ((args.n == 18 and prior[:1] == [18]) or
                (args.n == 22 and prior == [18, 27, 22])):
            settings["dimensions"] = prior
        if state["settings"] != settings or args.seed not in (None, state["seed"]):
            raise ValueError("Settings or seed differ from this batch. Use a new --output directory.")
        if path.stat().st_size < state["offset"]:
            raise RuntimeError("CSV is shorter than the recorded checkpoint.")
        # Discard only an uncommitted tail left between the append and checkpoint.
        if path.stat().st_size > state["offset"]:
            with path.open("r+b") as f:
                f.truncate(state["offset"])
        return state

    (folder / "adoption_trajectories").mkdir(parents=True)
    with path.open("x", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        sync(f)
    state = dict(settings=settings, seed=secrets.randbits(64) if args.seed is None else args.seed,
                 completed=0, offset=path.stat().st_size)
    checkpoint(folder, state)
    return state


def save_configuration(folder, state, condition, landscape_results, first_id, first_rep):
    rows, trajectories = [], []
    for j, results in enumerate(landscape_results):
        if len(results) != RESETS:
            raise RuntimeError("Incomplete crowd results.")
        for reset, result in enumerate(results):
            ids = dict(landscape_id=first_id + j, landscape_repetition=first_rep + j, solver_reset=reset)
            trajectories.append({**ids, SERIES: result.pop(SERIES)})
            rows.append({**condition, **ids, **result})

    name = ("N_{N}_K_{K}_m_{agent_num}_interval_{visibility_interval}_"
            "extent_{Extent:.2f}_onset_{Onset}_selection_{SelectionRule}.pkl").format(**condition)
    path = folder / "adoption_trajectories" / name
    pending = path.with_suffix(".pkl.tmp")
    with pending.open("wb") as f:
        pickle.dump({**condition, "trajectories": trajectories}, f, protocol=pickle.HIGHEST_PROTOCOL)
        sync(f)
    pending.replace(path)
    with (folder / CSV_NAME).open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
        sync(f)
    state["completed"] += 1
    state["offset"] = (folder / CSV_NAME).stat().st_size
    checkpoint(folder, state)


def main(fixed_n=None):
    args = parse_args(fixed_n)
    jobs = selected(args)
    if not jobs:
        raise SystemExit("No configurations match the filters and shard.")
    total = len(jobs) * args.landscapes
    print(f"{len(jobs):,} configurations | {total:,} independent landscapes | {total * RESETS:,} crowds")
    print(f"Per configuration: {args.landscapes} landscapes x {RESETS} crowds = {args.landscapes * RESETS} rows")
    for N in DIMENSIONS:
        count = sum(c["N"] == N for _, c in jobs) * args.landscapes
        if count:
            print(f"N={N}: {count:,} landscapes x {1 << N:,} solutions = {count * (1 << N):,} evaluations")
    inactive = sum(c["Extent"] > 0 and c["Onset"] + c["visibility_interval"] > PERIODS for _, c in jobs)
    if inactive:
        print(f"NOTE: {inactive:,} positive-extent configurations have no exchange before or at period {PERIODS}.")
    if args.dry_run:
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = "full_range_results" if fixed_n is None else f"full_range_N{fixed_n}_results"
    folder = (args.output or Path(__file__).resolve().with_name(f"{prefix}_{stamp}")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".full_range.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another job is writing to this output directory.")
        run_batch(folder, args, jobs, total)


def run_batch(folder, args, jobs, total):
    state = prepare(folder, args)
    workers = min(args.workers, args.landscapes)
    threads = args.workers // workers
    print(f"Output: {folder} | seed={state['seed']} | {workers} workers, {threads} scan threads each",
          flush=True)
    if state["completed"] == len(jobs):
        print("All configurations already saved.")
        return
    initial_completed = state["completed"]
    batch_start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        library = build_library(tmp)
        with ProcessPoolExecutor(workers, initializer=load_library, initargs=(library,)) as pool:
            for index, condition in jobs[state["completed"]:]:
                started = time.monotonic()
                label = ("N={N} K={K} m={agent_num} interval={visibility_interval} "
                         "extent={Extent} onset={Onset} rule={SelectionRule}").format(**condition)
                print(f"START [{state['completed'] + 1:,}/{len(jobs):,}] {label}", flush=True)
                first_id = index * LANDSCAPE_ID_STRIDE + args.first_repetition
                futures = {
                    pool.submit(run_landscape, condition, state["seed"], first_id + j,
                                RESETS, threads): j
                    for j in range(args.landscapes)
                }
                results = [None] * args.landscapes
                for done, future in enumerate(as_completed(futures), 1):
                    results[futures[future]] = future.result()
                    if done % max(workers, 10) == 0 and done < args.landscapes:
                        print(f"RUNNING {label} | {done}/{args.landscapes} landscapes", flush=True)
                save_configuration(folder, state, condition, results, first_id, args.first_repetition)
                saved = state["completed"] * args.landscapes * RESETS
                now = time.monotonic()
                average = (now - batch_start) / (state["completed"] - initial_completed)
                print(f"SAVED {saved:,}/{total * RESETS:,} rows | {now - started:.2f}s | "
                      f"mean this job {average:.3f}s/configuration", flush=True)
    print(f"Saved {total * RESETS:,} observations to {folder / CSV_NAME}")


if __name__ == "__main__":
    main()
