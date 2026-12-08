#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author : Junyi
"""Generate run-level data for the full-factorial exemplar-provision regressions.

Panel A uses panel_A == 1 (searching apart plus immediate, random provision).
Use z and z_squared for negative rank and dispersion, Extent for orientation.
Panel B uses positive exemplar_count, onset_100 and onset_100_squared, with
extent and selection fixed effects. Panel C uses positive exemplar_count and
PerformanceSelection (random = 0), with extent and onset fixed effects.
All panels include K fixed effects and cluster standard errors by landscape_id.

Extent is the fraction of the 100 eligible exemplars provided. z is
log(1 + Extent / 0.01), and Onset is in search periods. global_peak_discovery
is a final-state indicator; its mean is the probability of identifying the peak.
The rank and peak outcomes include all runs. Orientation is missing when
recipients adopt no exemplars.
"""
import csv
import datetime
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from Crowd import Crowd
from Landscape import Landscape


def seed_stage(simulation_seed, K, landscape_index, solver_reset, stage):
    """Use the same stage seeds as the three exemplar experiments."""
    seed = int(np.random.SeedSequence(
        [simulation_seed, K, landscape_index, solver_reset, stage]
    ).generate_state(1)[0])
    np.random.seed(seed)
    random.seed(seed)


def generate_pool(landscape, N, K, agent_num, breadth, horizon, landscape_index, solver_reset):
    """Keep the first agent_num distinct non-peak states from independent prior searches."""
    ranks_by_state = {}
    for _ in range(101):  # Same initial batch and replacement limit as Extent.
        candidates = Crowd(N=N, agent_num=agent_num - len(ranks_by_state),
                           knowledge_breadth=breadth, landscape=landscape)
        for _ in range(horizon):
            candidates.search()
        for candidate in candidates.agents:
            state = tuple(candidate.state)
            if state in ranks_by_state:
                continue
            rank = landscape.query_fitness_rank(state=candidate.state)
            if rank != 1:
                ranks_by_state[state] = rank
        if len(ranks_by_state) == agent_num:
            return ranks_by_state
    raise RuntimeError(f"Generated {len(ranks_by_state)} of {agent_num} distinct non-peak exemplars "
                       f"(K={K}, landscape={landscape_index}, reset={solver_reset}, breadth={breadth}).")


def search_recipients(landscape, N, K, agent_num, knowledge_breadth, search_iteration,
                      visibility_interval, landscape_index, solver_reset, simulation_seed,
                      visible_pool, onset):
    seed_stage(simulation_seed, K, landscape_index, solver_reset, 2)
    crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth, landscape=landscape)
    seed_stage(simulation_seed, K, landscape_index, solver_reset, 4)
    # Periods are one-based. The first exposure follows local search at onset + interval.
    next_exposure = search_iteration + 1 if onset is None else onset + visibility_interval
    for period in range(1, search_iteration + 1):
        crowd.search()
        if period == next_exposure:
            crowd.solution_pool = [list(state) for state in visible_pool]
            np.random.shuffle(crowd.solution_pool)
            crowd.learn_from_visible_pool()
            next_exposure += visibility_interval

    best_rank = min(landscape.query_fitness_rank(state=agent.state) for agent in crowd.agents)
    adopted_fitness = crowd.adopted_solution_fitness_history
    return {
        "breakthrough_rank": best_rank,
        "negative_rank": -best_rank,
        "global_peak_discovery": int(best_rank == 1),
        "pairwise_diversity": crowd.calculate_pairwise_solution_distance(),
        "adopted_solution_fitness": float(np.mean(adopted_fitness)) if adopted_fitness else np.nan,
    }


def simulate_landscape(landscape_index, *, N, K, agent_num, knowledge_breadth, sender_knowledge_breadth,
                       search_iteration, exemplar_search_iteration, exemplar_counts, onsets,
                       visibility_interval, solver_reset_num, simulation_seed):
    """Run every design cell on the same landscape and matched recipient initializations."""
    if not 1 <= agent_num < 2**N:
        raise ValueError("The candidate pool must fit within the non-peak binary configurations.")
    if not 0 <= K < N or not 1 <= sender_knowledge_breadth <= N or not 1 <= knowledge_breadth <= N:
        raise ValueError("Check K and the two knowledge breadths against N.")
    if min(search_iteration, exemplar_search_iteration, visibility_interval, solver_reset_num) < 1:
        raise ValueError("Search horizons, interval and number of resets must be positive.")
    if len(set(exemplar_counts)) != len(exemplar_counts) or any(
        not isinstance(k, (int, np.integer)) or not 0 <= k <= agent_num for k in exemplar_counts
    ):
        raise ValueError("Exemplar counts must be distinct integers between zero and the pool size.")
    if len(set(onsets)) != len(onsets) or any(
        not isinstance(t, (int, np.integer)) or not 0 <= t <= search_iteration - visibility_interval for t in onsets
    ):
        raise ValueError("Each onset must be a distinct integer that allows at least one exposure.")

    seed_stage(simulation_seed, K, landscape_index, 0, 0)
    landscape = Landscape(N=N, K=K)
    # K is in [0, N-1]. Conditions and solver resets on this landscape share one cluster.
    landscape_id = landscape_index * N + K
    rows = []
    for solver_reset in range(solver_reset_num):
        seed_stage(simulation_seed, K, landscape_index, solver_reset, 1)
        ranks = generate_pool(landscape, N, K, agent_num, sender_knowledge_breadth,
                              exemplar_search_iteration, landscape_index, solver_reset)
        states = list(ranks)
        seed_stage(simulation_seed, K, landscape_index, solver_reset, 3)
        common_order = [states[i] for i in np.random.permutation(agent_num)]
        # The common permutation also breaks ties consistently across top-k cutoffs.
        best_first = sorted(common_order, key=ranks.__getitem__)

        for count in exemplar_counts:
            extent = count / agent_num
            z = np.log1p(extent / 0.01)
            random_pool = tuple(common_order[:count])
            top_states = set(best_first[:count])
            # Restore the common order before shuffling at each presentation.
            ranked_pool = tuple(state for state in common_order if state in top_states)
            # Searching apart occurs once per reset; onset and rule are undefined there.
            provision_rules = ((0, random_pool), (1, ranked_pool)) if count else ((None, ()),)
            scheduled_onsets = onsets if count else (None,)
            for onset in scheduled_onsets:
                onset_100 = onset / 100 if onset is not None else None
                outcomes_by_pool = {}
                for rule, visible_pool in provision_rules:
                    # Identical subsets, including full provision, have identical outcomes.
                    if visible_pool not in outcomes_by_pool:
                        outcomes_by_pool[visible_pool] = search_recipients(
                            landscape, N, K, agent_num, knowledge_breadth, search_iteration,
                            visibility_interval, landscape_index, solver_reset, simulation_seed,
                            visible_pool, onset,
                        )
                    rows.append({
                        "exemplar_count": count, "Extent": extent, "z": z, "z_squared": z**2,
                        "Onset": onset, "onset_100": onset_100,
                        "onset_100_squared": onset_100**2 if onset_100 is not None else None,
                        "PerformanceSelection": rule, "panel_A": int(count == 0 or (onset == 0 and rule == 0)),
                        "K": K, "landscape_id": landscape_id, "landscape_repetition": landscape_index,
                        "solver_reset": solver_reset, "simulation_seed": simulation_seed,
                        "sender_knowledge_breadth": sender_knowledge_breadth,
                        "receiver_knowledge_breadth": knowledge_breadth,
                        **outcomes_by_pool[visible_pool],
                    })
    return rows


if __name__ == "__main__":
    N = 18
    K_list = list(range(9, N))
    agent_num = 100
    sender_knowledge_breadth = 6  # Primary generation condition in all three exemplar experiments.
    knowledge_breadth = 12
    exemplar_count_list = [0, 2, 4, 8, 10, 20, 40, 60, 80, 100]
    visibility_start_list = [0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290]
    visibility_interval = 10
    search_iteration = 300
    exemplar_search_iteration = 300
    landscape_iteration = 100  # Original full-factorial regression budget, per K.
    solver_reset_num = 5
    simulation_seed = 20261207
    concurrency = 100

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(__file__).resolve().parent / f"exemplar_regression_results_{stamp}"
    output_dir.mkdir()
    csv_path = output_dir / "visibility_extent_onset_selection_runs.csv"
    partial_path = csv_path.with_suffix(".csv.partial")
    cell_count = (int(0 in exemplar_count_list) +
                  2 * sum(k > 0 for k in exemplar_count_list) * len(visibility_start_list))
    expected_per_landscape = cell_count * solver_reset_num
    row_count = 0
    with partial_path.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for K in K_list:
            worker = partial(simulate_landscape, N=N, K=K, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                             sender_knowledge_breadth=sender_knowledge_breadth, search_iteration=search_iteration,
                             exemplar_search_iteration=exemplar_search_iteration, exemplar_counts=exemplar_count_list,
                             onsets=visibility_start_list, visibility_interval=visibility_interval,
                             solver_reset_num=solver_reset_num, simulation_seed=simulation_seed)
            with ProcessPoolExecutor(max_workers=min(concurrency, landscape_iteration)) as executor:
                for rows in executor.map(worker, range(landscape_iteration)):
                    if len(rows) != expected_per_landscape:
                        raise RuntimeError(f"Expected {expected_per_landscape} rows per landscape, got {len(rows)}.")
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    row_count += len(rows)
            stream.flush()
            print(f"Completed K={K}. Saved {row_count:,} run-level rows.", flush=True)
    if row_count != expected_per_landscape * len(K_list) * landscape_iteration:
        raise RuntimeError("The regression dataset is incomplete.")
    partial_path.replace(csv_path)
    print(f"Regression data saved to {csv_path}", flush=True)
