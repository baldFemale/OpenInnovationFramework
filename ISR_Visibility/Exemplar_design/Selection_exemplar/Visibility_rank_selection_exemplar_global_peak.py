#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
"""Compare random and objective-rank-based provision from a fixed exemplar pool.

Each matched landscape and reset supplies one prior-search pool. The two rules
determine which unique solutions are disclosed. Recipients see that fixed subset
in a freshly shuffled order after every exposure interval of local search.

The plot-ready selection_breakthrough_summary.csv reports the probability
of a final recipient at rank 1 and the mean best final recipient rank.
Per-run CSVs retain the matched selection, searching-apart and exemplar contrasts.
"""

import csv
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from Crowd import Crowd
from Landscape import Landscape


def seed_stage(simulation_seed, K, loop, solver_reset, stage):
    """Common random seeds shared with the Extent experiment and across both provision rules."""
    seed = int(np.random.SeedSequence(
        [simulation_seed, K, loop, solver_reset, stage]
    ).generate_state(1)[0])
    np.random.seed(seed)
    random.seed(seed)


OUTCOME_NAMES = ["breakthrough_fitness", "breakthrough_rank", "unique_solution_count",
                 "pairwise_diversity", "adopted_solution_fitness", "generative_potential"]
DIAGNOSTIC_NAMES = [
    "mean_exemplar_fitness", "best_exemplar_fitness",
    "mean_visible_exemplar_fitness", "best_visible_exemplar_fitness",
    "mean_recipient_fitness", "fitness_gain_over_visible_exemplars",
    "probability_surpass_visible_exemplars", "fitness_gain_over_all_exemplars",
    "probability_surpass_all_exemplars",
    "best_exemplar_rank", "best_visible_exemplar_rank",
    "probability_best_recipient_is_visible_exemplar", "adoption_count",
    "global_peak_discovery",  # Primary binary DV; mean across runs is the discovery probability.
    "excluded_global_peak_count", "visible_exemplar_count",
    "unique_visible_exemplar_count", "excluded_duplicate_count",
    "mean_exemplar_rank", "mean_visible_exemplar_rank", "mean_recipient_rank",
    "mean_fitness_gain_over_visible_exemplars", "mean_rank_gain_over_visible_exemplars",
    "best_rank_gain_over_visible_exemplars",
]

# These contrasts are computed in the parent process against matched v=0 runs.
PAIRED_NAMES = [
    "search_apart_breakthrough_fitness", "search_apart_breakthrough_rank",
    "search_apart_mean_recipient_fitness", "search_apart_pairwise_diversity",
    "fitness_gain_over_search_apart", "rank_gain_over_search_apart",
    "probability_outperform_search_apart", "probability_underperform_search_apart",
    "inheritance_only_fitness", "inheritance_only_rank",
    "fitness_gain_over_inheritance_only", "rank_gain_over_inheritance_only",
    "probability_surpass_inheritance_only",
    "mean_exemplar_fitness_minus_search_apart_mean",
    "best_visible_exemplar_fitness_minus_search_apart_best",
    "best_exemplar_fitness_minus_search_apart_best",
    "search_apart_global_peak_discovery",
    "global_peak_discovery_gain_over_search_apart",
    "search_apart_mean_recipient_rank", "rank_gain_with_exemplar_retained",
]

SELECTION_GAINS = ["rank_gain_over_random", "global_peak_discovery_gain_over_random"]


def generate_pool(landscape, N, K, agent_num, breadth, horizon, landscape_index, solver_reset):
    """Replace duplicates and global peaks using the same independent search as Extent."""
    states, fitnesses, ranks = [], [], []
    accepted = set()
    peak_count = duplicate_count = 0
    for _ in range(101):  # Initial batch, then up to 100 batches of replacements.
        missing = agent_num - len(states)
        candidates = Crowd(N=N, agent_num=missing, knowledge_breadth=breadth, landscape=landscape)
        for _ in range(horizon):
            candidates.search()
        for candidate in candidates.agents:
            state = tuple(candidate.state)
            if state in accepted:
                duplicate_count += 1
                continue
            rank = landscape.query_fitness_rank(state=candidate.state)
            if rank == 1:
                peak_count += 1
                continue
            accepted.add(state)
            states.append(state)
            ranks.append(rank)
            fitnesses.append(candidate.fitness)
        if len(states) == agent_num:
            return states, np.asarray(fitnesses), np.asarray(ranks), peak_count, duplicate_count
    raise RuntimeError(f"Only {len(states)} of {agent_num} unique non-peak exemplars were generated "
                       f"(K={K}, landscape={landscape_index}, reset={solver_reset}, breadth={breadth}).")


def run_recipients(landscape, N, K, agent_num, knowledge_breadth, search_iteration,
                   visibility_interval, landscape_index, solver_reset, simulation_seed,
                   generative_seed, generative_horizon, generative_replications, generative_sample_size,
                   pool, indices):
    states, fitnesses, ranks, peak_count, duplicate_count = pool
    exemplars = [states[i] for i in indices]
    visible_states = set(exemplars)
    visible_fitness = fitnesses[indices]
    visible_ranks = ranks[indices]
    best_visible_fitness = visible_fitness.max() if exemplars else np.nan
    mean_visible_fitness = visible_fitness.mean() if exemplars else np.nan
    best_visible_rank = visible_ranks.min() if exemplars else np.nan
    mean_visible_rank = visible_ranks.mean() if exemplars else np.nan

    seed_stage(simulation_seed, K, landscape_index, solver_reset, 2)
    generative_rng = np.random.default_rng([generative_seed, K, landscape_index, solver_reset])
    crowd = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                  landscape=landscape, generative_sample_size=generative_sample_size,
                  generative_rng=generative_rng)
    seed_stage(simulation_seed, K, landscape_index, solver_reset, 4)
    trajectory = []
    for period in range(1, search_iteration + 1):
        crowd.search()
        if period % visibility_interval == 0:
            # Shared display order at each event; immutable originals survive every adoption.
            crowd.solution_pool = [list(state) for state in exemplars]
            np.random.shuffle(crowd.solution_pool)
            crowd.learn_from_visible_pool()
            history = crowd.adopted_solution_fitness_history
            trajectory.append(np.mean(history) if history else np.nan)

    final_fitness = np.asarray([agent.fitness for agent in crowd.agents])
    final_ranks = np.asarray([landscape.query_fitness_rank(state=agent.state) for agent in crowd.agents])
    best_fitness, mean_fitness = final_fitness.max(), final_fitness.mean()
    best_rank, mean_rank = final_ranks.min(), final_ranks.mean()
    final_states = [tuple(agent.state) for agent in crowd.agents]
    history = crowd.adopted_solution_fitness_history
    # Preserve the seven original selection worker outcomes, then all Extent diagnostics.
    return [
        best_fitness, best_rank, len(set(final_states)), crowd.calculate_pairwise_solution_distance(),
        np.mean(history) if history else np.nan, trajectory,
        crowd.calculate_generative_potential(horizon=generative_horizon, replications=generative_replications),
        fitnesses.mean(), fitnesses.max(), mean_visible_fitness, best_visible_fitness,
        mean_fitness, best_fitness - best_visible_fitness,
        float(best_fitness > best_visible_fitness) if exemplars else np.nan,
        best_fitness - fitnesses.max(), float(best_fitness > fitnesses.max()),
        ranks.min(), best_visible_rank,
        float(any(rank == best_rank and state in visible_states for state, rank in zip(final_states, final_ranks))),
        len(history), int(best_rank == 1), peak_count, len(exemplars), len(visible_states), duplicate_count,
        ranks.mean(), mean_visible_rank, mean_rank, mean_fitness - mean_visible_fitness,
        mean_visible_rank - mean_rank, best_visible_rank - best_rank,
    ]


def simulate_landscape(landscape_index, *, conditions, N, K, agent_num, knowledge_breadth,
                       sender_knowledge_breadth, search_iteration, exemplar_search_iteration,
                       visibility_interval, solver_reset_num, simulation_seed, generative_seed,
                       generative_horizon, generative_replications, generative_sample_size):
    """Return results indexed by (selection rule, count), then reset, on one landscape."""
    if not 1 <= agent_num <= 2**N - 1:
        raise ValueError("The full pool must fit within the non-peak binary configurations.")
    if not 1 <= sender_knowledge_breadth <= N or not 1 <= knowledge_breadth <= N:
        raise ValueError("Generation and recipient breadths must be between 1 and N.")
    if min(search_iteration, exemplar_search_iteration, visibility_interval, solver_reset_num) < 1:
        raise ValueError("Search horizons, visibility interval and solver resets must be positive.")
    for rule, count in conditions:
        if rule not in ("random", "rank_based"):
            raise ValueError("selection_rule must be 'random' or 'rank_based'.")
        if not isinstance(count, (int, np.integer)) or not 0 <= count <= agent_num:
            raise ValueError("exemplar_count must be an integer between 0 and agent_num.")

    seed_stage(simulation_seed, K, landscape_index, 0, 0)
    landscape = Landscape(N=N, K=K)
    results = {condition: [] for condition in conditions}
    for solver_reset in range(solver_reset_num):
        seed_stage(simulation_seed, K, landscape_index, solver_reset, 1)
        pool = generate_pool(landscape, N, K, agent_num, sender_knowledge_breadth,
                             exemplar_search_iteration, landscape_index, solver_reset)
        ranks = pool[2]
        seed_stage(simulation_seed, K, landscape_index, solver_reset, 3)
        common_order = np.random.permutation(agent_num).tolist()
        # Ascending objective landscape rank. Stable sorting breaks fitness ties
        # with the same random draw for every provision count within this reset.
        best_first = sorted(common_order, key=ranks.__getitem__)
        rows_by_subset = {}
        for rule, count in conditions:
            if rule == "random":
                indices = common_order[:count]
            else:
                selected = set(best_first[:count])
                indices = [i for i in common_order if i in selected]

            # The same ordered subset and initial crowd give the same trajectory.
            # This also lets both rules reuse the zero- and full-provision runs.
            subset = tuple(indices)
            if subset not in rows_by_subset:
                rows_by_subset[subset] = run_recipients(
                    landscape, N, K, agent_num, knowledge_breadth, search_iteration,
                    visibility_interval, landscape_index, solver_reset, simulation_seed,
                    generative_seed, generative_horizon, generative_replications,
                    generative_sample_size, pool, indices,
                )
            results[rule, count].append(rows_by_subset[subset])
    return results


def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None, generative_horizon=30,
         generative_replications=30, generative_sample_size=5, generative_seed=20261119,
         exemplar_search_iteration=None, sender_knowledge_breadth=None,
         simulation_seed=20261207, exemplar_count=None, selection_rule="rank_based"):
    """Single-condition worker, with the positional arguments of the original selection runner."""
    try:
        if visibility_extent is not None:
            if not 0 <= visibility_extent <= 1:
                raise ValueError("visibility_extent must be between 0 and 1.")
            from_extent = int(round(agent_num * visibility_extent))
            if exemplar_count is not None and exemplar_count != from_extent:
                raise ValueError("exemplar_count and visibility_extent specify different counts.")
            exemplar_count = from_extent
        condition = (selection_rule, exemplar_count)
        results = simulate_landscape(
            0 if loop is None else loop, conditions=[condition], N=N, K=K, agent_num=agent_num,
            knowledge_breadth=knowledge_breadth,
            sender_knowledge_breadth=knowledge_breadth if sender_knowledge_breadth is None else sender_knowledge_breadth,
            search_iteration=search_iteration,
            exemplar_search_iteration=search_iteration if exemplar_search_iteration is None else exemplar_search_iteration,
            visibility_interval=10 if visibility_interval is None else int(visibility_interval),
            solver_reset_num=int(solver_reset_num), simulation_seed=simulation_seed, generative_seed=generative_seed,
            generative_horizon=generative_horizon, generative_replications=generative_replications,
            generative_sample_size=generative_sample_size,
        )[condition]
        if return_dict is not None:
            return_dict[loop] = results
        return results
    finally:
        if sema is not None:
            sema.release()


def paired_measures(row, apart, random_row):
    """Match by landscape/reset/breadth; the random comparator also matches the count."""
    best_fitness = row["breakthrough_fitness"]
    best_rank = row["breakthrough_rank"]
    base_fitness = apart["breakthrough_fitness"]
    base_rank = apart["breakthrough_rank"]
    visible_fitness = row["best_visible_exemplar_fitness"]
    visible_rank = row["best_visible_exemplar_rank"]
    inheritance_fitness = np.fmax(base_fitness, visible_fitness)
    inheritance_rank = np.fmin(base_rank, visible_rank)
    peak = row["global_peak_discovery"]
    base_peak = apart["global_peak_discovery"]
    return [
        base_fitness, base_rank, apart["mean_recipient_fitness"], apart["pairwise_diversity"],
        best_fitness - base_fitness, base_rank - best_rank,
        float(best_rank < base_rank), float(best_rank > base_rank),
        inheritance_fitness, inheritance_rank, best_fitness - inheritance_fitness,
        inheritance_rank - best_rank, float(best_rank < inheritance_rank),
        row["mean_exemplar_fitness"] - apart["mean_recipient_fitness"],
        visible_fitness - base_fitness, row["best_exemplar_fitness"] - base_fitness,
        base_peak, peak - base_peak, apart["mean_recipient_rank"],
        inheritance_rank - np.fmin(best_rank, visible_rank),
        random_row["breakthrough_rank"] - best_rank, peak - random_row["global_peak_discovery"],
    ]


def column_means(values):
    """Average within a condition over runs, omitting undefined adoption/visibility measures."""
    values = np.asarray(values, dtype=float)
    counts = np.sum(~np.isnan(values), axis=0)
    return np.divide(np.nansum(values, axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0)


if __name__ == "__main__":
    N = 18
    K_list = list(range(9, N))
    agent_num = 100
    knowledge_breadth = 12
    sender_knowledge_breadth_list = [6, 14]  # Primary and robustness, respectively.
    exemplar_count_list = [0, 2, 4, 8, 10, 20, 40, 60, 80, 100]
    selection_rules = ["random", "rank_based"]
    conditions = [(rule, count) for count in exemplar_count_list for rule in selection_rules]
    landscape_iteration = 300
    solver_reset_num = 5
    search_iteration = 300
    exemplar_search_iteration = 300
    visibility_interval = 10
    generative_horizon = 30
    generative_replications = 30
    generative_sample_size = 5
    generative_seed = 20261119
    simulation_seed = 20261207
    concurrency = 100
    output_dir = Path(f"unique_exemplar_selection_seed_{simulation_seed}")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_fields = OUTCOME_NAMES + DIAGNOSTIC_NAMES
    metric_names = run_fields + PAIRED_NAMES + SELECTION_GAINS
    metadata = ["simulation_seed", "K", "landscape_index", "solver_reset", "sender_knowledge_breadth",
                "receiver_knowledge_breadth", "visibility_extent", "exemplar_count", "analysis_role", "selection_rule"]
    summary_rows = []

    for breadth in sender_knowledge_breadth_list:
        role = "primary" if breadth == 6 else "robustness"
        suffix = f"_size_{agent_num}_prior_steps_{exemplar_search_iteration}_sender_knowledge_{breadth}_receiver_knowledge_{knowledge_breadth}"
        across_K = {condition: [] for condition in conditions}
        trajectories_across_K = {condition: [] for condition in conditions}
        for K in K_list:
            print(f"Generation breadth {breadth}, K={K}: {landscape_iteration} matched landscapes", flush=True)
            worker = partial(simulate_landscape, conditions=conditions, N=N, K=K, agent_num=agent_num,
                             knowledge_breadth=knowledge_breadth, sender_knowledge_breadth=breadth,
                             search_iteration=search_iteration, exemplar_search_iteration=exemplar_search_iteration,
                             visibility_interval=visibility_interval, solver_reset_num=solver_reset_num,
                             simulation_seed=simulation_seed, generative_seed=generative_seed,
                             generative_horizon=generative_horizon, generative_replications=generative_replications,
                             generative_sample_size=generative_sample_size)
            observations = {condition: [] for condition in conditions}
            trajectories = {condition: [] for condition in conditions}
            # Each CSV contains both rules and all counts for this K and breadth.
            run_path = output_dir / f"exemplar_selection_K_{K}{suffix}_runs.csv"
            partial_path = run_path.with_suffix(".csv.partial")
            with ProcessPoolExecutor(max_workers=min(concurrency, landscape_iteration)) as workers, partial_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(metadata + metric_names)
                for landscape_index, result in enumerate(workers.map(worker, range(landscape_iteration))):
                    # The adoption trajectory is stored separately from scalar outcomes.
                    records = {condition: [dict(zip(run_fields, row[:5] + row[6:])) for row in rows]
                               for condition, rows in result.items()}
                    for rule, count in conditions:
                        for reset, row in enumerate(records[rule, count]):
                            apart = records["random", 0][reset]
                            random_row = records["random", count][reset]
                            values = list(row.values()) + paired_measures(row, apart, random_row)
                            observations[rule, count].append(values)
                            trajectories[rule, count].append(result[rule, count][reset][5])
                            writer.writerow([simulation_seed, K, landscape_index, reset, breadth, knowledge_breadth,
                                             count / agent_num, count, role, rule, *values])
            partial_path.replace(run_path)
            for condition in conditions:
                across_K[condition].append(column_means(observations[condition]))
                trajectories_across_K[condition].append(column_means(trajectories[condition]).tolist())

        for rule, count in conditions:
            by_metric = dict(zip(metric_names, np.asarray(across_K[rule, count]).T.tolist()))
            by_metric["adopted_solution_fitness_across_time"] = trajectories_across_K[rule, count]
            by_metric["probability_global_peak"] = by_metric["global_peak_discovery"]
            prefix = f"exemplar_selection_{rule}_count_{count}_interval_{visibility_interval}"
            for name, values in by_metric.items():
                with (output_dir / f"{prefix}_{name}_across_K{suffix}").open("wb") as stream:
                    pickle.dump(values, stream)
            # The balanced grid gives equal weight to each K, landscape and solver reset.
            summary_rows.append([breadth, knowledge_breadth, role, rule, count,
                                 len(K_list) * landscape_iteration * solver_reset_num,
                                 np.mean(by_metric["global_peak_discovery"]),
                                 np.mean(by_metric["breakthrough_rank"])])

    summary_path = output_dir / "selection_breakthrough_summary.csv"
    with summary_path.with_suffix(".csv.partial").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sender_knowledge_breadth", "receiver_knowledge_breadth", "analysis_role",
                         "selection_rule", "exemplar_count", "run_count", "global_peak_probability",
                         "mean_best_recipient_rank"])
        writer.writerows(summary_rows)
    summary_path.with_suffix(".csv.partial").replace(summary_path)
