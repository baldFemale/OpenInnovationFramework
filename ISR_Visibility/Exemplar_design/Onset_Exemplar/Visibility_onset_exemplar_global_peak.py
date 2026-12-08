#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Author   : Junyi
# @FileName: Visibility_onset_exemplar_global_peak.py
# @Software : PyCharm
# Observing PEP 8 coding style

import numpy as np
from Landscape import Landscape
from Crowd import Crowd
from concurrent.futures import ProcessPoolExecutor
import time
import pickle
import csv
import random
from pathlib import Path


def seed_stage(simulation_seed, K, loop, solver_reset, stage):
    """Common random seeds matching the Extent experiment and shared across onsets."""
    seed = int(np.random.SeedSequence(
        [simulation_seed, K, loop, solver_reset, stage]
    ).generate_state(1)[0])
    np.random.seed(seed)
    random.seed(seed)


# mp version
def func(N=None, K=None, agent_num=None, knowledge_breadth=None, search_iteration=None,
         visibility_extent=None, visibility_start=0, visibility_interval=10, solver_reset_num=1,
         loop=None, return_dict=None, sema=None,
         generative_horizon=30, generative_replications=30,
         generative_sample_size=5, generative_seed=20261119,
         exemplar_search_iteration=None, experiment_seed=None, sender_knowledge_breadth=None,
         simulation_seed=20261207, exemplar_count=None):
    """Run each solver reset on one landscape using the Extent experiment's seeds.

    All onset treatments disclose the same full pool for a matched generation
    breadth, landscape and reset. The pool is regenerated for the next reset.
    Candidates search before the focal crowd starts, with replacements for
    duplicates and rank 1. Delaying disclosure gives no extra search to exemplars.

    The onset is the number of initial focal periods before the exposure clock
    begins. First disclosure follows local search in period start + interval.
    The two primary outcomes use the final recipient states, after any exposure
    in the last period. An exemplar count of zero supplies the separate control.
    """
    try:
        if experiment_seed is not None:  # Keyword used by the original onset runner.
            simulation_seed = experiment_seed
        landscape_index = loop if loop is not None else 0
        seed_stage(simulation_seed, K, landscape_index, 0, 0)

        if visibility_interval is None:
            visibility_interval = 10
        if int(visibility_interval) != visibility_interval or visibility_interval < 1:
            raise ValueError("visibility_interval must be a positive integer.")
        visibility_interval = int(visibility_interval)
        if search_iteration is None or int(search_iteration) != search_iteration or search_iteration < 1:
            raise ValueError("search_iteration must be a positive integer.")
        search_iteration = int(search_iteration)
        if int(visibility_start) != visibility_start or not 0 <= visibility_start <= search_iteration:
            raise ValueError("visibility_start must be an integer between 0 and search_iteration.")
        visibility_start = int(visibility_start)
        if int(solver_reset_num) != solver_reset_num or solver_reset_num < 1:
            raise ValueError("solver_reset_num must be a positive integer.")
        solver_reset_num = int(solver_reset_num)
        if exemplar_search_iteration is None:
            exemplar_search_iteration = search_iteration
        if int(exemplar_search_iteration) != exemplar_search_iteration or exemplar_search_iteration < 1:
            raise ValueError("exemplar_search_iteration must be a positive integer.")
        exemplar_search_iteration = int(exemplar_search_iteration)
        if not 1 <= agent_num <= 2 ** N - 1:
            raise ValueError("The full pool must fit within the non-peak binary configurations.")
        if visibility_extent is not None:
            if not 0 <= visibility_extent <= 1:
                raise ValueError("visibility_extent must be between 0 and 1.")
            legacy_count = int(round(agent_num * visibility_extent))
            if exemplar_count is None:
                exemplar_count = legacy_count
            elif exemplar_count != legacy_count:
                raise ValueError("exemplar_count and visibility_extent specify different counts.")
        if exemplar_count is None:
            exemplar_count = agent_num
        if not isinstance(exemplar_count, (int, np.integer)) or not 0 <= exemplar_count <= agent_num:
            raise ValueError("exemplar_count must be an integer from 0 through agent_num.")

        # Only disclosed solutions enter comparisons with visible exemplars.
        disclosed_count = exemplar_count if visibility_start + visibility_interval <= search_iteration else 0

        if sender_knowledge_breadth is None:
            sender_knowledge_breadth = knowledge_breadth
        if not 1 <= sender_knowledge_breadth <= N:
            raise ValueError("sender_knowledge_breadth must be between 1 and N.")

        # Generate the landscape once, then restart the crowds on the same landscape.
        landscape = Landscape(N=N, K=K)
        solver_reset_returns = []

        for solver_reset in range(solver_reset_num):
            # Stage 1: External solvers independently generate prior solutions.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 1)
            eligible_exemplar_agents = []
            rank_by_state = {}
            excluded_global_peak_count = 0
            excluded_duplicate_count = 0
            # Initial draws and replacements use the same landscape, breadth and horizon.
            for _batch in range(101):  # Initial batch plus up to 100 replacement batches.
                missing = agent_num - len(eligible_exemplar_agents)
                candidates = Crowd(N=N, agent_num=missing, knowledge_breadth=sender_knowledge_breadth,
                                   landscape=landscape)
                for _ in range(exemplar_search_iteration):
                    candidates.search()
                for agent in candidates.agents:
                    state = tuple(agent.state)
                    if state in rank_by_state:
                        excluded_duplicate_count += 1
                        continue
                    rank = landscape.query_fitness_rank(state=agent.state)
                    if rank == 1:
                        excluded_global_peak_count += 1
                        continue
                    rank_by_state[state] = rank
                    eligible_exemplar_agents.append(agent)
                if len(eligible_exemplar_agents) == agent_num:
                    break
            else:
                raise RuntimeError(
                    f"Only {len(eligible_exemplar_agents)} of {agent_num} unique non-peak "
                    f"exemplars were generated (K={K}, landscape={landscape_index}, "
                    f"reset={solver_reset}, generation breadth={sender_knowledge_breadth})."
                )

            # Stage 2: A fresh focal crowd searches on the same problem.
            # Separate RNG: generative measurement cannot change search trajectories.
            generative_rng = np.random.default_rng(
                [generative_seed, K, loop if loop is not None else 0, solver_reset]
            )
            # Recipient initialization is independent of sender search and visibility.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 2)
            crowd_receiver = Crowd(N=N, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                   landscape=landscape, generative_sample_size=generative_sample_size,
                                   generative_rng=generative_rng)

            # Use the same initial pool ordering as the full-provision Extent condition.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 3)
            visible_indices = np.random.permutation(agent_num)[:disclosed_count]
            visible_exemplar_agents = [eligible_exemplar_agents[index] for index in visible_indices]
            exemplar_pool = [agent.state.copy() for agent in visible_exemplar_agents]

            # Objective quality of all eligible and visible exemplars (after filtering).
            # Use the same agent.fitness convention as the original recipient outcomes.
            sender_fitness_list = [agent.fitness for agent in eligible_exemplar_agents]
            visible_exemplar_fitness_list = [agent.fitness for agent in visible_exemplar_agents]
            mean_exemplar_fitness = np.mean(sender_fitness_list)
            best_exemplar_fitness = max(sender_fitness_list)
            mean_visible_exemplar_fitness = (np.mean(visible_exemplar_fitness_list)
                                             if visible_exemplar_fitness_list else np.nan)
            best_visible_exemplar_fitness = (max(visible_exemplar_fitness_list)
                                             if visible_exemplar_fitness_list else np.nan)

            best_exemplar_rank = min(rank_by_state.values())
            mean_exemplar_rank = np.mean(list(rank_by_state.values()))
            if best_exemplar_rank <= 1:
                raise RuntimeError("Global peak present in the eligible exemplar pool.")
            visible_exemplar_states = {tuple(state) for state in exemplar_pool}
            if len(visible_exemplar_states) != disclosed_count:
                raise RuntimeError("Disclosed unique exemplar count differs from the requested count.")
            visible_ranks = [rank_by_state[tuple(state)] for state in exemplar_pool]
            best_visible_exemplar_rank = min(visible_ranks) if visible_ranks else np.nan
            mean_visible_exemplar_rank = np.mean(visible_ranks) if visible_ranks else np.nan
            if exemplar_pool and best_visible_exemplar_rank <= 1:
                raise RuntimeError("Global peak present in the visible exemplar pool.")

            # Separate the start of focal search from sender generation and pool selection.
            seed_stage(simulation_seed, K, landscape_index, solver_reset, 4)
            # Search-process trajectory: cumulative mean true fitness of adopted exemplars.
            adopted_solution_fitness_across_time = []

            for period in range(search_iteration):
                # Only the focal crowd continues searching.
                crowd_receiver.search()

                if period >= visibility_start and (period - visibility_start + 1) % visibility_interval == 0:
                    # Present the same final exemplars in a fresh random order.
                    # Copy states so learning cannot modify the frozen exemplar pool.
                    crowd_receiver.solution_pool = [solution.copy() for solution in exemplar_pool]
                    np.random.shuffle(crowd_receiver.solution_pool)
                    crowd_receiver.learn_from_visible_pool()

                    adopted_solution_fitness_across_time.append(
                        np.mean(crowd_receiver.adopted_solution_fitness_history)
                        if crowd_receiver.adopted_solution_fitness_history else np.nan
                    )

            # DVs are measured only on the receiver crowd.
            performance_list = [agent.fitness for agent in crowd_receiver.agents]
            fitness_rank_list = [
                landscape.query_fitness_rank(state=agent.state)
                for agent in crowd_receiver.agents
            ]

            mean_recipient_fitness = np.mean(performance_list)
            mean_recipient_rank = np.mean(fitness_rank_list)
            breakthrough_fitness = max(performance_list)
            breakthrough_rank = min(fitness_rank_list)  # smaller rank means better solution; rank 1 is global best
            global_peak_discovery = int(breakthrough_rank == 1)  # Primary DV: at least one recipient holds the global optimum at the end of search.

            # Calculate the number of unique complete solutions among receiver agents.
            full_solution_set = set()
            for agent in crowd_receiver.agents:
                solution_str = "".join([str(bit) for bit in agent.state])
                full_solution_set.add(solution_str)

            unique_solution_count = len(full_solution_set)

            # Average pairwise normalized Hamming distance among receiver agents.
            pairwise_diversity = crowd_receiver.calculate_pairwise_solution_distance()

            # Search-process measure for visibility.
            # Use true fitness rather than perceived fitness.
            adopted_solution_fitness = (
                np.mean(crowd_receiver.adopted_solution_fitness_history)
                if crowd_receiver.adopted_solution_fitness_history else np.nan
            )

            # Post-run independent continuations do not modify the observed paths.
            generative_potential = crowd_receiver.calculate_generative_potential(
                horizon=generative_horizon, replications=generative_replications
            )

            solver_reset_returns.append([
                breakthrough_fitness,
                breakthrough_rank,
                unique_solution_count,
                pairwise_diversity,
                adopted_solution_fitness,
                adopted_solution_fitness_across_time,
                generative_potential,
                mean_exemplar_fitness,
                best_exemplar_fitness,
                mean_visible_exemplar_fitness,
                best_visible_exemplar_fitness,
                mean_recipient_fitness,
                breakthrough_fitness - best_visible_exemplar_fitness,
                (float(breakthrough_fitness > best_visible_exemplar_fitness)
                 if visible_exemplar_fitness_list else np.nan),
                breakthrough_fitness - best_exemplar_fitness,
                float(breakthrough_fitness > best_exemplar_fitness),
                best_exemplar_rank,
                best_visible_exemplar_rank,
                float(any(rank == breakthrough_rank and tuple(agent.state) in visible_exemplar_states
                          for agent, rank in zip(crowd_receiver.agents, fitness_rank_list))),
                len(crowd_receiver.adopted_solution_fitness_history),
                global_peak_discovery,
                excluded_global_peak_count,
                len(exemplar_pool),
                len(visible_exemplar_states),
                excluded_duplicate_count,
                mean_exemplar_rank,
                mean_visible_exemplar_rank,
                mean_recipient_rank,
                mean_recipient_fitness - mean_visible_exemplar_fitness,
                mean_visible_exemplar_rank - mean_recipient_rank,
                best_visible_exemplar_rank - breakthrough_rank,
            ])

        # One landscape repetition returns solver_reset_num sets of outcomes.
        if return_dict is not None:
            return_dict[loop] = solver_reset_returns
        return solver_reset_returns
    finally:
        if sema is not None:
            sema.release()


if __name__ == '__main__':
    import datetime
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()

    landscape_iteration = 300
    solver_reset_num = 5  # Fresh sender/receiver crowds per landscape. Set to 1 for the original design.
    search_iteration = 300  # Focal crowd search periods.
    exemplar_search_iteration = search_iteration  # Prior external search periods.

    # Generative potential: H independent local-search opportunities per continuation.
    generative_horizon = 30
    generative_replications = 30  # Independent Monte Carlo continuations per sampled event.
    generative_sample_size = 5  # Uniformly sampled adoptions per run (all if fewer).
    generative_seed = 20261119  # Dedicated RNG; does not seed the original simulation.

    # Binary NK landscape: 2^18 = 4^9, matching the old problem-space size.
    N = 18
    K_list = list(range(9, N))  # K = 9, 10, ..., 17; Upper-complexity half

    # 12/18 = 6/9 = 2/3, matching the old generalists' knowledge coverage.
    # The expected pairwise knowledge overlap is 12^2 / 18 = 8 dimensions.
    knowledge_breadth = 12  # Fixed recipient knowledge breadth.
    # Exemplar generation: breadth 6 is primary; breadth 14 is the robustness condition.
    sender_knowledge_breadth_list = [6, 14]
    simulation_seed = 20261207

    output_dir = Path(f"unique_exemplar_onset_seed_{simulation_seed}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostics appended to each run, in the same order as in func().
    diagnostic_names = [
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
    paired_names = [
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

    visibility_interval = 10
    agent_num = 100
    concurrency = 100
    visibility_start_list = [0, 10, 20, 30, 40, 50, 75, 100, 200, 250, 260, 270, 280, 290]
    if visibility_start_list[0] != 0:
        raise ValueError("The first onset must be 0 for comparisons with immediate provision.")

    # None is a separate zero-provision control. All numeric onsets receive the full pool.
    for sender_knowledge_breadth in sender_knowledge_breadth_list:
        analysis_role = "primary" if sender_knowledge_breadth == 6 else "robustness"
        search_apart_across_K = {}
        sender_reference_across_K = {}
        immediate_across_K = {}
        for visibility_start in [None, *visibility_start_list]:
            is_control = visibility_start is None
            exemplar_count = 0 if is_control else agent_num
            visibility_extent = exemplar_count / agent_num
            worker_start = 0 if is_control else visibility_start
            event_count = 0 if is_control else (search_iteration - visibility_start) // visibility_interval
            first_exposure = visibility_start + visibility_interval if event_count else None
            condition = "search_apart" if is_control else "onset"
            label = "search_apart" if is_control else f"start_{visibility_start}"
            print(f"{analysis_role}, generation breadth {sender_knowledge_breadth}, {label}", flush=True)

            outcome_names = ["breakthrough_fitness", "breakthrough_rank", "unique_solution_count",
                             "pairwise_diversity", "adopted_solution_fitness", "generative_potential"]
            # Positive values favor this onset over the immediate (start 0) condition.
            onset_contrasts = ["rank_gain_over_immediate", "global_peak_discovery_gain_over_immediate"]
            metric_names = outcome_names + diagnostic_names + paired_names + onset_contrasts
            across_K = {name: [] for name in metric_names}
            adopted_fitness_trajectory = []
            run_rows = []

            for K in K_list:
                with ProcessPoolExecutor(max_workers=min(concurrency, landscape_iteration)) as workers:
                    jobs = [
                        workers.submit(func, N=N, K=K, agent_num=agent_num, knowledge_breadth=knowledge_breadth,
                                       search_iteration=search_iteration, exemplar_count=exemplar_count,
                                       visibility_start=worker_start, visibility_interval=visibility_interval,
                                       solver_reset_num=solver_reset_num, loop=loop,
                                       generative_horizon=generative_horizon, generative_replications=generative_replications,
                                       generative_sample_size=generative_sample_size, generative_seed=generative_seed,
                                       exemplar_search_iteration=exemplar_search_iteration,
                                       sender_knowledge_breadth=sender_knowledge_breadth, simulation_seed=simulation_seed)
                        for loop in range(landscape_iteration)
                    ]
                    # Submission order identifies landscapes regardless of completion order.
                    returns = [row for job in jobs for row in job.result()]
                if len(returns) != landscape_iteration * solver_reset_num:
                    raise RuntimeError("Unexpected number of solver resets.")

                arr = np.asarray([item[:5] for item in returns], dtype=float)
                trajectories = np.asarray([item[5] for item in returns], dtype=float)
                generative_potential_arr = np.asarray([item[6] for item in returns], dtype=float)
                diagnostic_arr = np.asarray([item[7:] for item in returns], dtype=float)
                sender_reference = diagnostic_arr[:, [
                    diagnostic_names.index(name) for name in
                    ("mean_exemplar_fitness", "best_exemplar_fitness", "best_exemplar_rank",
                     "excluded_global_peak_count", "excluded_duplicate_count", "mean_exemplar_rank")
                ]]
                if is_control:
                    search_apart_across_K[K] = np.column_stack((
                        arr[:, 0], arr[:, 1],
                        diagnostic_arr[:, diagnostic_names.index("mean_recipient_fitness")],
                        arr[:, 3],
                        diagnostic_arr[:, diagnostic_names.index("global_peak_discovery")],
                        diagnostic_arr[:, diagnostic_names.index("mean_recipient_rank")],
                    ))
                    sender_reference_across_K[K] = sender_reference.copy()
                elif not np.array_equal(sender_reference, sender_reference_across_K[K]):
                    raise RuntimeError("Exemplar pools are not reproducible across onsets. "
                                       "Check the random generators in Landscape and Crowd.")

                baseline = search_apart_across_K[K]
                (baseline_fitness, baseline_rank, baseline_mean, baseline_dispersion,
                 baseline_peak, baseline_mean_rank) = baseline.T
                discovered_peak = diagnostic_arr[:, diagnostic_names.index("global_peak_discovery")]
                visible_best = diagnostic_arr[:, diagnostic_names.index("best_visible_exemplar_fitness")]
                visible_rank = diagnostic_arr[:, diagnostic_names.index("best_visible_exemplar_rank")]
                all_best = diagnostic_arr[:, diagnostic_names.index("best_exemplar_fitness")]
                all_mean = diagnostic_arr[:, diagnostic_names.index("mean_exemplar_fitness")]

                # An inheritance-only benchmark pools independent focal final
                # solutions with visible exemplars, without further joint search.
                inheritance_fitness = np.fmax(baseline_fitness, visible_best)
                inheritance_rank = np.fmin(baseline_rank, visible_rank)
                paired_arr = np.column_stack((
                    baseline_fitness, baseline_rank, baseline_mean, baseline_dispersion,
                    arr[:, 0] - baseline_fitness, baseline_rank - arr[:, 1],
                    (arr[:, 1] < baseline_rank).astype(float),
                    (arr[:, 1] > baseline_rank).astype(float),
                    inheritance_fitness, inheritance_rank,
                    arr[:, 0] - inheritance_fitness, inheritance_rank - arr[:, 1],
                    (arr[:, 1] < inheritance_rank).astype(float),
                    all_mean - baseline_mean,
                    visible_best - baseline_fitness,
                    all_best - baseline_fitness,
                    baseline_peak, discovered_peak - baseline_peak,
                    baseline_mean_rank,
                    # Best-rank gain if both crowds can retain the same visible exemplar.
                    inheritance_rank - np.fmin(arr[:, 1], visible_rank),
                ))
                if is_control:
                    immediate_gains = np.full((len(returns), 2), np.nan)
                else:
                    if visibility_start == 0:
                        immediate_across_K[K] = (arr[:, 1].copy(), discovered_peak.copy())
                    immediate_rank, immediate_peak = immediate_across_K[K]
                    immediate_gains = np.column_stack((immediate_rank - arr[:, 1], discovered_peak - immediate_peak))

                metrics = np.column_stack((arr, generative_potential_arr, diagnostic_arr, paired_arr, immediate_gains))
                for name, values in zip(metric_names, metrics.T):
                    across_K[name].append(np.nanmean(values) if np.any(~np.isnan(values)) else np.nan)

                # In the control there are no presentations. In treatments each entry
                # corresponds to a scheduled exposure, including events with no adoption.
                trajectories = trajectories[:, :event_count]
                valid_counts = np.sum(~np.isnan(trajectories), axis=0)
                adopted_fitness_trajectory.append(np.divide(
                    np.nansum(trajectories, axis=0), valid_counts,
                    out=np.full(event_count, np.nan), where=valid_counts > 0
                ).tolist())

                for index, values in enumerate(metrics):
                    loop, solver_reset = divmod(index, solver_reset_num)
                    # Retain the old onset identifier and rank columns for existing analyses.
                    all_rank = diagnostic_arr[index, diagnostic_names.index("best_exemplar_rank")]
                    run_rows.append([
                        simulation_seed, K, loop, solver_reset, sender_knowledge_breadth,
                        knowledge_breadth, visibility_extent, exemplar_count, analysis_role,
                        condition, visibility_start, visibility_interval, first_exposure, event_count,
                        exemplar_search_iteration, search_iteration, N, agent_num,
                        simulation_seed, loop, knowledge_breadth, all_rank,
                        float(arr[index, 1] < visible_rank[index]) if np.isfinite(visible_rank[index]) else np.nan,
                        float(arr[index, 1] < all_rank), *values,
                    ])

            prefix = f"exemplar_visibility_onset_{label}_extent_{visibility_extent}_interval_{visibility_interval}"
            suffix = (f"_size_{agent_num}_prior_steps_{exemplar_search_iteration}"
                      f"_sender_knowledge_{sender_knowledge_breadth}_receiver_knowledge_{knowledge_breadth}")
            with open(output_dir / f"{prefix}{suffix}_runs.csv", "w", newline="") as out_file:
                writer = csv.writer(out_file)
                writer.writerow([
                    "simulation_seed", "K", "landscape_index", "solver_reset",
                    "sender_knowledge_breadth", "receiver_knowledge_breadth", "visibility_extent",
                    "exemplar_count", "analysis_role", "condition", "visibility_start", "visibility_interval",
                    "first_exposure_period", "exposure_count", "exemplar_search_iteration", "search_iteration",
                    "N", "agent_num", "experiment_seed", "landscape_replication", "knowledge_breadth",
                    "best_external_rank", "outperform_exemplar", "outperform_external", *metric_names,
                ])
                writer.writerows(run_rows)

            across_K["adopted_solution_fitness_across_time"] = adopted_fitness_trajectory
            across_K["probability_global_peak"] = across_K["global_peak_discovery"]
            for name, values in across_K.items():
                with open(output_dir / f"{prefix}_{name}_across_K{suffix}", "wb") as out_file:
                    pickle.dump(values, out_file)

    print("Onset experiment completed in", time.strftime("%H:%M:%S", time.gmtime(time.time() - t0)))
