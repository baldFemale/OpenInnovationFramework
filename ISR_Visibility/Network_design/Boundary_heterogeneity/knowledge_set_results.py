"""Read matched results from Visibility_unique_knowledge_sets.py and export optional tables."""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd


DEFAULT_FOLDER = Path('/Volumes/T7/data/gst-1010-26/ISR_Visibility_6/Boundary_heterogeneity_2')
K_VALUES = range(9, 18)
EXTENTS = (0.0, 1.0)  # Searching apart, then moderately delayed full visibility.
LANDSCAPES, RESETS = 300, 5
START, INTERVAL, PERIODS = 100, 10, 300
EXCHANGES = np.arange(START + INTERVAL, PERIODS + 1, INTERVAL)
RANK = 'breakthrough_rank'
PEAK = 'global_peak_probability'
HITS = 'global_peak_hits_by_run'
HIT_ALIAS = 'global_peak_discovery'
TRAJECTORY = 'adopted_solution_fitness_across_time'
ADOPTION_MEASURES = ('adopted_solution_fitness', 'generative_potential', TRAJECTORY)
BOUNDS = {
    RANK: (1, 2**18), PEAK: (0, 1), 'breakthrough_fitness': (0, 1),
    'pairwise_diversity': (0, 1), 'unique_solution_count': (1, 100),
    'knowledge_overlap': (0, 9), 'adopted_solution_fitness': (0, 1),
    'generative_potential': (0, 1),
}
SHAPES = {dv: (len(K_VALUES),) for dv in BOUNDS}
SHAPES[TRAJECTORY] = (len(K_VALUES), len(EXCHANGES))
SHAPES[HITS] = SHAPES[HIT_ALIAS] = (len(K_VALUES), LANDSCAPES, RESETS)


def _filename(m, extent, measure):
    return (f'unique_knowledge_sets_{m}_start_{START}_visibility_extent_{extent}_'
            f'interval_{INTERVAL}_{measure}_across_K_size_100_networked')


def _read_condition(folder, m, extent):
    values = {}
    for dv, shape in SHAPES.items():
        path = folder / _filename(m, extent, dv)
        if not path.is_file():
            continue
        with path.open('rb') as stream:
            a = np.asarray(pickle.load(stream), dtype=float)
        if a.shape != shape:
            raise ValueError(f'{path.name} has shape {a.shape}, expected {shape}')
        if dv in (HITS, HIT_ALIAS) and not np.isin(a, (0, 1)).all():
            raise ValueError(f'{path.name} must contain binary hits.')
        if np.isinf(a).any() or (np.isnan(a).any() and dv not in ADOPTION_MEASURES):
            raise ValueError(f'Unexpected missing or infinite values in {path.name}')
        lo, hi = BOUNDS.get(dv, (0, 1))
        if np.any((a < lo - 1e-10) | (a > hi + 1e-10)):
            raise ValueError(f'{path.name} outside [{lo}, {hi}]')
        if extent == 0 and dv in ADOPTION_MEASURES and np.isfinite(a).any():
            raise ValueError(f'Adoption measures should be undefined when searching apart ({path.name}).')
        values[dv] = a

    count = len(values)
    key = f'M={m}, extent={extent}'
    if HIT_ALIAS in values:
        alias = values.pop(HIT_ALIAS)
        if HITS in values and not np.array_equal(values[HITS], alias):
            raise ValueError(f'Conflicting hit indicators at {key}')
        values[HITS] = alias
    if HITS in values:
        rate = values[HITS].mean(axis=(1, 2))
        if PEAK in values and not np.allclose(values[PEAK], rate, rtol=0, atol=1e-12):
            raise ValueError(f'Hit rates disagree with stored probabilities at {key}')
        values[PEAK] = rate
    if TRAJECTORY in values and 'adopted_solution_fitness' in values:
        last = values[TRAJECTORY][:, -1]
        if not np.allclose(last, values['adopted_solution_fitness'], rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f'Final adoption quality disagrees with the trajectory at {key}')
    return values, count


def load_results(folder, planned_m, strict=False):
    """Return outcome arrays ordered by M, extent, K, then landscape/reset or period."""
    if folder is None:
        candidates = [Path(p) for p in ('.', 'Boundary_heterogeneity', 'Results', 'results', 'output', 'data')]
        folder = next((p for p in candidates if any(
            (p / _filename(m, v, RANK)).is_file() for m in planned_m for v in EXTENTS
        )), DEFAULT_FOLDER)
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f'Set result_folder to the simulation directory. Could not find {folder}')

    records, coverage, missing = {}, [], []
    for m in planned_m:
        apart, n_apart = _read_condition(folder, m, EXTENTS[0])
        full, n_full = _read_condition(folder, m, EXTENTS[1])
        paired = apart.keys() & full.keys()
        if 'knowledge_overlap' in paired and not np.allclose(
                apart['knowledge_overlap'], full['knowledge_overlap'], rtol=0, atol=1e-10):
            raise ValueError(f'Knowledge overlap differs between conditions at M={m}.')
        if not n_apart and not n_full:
            status = 'Pending'
        elif not paired.intersection((RANK, PEAK)):
            status = 'No paired outcomes'
        else:
            records[m] = (apart, full)
            absent = [dv for dv in (*BOUNDS, TRAJECTORY) if dv not in paired]
            status = 'Included'
            if absent:
                status += ' · missing ' + ', '.join(absent)
            if HITS not in paired and PEAK in paired:
                status += ' · no paired SE'
        if not {RANK, PEAK}.issubset(paired):
            missing.append(m)
        coverage.append([m, n_apart, n_full, status])

    if strict and missing:
        raise ValueError(f'Missing rank or peak pairs for M = {missing}')
    if not records:
        raise FileNotFoundError(f'No paired rank or peak files in {folder}')
    data = {}
    for dv, shape in SHAPES.items():
        if dv != HIT_ALIAS:
            empty = np.full(shape, np.nan)
            data[dv] = np.array([[row.get(dv, empty) for row in pair] for pair in records.values()])
    coverage = pd.DataFrame(coverage, columns=['M', 'Apart files', 'Full files', 'Status'])
    output = folder / 'Knowledge_Heterogeneity_Results'
    return np.array(list(records)), data, coverage, output


def export_supplementary(M_values, data, table_folder):
    """Keep the original condition, dispersion and adoption CSVs available without more plots."""
    index = pd.MultiIndex.from_product([M_values, EXTENTS, K_VALUES],
                                       names=['M', 'visibility_extent', 'K'])
    detailed_results = pd.DataFrame({dv: data[dv].ravel() for dv in BOUNDS}, index=index)
    detailed_results['attainable_solution_fitness'] = (
        detailed_results['adopted_solution_fitness'] + detailed_results['generative_potential'])
    detailed_results.to_csv(table_folder / 'outcomes_by_M_visibility_K.csv')
    detailed_results.groupby(level=['M', 'visibility_extent']).mean().to_csv(
        table_folder / 'outcomes_by_M_visibility.csv')

    def paired_means(dv):
        values = data[dv]
        return np.where(np.isfinite(values).all(axis=1, keepdims=True), values, np.nan).mean(axis=2)

    diversity = paired_means('pairwise_diversity')
    distinct = paired_means('unique_solution_count')
    pd.DataFrame({
        'Shared dimensions': paired_means('knowledge_overlap')[:, 0],
        'Diversity apart': diversity[:, 0], 'Diversity full': diversity[:, 1],
        'Distinct apart': distinct[:, 0], 'Distinct full': distinct[:, 1],
    }, index=pd.Index(M_values, name='M')).to_csv(table_folder / 'dispersion_and_overlap.csv')

    # Use the same K values for both adoption measures.
    adopted = data['adopted_solution_fitness'][:, 1]
    potential = data['generative_potential'][:, 1]
    common = np.isfinite(adopted) & np.isfinite(potential)
    mean_adopted = np.ma.array(adopted, mask=~common).mean(axis=1).filled(np.nan)
    mean_gain = np.ma.array(potential, mask=~common).mean(axis=1).filled(np.nan)
    mean_attainable = mean_adopted + mean_gain

    orientation_summary = pd.DataFrame({
        'Adopted fitness': mean_adopted, 'Generative potential': mean_gain,
        'Attainable fitness': mean_attainable, 'K values': common.sum(axis=1),
    }, index=pd.Index(M_values, name='M'))
    orientation_summary.to_csv(table_folder / 'orientation_full_visibility.csv')

    trajectories = data[TRAJECTORY][:, 1]
    if np.isfinite(trajectories).any():
        means = np.ma.masked_invalid(trajectories).mean(axis=1).filled(np.nan)
        pd.DataFrame(means.T, index=pd.Index(EXCHANGES, name='Period'),
                     columns=[f'M={m}' for m in M_values]).to_csv(table_folder / 'adoption_trajectory.csv')
