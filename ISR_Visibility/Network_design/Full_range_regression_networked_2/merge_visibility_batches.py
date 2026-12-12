"""Integrate two 100-landscape regression jobs. Edit the two paths below and press Run.

Alternatively, pass two download folders on the command line. Each may contain
the regression CSV directly or inside one timestamped results directory.
"""

import argparse
import csv
import json
import math
import pickle
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


# Edit only these two paths. The integrated folder is created beside the first folder.
FOLDER_1 = "/Volumes/T7/data/gst-1010-26/Full_range_regression_networked_1"
FOLDER_2 = "/Volumes/T7/data/gst-1010-26/Full_range_regression_networked_2"


OUTPUT_NAME = "Full_range_regression_networked_integrated"
CSV_NAME = "visibility_extent_onset_selection_runs.csv"
TRAJECTORIES = "adoption_trajectories"
SERIES = "adopted_solution_fitness_across_time"
LANDSCAPES = 100
RESETS = 5
HEADER = (
    "Extent Onset SelectionRule PerformanceSelection K landscape_id landscape_repetition "
    "solver_reset N knowledge_breadth agent_num search_iteration visibility_interval "
    "breakthrough_fitness breakthrough_rank global_peak_hit unique_solution_count "
    "pairwise_diversity adopted_solution_fitness generative_potential adoption_count "
    "exposure_count first_exposure_period"
).split()
SOURCE_COLUMNS = ["batch_id", "source_landscape_id", "source_landscape_repetition"]
EXPOSURES = HEADER.index("exposure_count")
ADOPTED_FITNESS = HEADER.index("adopted_solution_fitness")


def results_dir(folder):
    """Find exactly one run, including when the entire cluster job was downloaded."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Download folder does not exist: {folder}")
    matches = sorted(p.parent for p in folder.rglob(CSV_NAME) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"No {CSV_NAME} found under {folder}")
    if len(matches) > 1:
        choices = "\n".join(str(path) for path in matches)
        raise ValueError(f"Multiple runs under {folder}. Set the path to one of these folders:\n{choices}")
    return matches[0]


def configurations():
    """Yield the expected design in the runner's output order."""
    for k in range(9, 18):
        yield 0.0, None, None, k
    for percent in (2, 4, 6, 8, *range(10, 101, 10)):
        for onset in (0, 10, 20, 40, 80, 100, 200, 250, 260, 270, 280, 290):
            for rule in ("random", "soft"):
                for k in range(9, 18):
                    yield percent / 100, onset, rule, k


class TrajectoryReader(pickle.Unpickler):
    """The runner saves plain lists, dictionaries and numbers only."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object in trajectory file: {module}.{name}")


def read_trajectories(path, metadata, rows):
    with path.open("rb") as file:
        data = TrajectoryReader(file).load()
    if not isinstance(data, dict) or any(key not in data or data[key] != val for key, val in metadata.items()):
        raise ValueError(f"Unexpected trajectory configuration in {path}")
    records = data.get("trajectories")
    if not isinstance(records, list) or len(records) != len(rows):
        raise ValueError(f"Incorrect number of trajectories in {path}")
    for j, (record, row) in enumerate(zip(records, rows)):
        ids = [str(record.get(key)) for key in HEADER[5:8]]
        series = record.get(SERIES)
        if ids != row[5:8] or not isinstance(series, list) or len(series) != int(row[EXPOSURES]):
            raise ValueError(f"Trajectory IDs or exposure count disagree with CSV at record {j + 1} in {path}")
        last = series[-1] if series else math.nan
        mean = float(row[ADOPTED_FITNESS])
        if last != mean and not (math.isnan(last) and math.isnan(mean)):
            raise ValueError(f"Adopted fitness disagrees with CSV at record {j + 1} in {path}")
    return records


def combine(readers, writer, sources, destination, design):
    batch_size = len(design) * LANDSCAPES
    cell_rows = LANDSCAPES * RESETS
    writer.writerow(HEADER + SOURCE_COLUMNS)
    for i, (extent, onset, rule, k) in enumerate(design):
        metadata = {
            "Extent": extent, "Onset": onset, "SelectionRule": rule or "none",
            "PerformanceSelection": None if rule is None else int(rule == "soft"),
            "K": k, "N": 18, "knowledge_breadth": 9, "agent_num": 100,
            "search_iteration": 300, "visibility_interval": 10,
        }
        settings = ["" if value is None else str(value) for value in metadata.values()]
        filename = f"extent_{extent:.2f}_onset_{onset}_selection_{rule}_K_{k}.pkl"
        blocks = [list(islice(reader, cell_rows)) for reader in readers]
        if any(len(rows) != cell_rows for rows in blocks):
            raise ValueError(f"Incomplete CSV at configuration {i + 1}. Expected {cell_rows} rows per job.")
        if blocks[0] == blocks[1]:
            raise ValueError(f"Identical data at configuration {i + 1}. Check for a copied batch.")
        trajectories = []
        for offset, rows in enumerate(blocks):
            name = "AB"[offset]
            for j, row in enumerate(rows):
                rep, reset = divmod(j, RESETS)
                source_id = i * LANDSCAPES + rep
                if (len(row) != len(HEADER) or row[:5] + row[8:13] != settings
                        or row[5:8] != [str(source_id), str(rep), str(reset)]):
                    line = i * cell_rows + j + 2
                    raise ValueError(f"Unexpected settings, IDs or row order in batch {name}, line {line}.")
            if destination:
                records = read_trajectories(sources[offset] / TRAJECTORIES / filename, metadata, rows)
            for j, row in enumerate(rows):
                source_id, rep = int(row[5]), int(row[6])
                row.extend([name, source_id, rep])
                # Keep five crowd resets together under one globally unique landscape ID.
                row[5] = source_id + offset * batch_size
                row[6] = rep + offset * LANDSCAPES
                writer.writerow(row)
                if destination:
                    records[j].update(landscape_id=row[5], landscape_repetition=row[6],
                                      batch_id=name, source_landscape_id=source_id,
                                      source_landscape_repetition=rep)
            if destination:
                trajectories.extend(records)
        if destination:
            with (destination / filename).open("wb") as file:
                pickle.dump({**metadata, "trajectories": trajectories}, file, protocol=pickle.HIGHEST_PROTOCOL)
        if (i + 1) % 100 == 0 or i + 1 == len(design):
            print(f"[{i+1:,}/{len(design):,}] {(i+1)*2*cell_rows:,} rows processed", flush=True)
    if any(next(reader, None) is not None for reader in readers):
        raise ValueError("Unexpected CSV rows after the final configuration.")


def merge(first, second):
    folders = [Path(p).expanduser().resolve() for p in (first, second)]
    sources = [results_dir(folder) for folder in folders]
    if (sources[0] / CSV_NAME).samefile(sources[1] / CSV_NAME):
        raise ValueError("Choose two different jobs. Both paths point to the same CSV.")
    available = [(source / TRAJECTORIES).is_dir() for source in sources]
    if any(available) and not all(available):
        raise ValueError("Only one job has an adoption_trajectories folder. Check both downloads.")
    output = folders[0].parent / OUTPUT_NAME
    if output.exists():
        output = output.with_name(OUTPUT_NAME + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    print(f"Batch A: {sources[0]}\nBatch B: {sources[1]}\nOutput:  {output}", flush=True)
    if not any(available):
        print("Both downloads contain CSV data only. No trajectories will be included.", flush=True)

    design = list(configurations())
    # Publish the whole folder together only after both batches pass all checks.
    with TemporaryDirectory(dir=output.parent, prefix=".visibility_merge_") as tmp:
        pending = Path(tmp) / "results"
        pending.mkdir()
        target = pending / TRAJECTORIES if all(available) else None
        if target:
            target.mkdir()
        with (sources[0] / CSV_NAME).open(newline="", encoding="utf-8-sig") as a, \
                (sources[1] / CSV_NAME).open(newline="", encoding="utf-8-sig") as b, \
                (pending / CSV_NAME).open("w", newline="", encoding="utf-8") as out:
            readers = [csv.reader(a, strict=True), csv.reader(b, strict=True)]
            for source, reader in zip(sources, readers):
                if next(reader, None) != HEADER:
                    raise ValueError(f"Unexpected regression CSV header in {source}")
            combine(readers, csv.writer(out), sources, target, design)
        summary = {
            "batch_A": str(sources[0]), "batch_B": str(sources[1]),
            "configurations": len(design), "landscapes_per_configuration": 2 * LANDSCAPES,
            "crowds_per_landscape": RESETS, "landscapes": 2 * len(design) * LANDSCAPES,
            "rows": 2 * len(design) * LANDSCAPES * RESETS,
            "trajectory_files": len(design) if target else 0,
        }
        (pending / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        pending.rename(output)
    print(f"Saved {summary['rows']:,} rows from {summary['landscapes']:,} landscapes to {output / CSV_NAME}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", help="Optional pair of cluster download folders")
    args = parser.parse_args()
    if len(args.folders) not in (0, 2):
        parser.error("Supply two folder paths or use FOLDER_1 and FOLDER_2 at the top of the file.")
    try:
        merge(*(args.folders or [FOLDER_1, FOLDER_2]))
    except (OSError, ValueError, csv.Error, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
