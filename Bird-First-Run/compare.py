"""Compare two complete runs using paired, species-stratified resampling of recordings."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from birdnoise.constants import NAMES, SNRS
from birdnoise.datasets import read_csv, write_csv
from birdnoise.evaluation import RecordingBootstrap, confusion, from_confusion, interval

KEY = ("model", "training", "test_snr", "recordings_per_species")
EXPERIMENTS = {"clean", "noise", "learning", "fusion"}
MODELS = ("layered", "ovr", "ovo", "cnn")


def aligned_inputs(original, revised):
    before, after = (json.loads((p / "run.json").read_text(encoding="utf-8")) for p in (original, revised))
    for key in ("seed", "folds", "sample_rate_hz", "clip_duration_s", "clips", "recordings", "budgets_run"):
        if before[key] != after[key]:
            raise ValueError(f"Runs differ on {key}")
    def matched_table(name):
        # Row order is irrelevant, but repeated or missing rows must change the comparison.
        first, second = (sorted(read_csv(p / name), key=lambda r: sorted(r.items())) for p in (original, revised))
        if not first or first != second:
            raise ValueError(f"Missing or mismatched assignments in {name}")
        return first

    matched_table("mixed_training_assignments.csv")
    matched_table("learning_train_recordings.csv")
    matched_table("recordings.csv")
    rows = matched_table("clips.csv")
    clips = {row["clip_id"]: row for row in rows}
    if len(clips) != after["clips"] or len(rows) != len(clips):
        raise ValueError("Duplicate or missing clip IDs")
    return clips, after


def settings(budgets):
    for model in (*MODELS, "fusion"):
        for training in ("clean", "mixed"):
            for condition in ("clean", *SNRS):
                yield model, training, str(condition), "0"
        if model != "fusion":
            for budget in budgets:
                yield model, "clean", "clean", str(budget)


def load_run(path, clips, keys):
    indices = {clip_id: i for i, clip_id in enumerate(clips)}
    scores = {}
    for row in read_csv(path / "metrics.csv"):
        if row["experiment"] in EXPERIMENTS:
            key = tuple(row[k] for k in KEY)
            if key in scores:
                raise ValueError(f"Duplicate metric for {key} in {path}")
            scores[key] = float(row["macro_f1"])
    if set(scores) != set(keys):
        raise ValueError(f"Unexpected or missing settings in {path} {set(keys) ^ set(scores)}")
    labels = {key: np.full(len(clips), -1, dtype=int) for key in keys}
    with gzip.open(path / "predictions.csv.gz", "rt", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["experiment"] not in EXPERIMENTS:
                continue
            key = tuple(row[k] for k in KEY)
            cid = row["clip_id"]
            clip, i = clips[cid], indices[cid]
            if labels[key][i] != -1 or row["truth"] != clip["species"] or any(
                row[k] != clip[k] for k in ("recording_id", "fold", "start_s")
            ):
                raise ValueError(f"Duplicate or misaligned prediction for {cid}, {key} in {path}")
            for field in ("noise_family", "noise_source_id"):
                if row[field] != (clip[field] if row["test_snr"] != "clean" else ""):
                    raise ValueError(f"Mismatched {field} for {cid}, {key} in {path}")
            labels[key][i] = NAMES.index(row["prediction"])
    truth = np.array([NAMES.index(c["species"]) for c in clips.values()])
    for key, guesses in labels.items():
        if (guesses < 0).any():
            raise ValueError(f"Missing predictions for {key} in {path}")
        _, f1 = from_confusion(confusion(truth, guesses, len(NAMES)))
        if not np.isclose(f1, scores[key], rtol=0, atol=1e-9):
            raise ValueError(f"Predictions disagree with metrics for {key} in {path}")
    return scores, labels


def compare(original, revised):
    if original.resolve() == revised.resolve():
        raise ValueError("Supply two distinct completed run directories.")
    clips, run = aligned_inputs(original, revised)
    keys = list(settings(run["budgets_run"]))
    old, old_labels = load_run(original, clips, keys)
    new, new_labels = load_run(revised, clips, keys)
    sources = [SimpleNamespace(recording_id=c["recording_id"], label=NAMES.index(c["species"])) for c in clips.values()]
    bootstrap = RecordingBootstrap(sources, run["bootstrap_replicates"], run["seed"])
    rows = []
    for key in keys:
        _, base = bootstrap.class_metrics(old_labels[key])
        _, updated = bootstrap.class_metrics(new_labels[key])
        low, high = interval(updated - base)
        rows.append(dict(zip(KEY, key), original_f1=old[key], revised_f1=new[key],
                         delta=new[key] - old[key], delta_low=low, delta_high=high))
    output = revised / "version_comparison.csv"
    write_csv(output, tuple(rows[0]), rows)
    print(f"Saved {len(rows)} paired macro F1 comparisons to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--revised", type=Path, required=True)
    args = parser.parse_args()
    compare(args.original, args.revised)
