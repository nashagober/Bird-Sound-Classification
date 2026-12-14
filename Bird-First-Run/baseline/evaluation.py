"""Out-of-fold metrics, correlated-recording intervals, and audit tables."""

import csv
import gzip
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score

from .constants import GROUP_NAMES, NAMES
from .datasets import write_csv
from .models import GROUP, Inference


@dataclass(frozen=True)
class Setting:
    experiment: str
    model: str
    feature_set: str
    training: str = "clean"
    test_snr: str = "clean"
    recordings_per_species: int = 0


@dataclass(frozen=True)
class FoldResult:
    indices: np.ndarray
    inference: Inference


def confusion(truth, guess, n_classes):
    return np.bincount(truth * n_classes + guess, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def divide(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator != 0
    )


def from_confusion(matrix):
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    f1 = divide(2 * correct, matrix.sum(axis=-1) + matrix.sum(axis=-2))
    return correct.sum(axis=-1) / matrix.sum(axis=(-2, -1)), f1.mean(axis=-1)


class RecordingBootstrap:
    """Share resamples across models for paired comparisons."""

    def __init__(self, clips, iterations, seed):
        recordings = sorted({clip.recording_id for clip in clips})
        lookup = {recording: i for i, recording in enumerate(recordings)}
        self.group_ids = np.array([lookup[clip.recording_id] for clip in clips])
        self.truth = np.array([clip.label for clip in clips])
        source_labels = np.empty(len(recordings), dtype=int)
        source_labels[self.group_ids] = self.truth
        self.weights = np.zeros((iterations, len(recordings)), dtype=np.int32)
        rng = np.random.default_rng([seed, 991])
        for label in range(len(NAMES)):
            indices = np.flatnonzero(source_labels == label)
            self.weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), iterations)

    def class_metrics(self, labels):
        shape = (self.weights.shape[1], len(NAMES), len(NAMES))
        counts = np.zeros(shape, dtype=np.int32)
        np.add.at(counts, (self.group_ids, self.truth, labels), 1)
        resampled = (self.weights @ counts.reshape(shape[0], -1)).reshape(-1, *shape[1:])
        return from_confusion(resampled)

    def ratio(self, numerator, denominator=None):
        size = self.weights.shape[1]
        source_total = np.bincount(self.group_ids, weights=numerator, minlength=size)
        if denominator is not None:
            source_count = np.bincount(self.group_ids, weights=denominator, minlength=size)
        else:
            source_count = np.bincount(self.group_ids, minlength=size)
        return divide(self.weights @ source_total, self.weights @ source_count)

    def average_precision(self, scores):
        # Sort once per species and evaluate weighted precision-recall at ties.
        n_bootstrap = len(self.weights)
        values = np.zeros(n_bootstrap)
        for label in range(len(NAMES)):
            order = np.argsort(-scores[:, label], kind="stable")
            sorted_scores = scores[order, label]
            thresholds = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
            is_positive = self.truth[order] == label
            groups = self.group_ids[order]
            for start in range(0, n_bootstrap, 128):
                subset = slice(start, start + 128)
                multiplicity = self.weights[subset, :][:, groups]
                total = np.cumsum(multiplicity, axis=1, dtype=np.int32)[:, thresholds]
                true_positive = np.cumsum(multiplicity * is_positive, axis=1, dtype=np.int32)[:, thresholds]
                increments = np.diff(true_positive, axis=1, prepend=0)
                weighted_precision = (increments * divide(true_positive, total)).sum(axis=1)
                values[subset] += divide(weighted_precision, true_positive[:, -1])
        return values / len(NAMES)


def interval(values):
    return tuple(float(item) for item in np.quantile(values, (0.025, 0.975)))


def add_interval(row, key, estimate, samples):
    row[key] = float(estimate)
    row[f"{key}_low"], row[f"{key}_high"] = interval(samples)


def collect(folds, clip_count):
    indices = np.concatenate([part.indices for part in folds])
    order = np.argsort(indices)
    if not np.array_equal(indices[order], np.arange(clip_count)):
        raise ValueError("Each setting must predict every clip once in an outer test fold")

    def combine(attribute):
        return np.concatenate([getattr(part.inference, attribute) for part in folds], axis=0)[order]

    layered = folds[0].inference.routes is not None
    return Inference(
        combine("labels"), combine("scores"),
        combine("routes") if layered else None,
        combine("oracle") if layered else None,
    )


def rank_ap(truth, scores):
    return float(average_precision_score(np.eye(len(NAMES))[truth], scores, average="macro"))


ROUTING_KEYS = ("routing_accuracy", "leaf_accuracy_correct_route", "oracle_accuracy", "oracle_gain")


def routing_metrics(prediction, truth, bootstrap):
    if prediction.routes is None:
        return {key + suffix: "" for key in ROUTING_KEYS for suffix in ("", "_low", "_high")}
    correct_route = prediction.routes == GROUP[truth]
    correct = prediction.labels == truth
    oracle = prediction.oracle == truth
    result = {}
    add_interval(result, "routing_accuracy", correct_route.mean(), bootstrap.ratio(correct_route))
    leaf = correct.sum() / correct_route.sum() if correct_route.any() else 0.0
    add_interval(result, "leaf_accuracy_correct_route", leaf, bootstrap.ratio(correct, correct_route))
    add_interval(result, "oracle_accuracy", oracle.mean(), bootstrap.ratio(oracle))
    gain = oracle & ~correct
    add_interval(result, "oracle_gain", gain.mean(), bootstrap.ratio(gain))
    return result


def family_breakdown(key, truth, output, clips, noise):
    if key.test_snr == "clean":
        return []
    rows = []
    for family in sorted({item.family for item in noise}):
        mask = np.array([item.family == family for item in noise])
        counts = confusion(truth[mask], output.labels[mask], len(NAMES))
        accuracy, macro_f1 = from_confusion(counts)
        rows.append({
            **asdict(key), "noise_family": family, "clips": int(mask.sum()),
            "recordings": len({clip.recording_id for clip, keep in zip(clips, mask) if keep}),
            "classes_present": len(set(truth[mask])), "accuracy": accuracy, "macro_f1": macro_f1,
        })
    return rows


def write_predictions(path, outputs, clips, noise):
    score_fields = [f"score_{name}" for name in NAMES]
    fields = list(asdict(next(iter(outputs)))) + [
        "fold", "recording_id", "clip_id", "start_s", "truth", "prediction", "noise_family", "noise_source_id",
        "true_group", "routed_group", "oracle_prediction",
    ] + score_fields
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for setting, output in outputs.items():
            metadata = tuple(asdict(setting).values())
            for i, clip in enumerate(clips):
                takes_noise = setting.test_snr != "clean"
                routed = GROUP_NAMES[output.routes[i]] if output.routes is not None else ""
                oracle = NAMES[output.oracle[i]] if output.oracle is not None else ""
                writer.writerow((
                    *metadata, clip.fold + 1, clip.recording_id, clip.id, clip.start, NAMES[clip.label],
                    NAMES[output.labels[i]], noise[i].family if takes_noise else "",
                    noise[i].source_id if takes_noise else "", GROUP_NAMES[GROUP[clip.label]],
                    routed, oracle, *(f"{score:.8g}" for score in output.scores[i]),
                ))


def export(path, folds, clips, noise, iterations, seed):
    bootstrap = RecordingBootstrap(clips, iterations, seed)
    truth = bootstrap.truth
    outputs = {key: collect(results, len(clips)) for key, results in folds.items()}
    summaries, matrices, families = [], [], []
    f1_resamples = {}
    for setting, output in outputs.items():
        metadata = asdict(setting)
        counts = confusion(truth, output.labels, len(NAMES))
        accuracy, macro_f1 = from_confusion(counts)
        accuracy_samples, f1_samples = bootstrap.class_metrics(output.labels)
        f1_resamples[setting] = f1_samples
        row = {
            **metadata, "clips": len(clips), "recordings": bootstrap.weights.shape[1],
        }
        add_interval(row, "accuracy", accuracy, accuracy_samples)
        add_interval(row, "macro_f1", macro_f1, f1_samples)
        add_interval(row, "macro_ap", rank_ap(truth, output.scores), bootstrap.average_precision(output.scores))
        row.update(routing_metrics(output, truth, bootstrap))
        summaries.append(row)
        families.extend(family_breakdown(setting, truth, output, clips, noise))

        for kind, labels, table in [
            ("species", NAMES, counts),
            *([("routing", GROUP_NAMES, confusion(GROUP[truth], output.routes, 2))] if output.routes is not None else []),
        ]:
            matrices.extend({
                **metadata, "level": kind, "truth": actual, "prediction": predicted, "clips": int(table[i, j]),
            } for i, actual in enumerate(labels) for j, predicted in enumerate(labels))

    write_csv(path / "metrics.csv", tuple(summaries[0]), summaries)
    write_csv(path / "confusion_matrices.csv", tuple(matrices[0]), matrices)
    if families:
        write_csv(path / "noise_family_metrics.csv", tuple(families[0]), families)
    write_predictions(path / "predictions.csv.gz", outputs, clips, noise)

    by_setting = {setting: row for setting, row in zip(outputs, summaries, strict=True)}
    comparisons = []
    clean = {key.model: key for key in outputs if key.experiment == "clean"}
    if "layered" in clean:
        for other in ("ovr", "ovo", "cnn"):
            if other in clean:
                comparisons.append(("Clean comparison", clean["layered"], clean[other]))
    noisy = defaultdict(dict)
    for key in outputs:
        if key.experiment == "noise" and key.test_snr == "0":
            noisy[key.model][key.training] = key
    for model, modes in noisy.items():
        if {"mixed", "clean"} <= set(modes):
            comparisons.append(("0 dB augmentation effect", modes["mixed"], modes["clean"]))
        if model in clean and "clean" in modes:
            comparisons.append(("0 dB vs clean, clean training", modes["clean"], clean[model]))
    paired = []
    for contrast, first, second in comparisons:
        key_data = {
            "contrast": contrast, "first_model": first.model, "second_model": second.model,
            "first_training": first.training, "second_training": second.training,
        }
        difference = by_setting[first]["macro_f1"] - by_setting[second]["macro_f1"]
        add_interval(key_data, "macro_f1_difference", difference, f1_resamples[first] - f1_resamples[second])
        paired.append(key_data)
    if paired:
        write_csv(path / "paired_comparisons.csv", tuple(paired[0]), paired)
