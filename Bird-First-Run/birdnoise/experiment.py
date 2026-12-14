"""Run all model comparisons on common outer folds and inputs."""

import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from .audio import prepare_noise, prepare_recordings
from .constants import CLIP_SECONDS, FOLDS, NAMES, SNRS, SR
from .datasets import write_csv
from .evaluation import FoldResult, Setting, confusion, export, from_confusion
from .features import FEATURE_FAMILIES, FEATURE_SETS, featurize
from .models import Inference, LogMelCNN, benchmark, resolve_torch, svm

EVALUATION_CONDITIONS = ("clean", *(str(snr) for snr in SNRS))


def select(bank, indices, conditions):
    if isinstance(conditions, str):
        return bank[conditions][indices]
    data = np.empty((len(indices), *bank["clean"].shape[1:]), dtype=bank["clean"].dtype)
    for condition in np.unique(conditions):
        keep = conditions == condition
        data[keep] = bank[condition][indices[keep]]
    return data


def mixed_conditions(train, labels, seed, fold):
    rng = np.random.default_rng([seed, fold, 506])
    assignment = np.empty(len(train), dtype="U5")
    for label in range(len(NAMES)):
        positions = rng.permutation(np.flatnonzero(labels[train] == label))
        assignment[positions] = np.resize(EVALUATION_CONDITIONS, len(positions))
    return assignment


def recording_ids(train, clips, seed, fold):
    rng = np.random.default_rng([seed, fold, 312])
    return [
        rng.permutation(sorted({clips[i].recording_id for i in train if clips[i].label == label})).tolist()
        for label in range(len(NAMES))
    ]


def learning_subset(train, clips, by_class, budget):
    eligible = {source for sources in by_class for source in sources[:budget]}
    return np.array([i for i in train if clips[i].recording_id in eligible], dtype=int)


def permutation_effects(model, input_features, truth, seed, fold, kind):
    _, original = from_confusion(confusion(truth, model.predict(input_features), len(NAMES)))
    rng = np.random.default_rng([seed, fold, 601])
    results = []
    for family, columns in FEATURE_FAMILIES.items():
        for repeat in range(5):
            perturbed = input_features.copy()
            perturbed[:, columns] = input_features[rng.permutation(len(truth))][:, columns]
            _, score = from_confusion(confusion(truth, model.predict(perturbed), len(NAMES)))
            results.append({
                "model": kind, "fold": fold + 1, "feature_family": family, "repeat": repeat + 1,
                "original_macro_f1": original, "permuted_macro_f1": score, "macro_f1_drop": original - score,
            })
    return results


def available_budgets(requested, sources):
    counts = Counter((int(row["fold"]), row["species"]) for row in sources)
    totals = Counter(row["species"] for row in sources)
    cap = min(totals[name] - counts[fold, name] for fold in range(1, FOLDS + 1) for name in NAMES)
    return [budget for budget in requested if budget <= cap], cap


class Experiments:
    def __init__(self, args, corpus, representations, torch):
        self.args = args
        self.corpus = corpus
        self.representations = representations
        self.torch = torch
        self.labels = np.array([clip.label for clip in corpus.clips])
        self.fold_numbers = np.array([clip.fold for clip in corpus.clips])
        self.results = defaultdict(list)
        self.training_times = []
        self.inference_times = []
        self.importance = []
        self.subsets = []
        self.mixture = []
        self.budgets, self.budget_cap = available_budgets(args.budgets, corpus.sources)

    def fit(self, setting, train, fold, train_conditions):
        inputs = self.inputs(setting, train, train_conditions)
        started = perf_counter()
        if setting.model == "cnn":
            model = LogMelCNN(self.torch, self.args.device, self.args.epochs, self.args.seed + fold)
        else:
            model = svm(setting.model)
        model.fit(inputs, self.labels[train])
        elapsed = perf_counter() - started
        settings = vars(setting).copy()
        del settings["test_snr"]
        self.training_times.append({
            **settings, "fold": fold + 1, "seconds": elapsed, "clips": len(train),
            "recordings": len({self.corpus.clips[i].recording_id for i in train}),
        })
        if setting.model == "cnn" or setting.experiment == "clean":
            detail = f", {setting.recordings_per_species}/species" if setting.recordings_per_species else ""
            print(
                f"Fold {fold + 1}/{FOLDS} | {setting.model} {setting.experiment} "
                f"({setting.training}{detail}) | {elapsed:.1f}s training",
                flush=True,
            )
        return model

    def inputs(self, setting, indices, conditions):
        if setting.feature_set == "logmel64":
            return select(self.representations.mel, indices, conditions)
        inputs = select(self.representations.hand, indices, conditions)
        return inputs[:, FEATURE_SETS[setting.feature_set]]

    def test(self, model, setting, test, fold):
        inputs = self.inputs(setting, test, setting.test_snr)
        output = model.evaluate(inputs, self.labels[test])
        self.results[setting].append(FoldResult(test, output))
        if setting.experiment == "clean":
            self.inference_times.append({
                **vars(setting), "fold": fold + 1, "clips": len(test), "milliseconds_per_clip": benchmark(model, inputs),
            })
        return inputs, output

    def spectral_noise(self, kind, feature, clean_model, train, test, fold, mixed):
        for condition in EVALUATION_CONDITIONS[1:]:
            setting = Setting("noise_features", kind, feature, "clean", condition)
            self.test(clean_model, setting, test, fold)
        training = Setting("noise_features", kind, feature, "mixed")
        model = self.fit(training, train, fold, mixed)
        for condition in EVALUATION_CONDITIONS:
            setting = Setting("noise_features", kind, feature, "mixed", condition)
            self.test(model, setting, test, fold)

    def run_fold(self, fold):
        train = np.flatnonzero(self.fold_numbers != fold)
        test = np.flatnonzero(self.fold_numbers == fold)
        clips = self.corpus.clips
        groups = recording_ids(train, clips, self.args.seed, fold)
        budgets = self.budgets if "learning" in self.args.experiments else []
        smaller = {count: learning_subset(train, clips, groups, count) for count in budgets}
        for count in smaller:
            for label, source_ids in enumerate(groups):
                self.subsets.extend({
                    "fold": fold + 1, "recordings_per_species": count,
                    "species": NAMES[label], "recording_id": source_id,
                } for source_id in source_ids[:count])
        noise_test = "noise" in self.args.experiments
        mixed = mixed_conditions(train, self.labels, self.args.seed, fold) if noise_test else None
        if mixed is not None:
            self.mixture.extend({
                "fold": fold + 1, "recording_id": clips[index].recording_id,
                "clip_id": clips[index].id, "training_snr": condition,
            } for index, condition in zip(train, mixed, strict=True))
        fusion_inputs = defaultdict(dict)

        for kind in self.args.models:
            feature_set = "logmel64" if kind == "cnn" else "all12"
            base = Setting("clean", kind, feature_set)
            model = self.fit(base, train, fold, "clean")
            baseline_x, baseline = self.test(model, base, test, fold)
            fusion_inputs["clean", "clean"][kind] = baseline
            compare_features = "features" in self.args.experiments and kind != "cnn"
            if compare_features:
                self.importance.extend(permutation_effects(
                    model, baseline_x, self.labels[test], self.args.seed, fold, kind
                ))
            if kind != "cnn":
                for feature in FEATURE_SETS:
                    if feature == "all12":
                        continue
                    compare_noise = noise_test and feature in {"spectral5", "spectral12"}
                    if not (compare_features or compare_noise):
                        continue
                    setting = Setting("features" if compare_features else "noise_features", kind, feature)
                    feature_model = self.fit(setting, train, fold, "clean")
                    self.test(feature_model, setting, test, fold)
                    if compare_noise:
                        self.spectral_noise(kind, feature, feature_model, train, test, fold, mixed)
            if noise_test:
                for condition in EVALUATION_CONDITIONS[1:]:
                    setting = Setting("noise", kind, feature_set, "clean", condition)
                    _, output = self.test(model, setting, test, fold)
                    fusion_inputs["clean", condition][kind] = output
                training = Setting("noise", kind, feature_set, "mixed")
                robust = self.fit(training, train, fold, mixed)
                for condition in EVALUATION_CONDITIONS:
                    setting = Setting("noise", kind, feature_set, "mixed", condition)
                    _, output = self.test(robust, setting, test, fold)
                    fusion_inputs["mixed", condition][kind] = output
            for budget, subset in smaller.items():
                setting = Setting("learning", kind, feature_set, recordings_per_species=budget)
                self.test(self.fit(setting, subset, fold, "clean"), setting, test, fold)

        if {"layered", "cnn"} <= set(self.args.models):
            for (train_mode, condition), inputs in fusion_inputs.items():
                scores = (inputs["layered"].scores + inputs["cnn"].scores) / 2.0
                setting = Setting("fusion", "fusion", "score_average", train_mode, condition)
                self.results[setting].append(FoldResult(test, Inference(scores.argmax(axis=1), scores)))


def known_versions():
    installed = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "scikit-learn", "soundfile", "matplotlib", "torch", "threadpoolctl"):
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            continue
    return installed


def table_if_present(path, rows):
    if rows:
        write_csv(path, tuple(rows[0]), rows)


def run(args):
    started = perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    noise_path = args.data / "noise.csv"
    use_noise = "noise" in args.experiments
    noise_manifest = noise_path if use_noise and not args.white_only else None
    torch = resolve_torch(args.device, args.threads) if "cnn" in args.models else None

    with threadpool_limits(limits=1, user_api="blas"):
        corpus = prepare_recordings(args.data / "birds.csv", args.clips_per_source, args.seed)
        table_if_present(output / "recordings.csv", corpus.sources)
        table_if_present(output / "excluded_recordings.csv", corpus.excluded)
        print(f"Corpus | {len(corpus.sources)} source recordings, {len(corpus.clips)} five-second clips", flush=True)
        noise = prepare_noise(corpus.clips, noise_manifest, corpus.sources, args.seed) if use_noise else []
        features = featurize(corpus.clips, noise, use_noise, torch is not None)
        runner = Experiments(args, corpus, features, torch)
        if "learning" in args.experiments:
            print(f"Matched learning budgets | {runner.budgets} (largest supported: {runner.budget_cap})", flush=True)
        for fold in range(FOLDS):
            runner.run_fold(fold)
        print("Estimating recording-bootstrap intervals and exporting results", flush=True)
        export(output, runner.results, corpus.clips, noise, args.bootstrap, args.seed)

    table_if_present(output / "training_times.csv", runner.training_times)
    table_if_present(output / "inference_times.csv", runner.inference_times)
    table_if_present(output / "feature_importance.csv", runner.importance)
    table_if_present(output / "learning_train_recordings.csv", runner.subsets)
    table_if_present(output / "mixed_training_assignments.csv", runner.mixture)
    table_if_present(output / "clips.csv", [
        {
            "recording_id": clip.recording_id, "clip_id": clip.id,
            "species": NAMES[clip.label], "fold": clip.fold + 1, "start_s": clip.start,
            "noise_family": noise[index].family if noise else "",
            "noise_source_id": noise[index].source_id if noise else "",
        } for index, clip in enumerate(corpus.clips)
    ])
    counts = Counter(clip.label for clip in corpus.clips)
    run_info = {
        "version": __version__, "origin": corpus.origin, "seed": args.seed, "folds": FOLDS, "bootstrap_replicates": args.bootstrap,
        "sample_rate_hz": SR, "clip_duration_s": CLIP_SECONDS, "clips_per_source_cap": args.clips_per_source,
        "cnn_epochs": args.epochs, "cnn_device": args.device, "cnn_threads": args.threads,
        "processor": platform.processor(), "platform": platform.platform(), "software": known_versions(),
        "experiments": args.experiments, "models": args.models, "input_recordings": len(corpus.sources) + len(corpus.excluded),
        "recordings": len(corpus.sources), "clips": len(corpus.clips), "exclusions": len(corpus.excluded),
        "species": [
            {
                "name": name, "clips": counts[label], "recordings": sum(row["species"] == name for row in corpus.sources),
                "A": sum(row["species"] == name and row.get("quality") == "A" for row in corpus.sources),
                "B": sum(row["species"] == name and row.get("quality") == "B" for row in corpus.sources),
            } for label, name in enumerate(NAMES)
        ],
        "noise_clip_counts": dict(Counter(item.family for item in noise)),
        "noise_source_counts": {
            family: len({item.source_id for item in noise if item.family == family}) for family in {item.family for item in noise}
        },
        "budgets_requested": args.budgets if "learning" in args.experiments else [],
        "budgets_run": runner.budgets if "learning" in args.experiments else [],
        "budget_cap": runner.budget_cap, "feature_seconds": features.seconds,
        "total_seconds": perf_counter() - started,
    }
    (output / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")

    from .plots import plot_results

    plot_results(output)
    print(f"Saved scores to {output / 'metrics.csv'}", flush=True)
