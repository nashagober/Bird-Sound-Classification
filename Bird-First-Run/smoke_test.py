"""Offline smoke test with temporary, synthetic recordings and one CNN epoch."""

import argparse
import csv
import gzip
from collections import defaultdict
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from sklearn.metrics import accuracy_score, f1_score

from birdnoise.audio import mix_at_snr, prepare_recordings, rms
from birdnoise.constants import FOLDS, MELS, NAMES, SAMPLES, SNRS, SPECIES, SR
from birdnoise.datasets import FIELDS, read_csv, write_csv
from birdnoise.experiment import run
from birdnoise.features import CNN_FRAMES, FEATURE_SETS, FRAME_COUNT, band_contrast


def check_signal(rng):
    bird, noise = rng.normal(size=(2, SAMPLES)).astype(np.float32)
    for snr in SNRS:
        added = mix_at_snr(bird, noise, snr) - bird
        np.testing.assert_allclose(20 * np.log10(rms(bird) / rms(added)), snr, atol=1e-5)

    # Doubling waveform amplitude adds log(4) to the log-power spectrogram.
    mel = rng.normal(size=(FRAME_COUNT, MELS))
    reference = band_contrast(mel)
    assert FEATURE_SETS["original12"] + FEATURE_SETS["contrast"] == FEATURE_SETS["all12"]
    assert reference[0].shape == (2 * MELS,) and reference[1].shape == (MELS, CNN_FRAMES)
    for original, louder in zip(reference, band_contrast(mel + np.log(4))):
        assert np.isfinite(original).all() and original.max() > 0
        np.testing.assert_allclose(original, louder, atol=1e-6)


def make_fixture(data, rng):
    # Two clips per source expose any accidental split of one recording across folds.
    t = np.arange(2 * SAMPLES) / SR
    rows, noise = [], []
    for label, (common, scientific) in enumerate(SPECIES):
        envelope = 0.12 * np.maximum(np.sin(2 * np.pi * (2 + label) * t), 0.0) ** 2
        for index in range(FOLDS):
            stem = f"DEMO-{label}-{index}"
            tone = np.sin(2 * np.pi * (550 + label * 260 + index * 13) * t)
            sf.write(data / f"{stem}.wav", envelope * tone + rng.normal(0, 0.016, len(t)), SR)
            rows.append(dict(recording_id=stem, species=common, scientific_name=scientific,
                             path=f"{stem}.wav", quality="synthetic"))
    sf.write(data / "short.wav", t[:SR], SR)
    rows.append(dict(rows[0], recording_id="DEMO-short", path="short.wav"))
    write_csv(data / "birds.csv", FIELDS, rows + [rows[0]])
    with np.testing.assert_raises_regex(ValueError, "unique"):
        prepare_recordings(data / "birds.csv", 2, 5424)
    write_csv(data / "birds.csv", FIELDS, rows)
    for fold in range(1, FOLDS + 1):
        stem = f"background-{fold}"
        sf.write(data / f"{stem}.wav", rng.normal(0, 0.05, SAMPLES), SR)
        noise.append(dict(recording_id=stem, noise_source_id=stem, family="esc50", noise_fold=fold,
                          path=f"{stem}.wav", recordist="Synthetic", source_url="urn:synthetic:" + stem,
                          license="https://creativecommons.org/publicdomain/zero/1.0/"))
    write_csv(data / "noise.csv", FIELDS, noise)


def check_splits(output):
    excluded = read_csv(output / "excluded_recordings.csv")
    assert [r["recording_id"] for r in excluded] == ["DEMO-short"]
    recordings = read_csv(output / "recordings.csv")
    folds = {r["recording_id"]: r["fold"] for r in recordings}
    assert len(folds) == len(recordings) == FOLDS * len(NAMES)
    clips = read_csv(output / "clips.csv")
    assert len({r["clip_id"] for r in clips}) == len(clips) == 2 * len(folds)
    assert {r["noise_family"] for r in clips} == {"esc50", "white"}
    for row in clips:
        assert row["fold"] == folds[row["recording_id"]]
        expected = row["clip_id"] if row["noise_family"] == "white" else "background-" + row["fold"]
        assert row["noise_source_id"] == expected

    mixed = read_csv(output / "mixed_training_assignments.csv")
    subsets = defaultdict(set)
    for row in read_csv(output / "learning_train_recordings.csv"):
        assert folds[row["recording_id"]] != row["fold"]
        subsets[row["fold"], row["species"], int(row["recordings_per_species"])].add(row["recording_id"])
    for fold in set(folds.values()):
        training = sorted(r["clip_id"] for r in clips if r["fold"] != fold)
        assert sorted(r["clip_id"] for r in mixed if r["fold"] == fold) == training
        for species in NAMES:
            small, medium, full = (subsets[fold, species, n] for n in (2, 3, 4))
            assert small < medium < full and [len(small), len(medium), len(full)] == [2, 3, 4]
    return {r["clip_id"]: r for r in clips}


def check_predictions(output, clips):
    key = itemgetter("experiment", "model", "feature_set", "training", "test_snr", "recordings_per_species")
    predictions = defaultdict(dict)
    with gzip.open(output / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            clip_id = row["clip_id"]
            assert row["fold"] == clips[clip_id]["fold"] and row["truth"] == clips[clip_id]["species"]
            group = predictions[key(row)]
            assert clip_id not in group
            group[clip_id] = row["prediction"]
    metrics = read_csv(output / "metrics.csv")
    assert {"all12", "original12", "contrast", "logmel64"} <= {r["feature_set"] for r in metrics}
    assert {r["model"] for r in metrics if r["experiment"] == "clean"} == {"layered", "ovr", "ovo", "cnn"}
    truth = [clip["species"] for clip in clips.values()]
    for row in metrics:
        group = predictions.pop(key(row))
        assert group.keys() == clips.keys()
        guesses = [group[i] for i in clips]
        np.testing.assert_allclose(float(row["accuracy"]), accuracy_score(truth, guesses))
        np.testing.assert_allclose(float(row["macro_f1"]), f1_score(truth, guesses, average="macro"))
    assert not predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", nargs="?", default=Path("."), type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(809)
    check_signal(rng)
    with TemporaryDirectory(dir=args.scratch, prefix="smoke-") as temporary:
        data = Path(temporary)
        output = data / "result"
        make_fixture(data, rng)
        run(argparse.Namespace(
            data=data, output=output, models=["layered", "ovr", "ovo", "cnn"],
            experiments=["clean", "features", "noise", "learning"], budgets=[2, 3, 4],
            clips_per_source=2, epochs=1, bootstrap=20, threads=2, device="cpu", seed=5424,
            white_only=False,
        ))
        assert (output / "run.json").is_file()
        figures = {"clean_confusions.png", "noise_robustness.png", "learning_curves.png"}
        assert {p.name for p in output.glob("*.png")} == figures
        assert all((output / name).stat().st_size > 0 for name in figures)
        assert all(p.suffix in {".csv", ".gz", ".json", ".png"} for p in output.iterdir())
        check_predictions(output, check_splits(output))
    print("Synthetic end-to-end check passed.", flush=True)


if __name__ == "__main__":
    main()
