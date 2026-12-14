"""Predict one of the six focal species from a recording, or refit the demo CNN."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from birdnoise.audio import mix_at_snr, prepare_noise, prepare_recordings, read_mono, select_windows
from birdnoise.constants import DEFAULT_SEED, FOLDS, NAMES
from birdnoise.experiment import mixed_conditions
from birdnoise.features import extract
from birdnoise.models import LogMelCNN, resolve_torch

DEFAULT_MODEL = Path(__file__).with_name("classifier.pt")


def refit(data, path, torch, cnn):
    """Use every recording for this separate demonstration fit. Never score it as a test fold."""
    if path.exists():
        raise FileExistsError(f"Choose a new --model file to preserve {path}.")
    corpus = prepare_recordings(data / "birds.csv", 6, DEFAULT_SEED)
    noise = prepare_noise(corpus.clips, data / "noise.csv", corpus.sources, DEFAULT_SEED)
    labels = np.array([c.label for c in corpus.clips])
    settings = mixed_conditions(np.arange(len(labels)), labels, DEFAULT_SEED, FOLDS)
    inputs = []
    for clip, background, level in zip(corpus.clips, noise, settings, strict=True):
        audio = clip.signal if level == "clean" else mix_at_snr(clip.signal, background.signal, int(level))
        inputs.append(extract(audio)[1])
    print(f"Fitting on {len(corpus.sources)} recordings and {len(inputs)} mixed-training clips.", flush=True)
    cnn.fit(np.stack(inputs), labels)
    with path.open("xb") as stream:
        torch.save({"species": list(NAMES), "weights": cnn.model.state_dict()}, stream)
    print(f"Saved {path}. This full-data fit has no held-out score.")


def identify(audio, path, torch, cnn):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["species"]) != NAMES:
        raise ValueError("Checkpoint labels do not match this project.")
    cnn.model.load_state_dict(checkpoint["weights"])
    windows = select_windows(read_mono(audio), 6)
    images = np.stack([extract(clip)[1] for _, clip in windows])
    scores = cnn.evaluate(images, None).scores
    print("Best match among six species only. Other sounds also receive a label.")
    print("Recording:", NAMES[scores.mean(axis=0).argmax()])
    for (start, _), guess in zip(windows, scores.argmax(axis=1), strict=True):
        print(f"  {start:6.1f} to {start + 5:6.1f} s    {NAMES[guess]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, help="At least five seconds of non-silent audio")
    parser.add_argument("--fit", type=Path, help="Refit using a directory with birds.csv and noise.csv")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="CNN checkpoint (default classifier.pt)")
    args = parser.parse_args()
    if (args.audio is None) == (args.fit is None):
        parser.error("Supply an audio file or --fit DATA, one at a time.")
    torch = resolve_torch("cpu", 4)
    cnn = LogMelCNN(torch, "cpu", 16, DEFAULT_SEED + FOLDS)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            if args.fit:
                refit(args.fit, args.model, torch, cnn)
            else:
                identify(args.audio, args.model, torch, cnn)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
