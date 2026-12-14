"""Recording-level folds, five-second clips, and controlled noise mixing."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal
from sklearn.model_selection import StratifiedKFold

from .constants import FOLDS, NAMES, SAMPLES, SR
from .datasets import permits_mixing, read_csv, sha256

BIRD_BAND = signal.butter(3, (300, 10500), btype="bandpass", fs=SR, output="sos")


class ShortRecording(ValueError):
    """The selected region does not contain a full five-second window."""


@dataclass(frozen=True)
class Clip:
    recording_id: str
    label: int
    start: float
    fold: int
    signal: np.ndarray

    @property
    def id(self):
        return f"{self.recording_id}#{round(self.start * SR)}"


@dataclass(frozen=True)
class RecordingSet:
    clips: list
    sources: list
    excluded: list
    origin: str


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def read_mono(path):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"Empty or non-finite waveform: {path}")
    if sample_rate != SR:
        factor = gcd(sample_rate, SR)
        samples = signal.resample_poly(samples, SR // factor, sample_rate // factor)
    return samples


def normalized(audio):
    centered = audio - audio.mean()
    level = rms(centered)
    if level < 1e-7:
        raise ValueError("Silent audio")
    return (centered * (0.05 / level)).astype(np.float32)


def select_windows(audio, count, start_s=0.0, stop_s=None):
    start = round(start_s * SR)
    stop = min(len(audio), round(stop_s * SR)) if stop_s is not None else len(audio)
    if not 0 <= start < stop or stop - start < SAMPLES:
        raise ShortRecording("At least one complete five-second window is required")
    occupied = (stop - start) // SAMPLES
    windows = audio[start:start + occupied * SAMPLES].reshape(occupied, SAMPLES)
    filtered = signal.sosfilt(BIRD_BAND, windows, axis=-1)
    short_rms = np.sqrt(np.mean(filtered.reshape(occupied, -1, SR // 40) ** 2, axis=-1))
    active = np.quantile(short_rms, 0.90, axis=-1)
    quiet = np.quantile(short_rms, 0.30, axis=-1)
    activity = np.sqrt(active * np.maximum(active - quiet, active * 0.05))
    selected = []
    for index in np.argsort(-activity, kind="stable"):
        try:
            crop = normalized(windows[index])
        except ValueError:
            continue
        selected.append(((start + index * SAMPLES) / SR, crop))
        if len(selected) == count:
            break
    if not selected:
        raise ValueError("No non-silent five-second windows")
    return sorted(selected, key=lambda window: window[0])


def resolve_audio(manifest, row):
    directory = manifest.parent.resolve()
    path = (directory / row["path"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Audio path must stay beside the manifest: {row['path']}")
    return path


def assign_folds(source_ids, labels, seed):
    counts = Counter(labels)
    if set(counts) != set(range(len(NAMES))) or min(counts.values()) < FOLDS:
        available = ", ".join(f"{name} {counts.get(i, 0)}" for i, name in enumerate(NAMES))
        raise ValueError(f"Five-fold evaluation needs at least five sources per species. Found {available}.")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Each original recording must occur once in the source list")
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    return {
        source_ids[index]: fold
        for fold, (_, test) in enumerate(splitter.split(source_ids, labels))
        for index in test
    }


def prepare_recordings(manifest, clips_per_source, seed):
    sources = sorted(read_csv(manifest), key=lambda row: row["recording_id"])
    ids = [row["recording_id"] for row in sources]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("birds.csv needs unique, nonempty recording IDs")
    accepted, excluded, windows = [], [], []
    hashes = {}
    synthetic = all(row["recording_id"].startswith("DEMO-") for row in sources)
    for row in sources:
        source = row["recording_id"]
        if row["species"] not in NAMES:
            raise ValueError(f"Unknown species for {source}: {row['species']}")
        if not synthetic and not (
            row.get("recordist") and row.get("source_url") and permits_mixing(row.get("license", ""))
        ):
            raise ValueError(f"Missing attribution or a license allowing adaptation for {source}")
        path = resolve_audio(manifest, row)
        try:
            checksum = sha256(path)
            if row.get("sha256") and row["sha256"] != checksum:
                raise ValueError("Audio SHA-256 differs from the manifest")
            if checksum in hashes:
                other_source, other_species = hashes[checksum]
                if other_species != row["species"]:
                    raise RuntimeError(f"Audio content repeats across labels: {source} and {other_source}")
                raise ValueError(f"Exact duplicate of {other_source}")
            start = float(row.get("start_s") or 0)
            stop = float(row["stop_s"]) if row.get("stop_s") else None
            crops = select_windows(read_mono(path), clips_per_source, start, stop)
        except (OSError, sf.LibsndfileError) as error:
            raise RuntimeError(f"Cannot read {source}. Check or restore the dataset.") from error
        except ShortRecording as error:
            excluded.append({"recording_id": source, "reason": str(error)})
            continue
        accepted.append({**row, "sha256": checksum})
        windows.append(crops)
        hashes[checksum] = (source, row["species"])
    labels = [NAMES.index(row["species"]) for row in accepted]
    folds = assign_folds([row["recording_id"] for row in accepted], labels, seed)
    clips = []
    for row, label, crops in zip(accepted, labels, windows, strict=True):
        name = row["recording_id"]
        row["fold"] = folds[name] + 1
        clips.extend(Clip(name, label, start, folds[name], waveform) for start, waveform in crops)
    return RecordingSet(clips, accepted, excluded, "synthetic" if synthetic else "field recordings")


@dataclass(frozen=True)
class Noise:
    family: str
    source_id: str
    signal: np.ndarray


def prepare_noise(clips, manifest, sources, seed):
    """Use a separate noise-source pool for each of the five outer folds."""
    bank = defaultdict(list)
    source_folds = {}
    hash_folds = {}
    bird_ids = {row["recording_id"] for row in sources}
    bird_hashes = {row["sha256"] for row in sources}
    if manifest is not None:
        for row in read_csv(manifest):
            family, source = row["family"], row["noise_source_id"]
            fold = int(row["noise_fold"]) - 1
            if family not in {"esc50", "animal"} or not source or not 0 <= fold < FOLDS:
                raise ValueError(f"Invalid noise family, source, or fold for {row['recording_id']}")
            if not (row.get("recordist") and row.get("source_url") and permits_mixing(row.get("license", ""))):
                raise ValueError(f"Missing attribution or adaptation license for noise {source}")
            if family == "animal" and row.get("species") in NAMES:
                raise ValueError(f"Target species present in noise manifest: {source}")
            path = resolve_audio(manifest, row)
            checksum = sha256(path)
            if row.get("sha256") and row["sha256"] != checksum:
                raise ValueError(f"Noise SHA-256 differs from the manifest: {source}")
            if row["recording_id"] in bird_ids or source in bird_ids or checksum in bird_hashes:
                raise ValueError(f"Noise reuses a target recording: {source}")
            if source_folds.setdefault(source, fold) != fold or hash_folds.setdefault(checksum, fold) != fold:
                raise ValueError(f"Noise origin repeats across folds: {source}")
            _, audio = select_windows(read_mono(path), 1)[0]
            bank[fold, family].append(Noise(family, source, audio))
        if not bank:
            raise ValueError("No backgrounds found in noise.csv. Restore the manifest or request --white-only.")

    families = ["white", *sorted({family for _, family in bank})]
    for family in families[1:]:
        if any(not bank[fold, family] for fold in range(FOLDS)):
            raise ValueError(f"Every fold needs a disjoint pool of {family} noise recordings")
    assigned = [None] * len(clips)
    for fold in range(FOLDS):
        for label in range(len(NAMES)):
            indices = [i for i, clip in enumerate(clips) if clip.fold == fold and clip.label == label]
            rng = np.random.default_rng([seed, fold, label, 245])
            for position, index in enumerate(rng.permutation(indices)):
                family = families[position % len(families)]
                if family == "white":
                    white = rng.standard_normal(SAMPLES, dtype=np.float32)
                    assigned[index] = Noise(family, clips[index].id, normalized(white))
                else:
                    pool = bank[fold, family]
                    assigned[index] = pool[int(rng.integers(len(pool)))]
    return assigned


def mix_at_snr(audio, noise, snr_db):
    """SNR uses whole-clip RMS, with no waveform clipping after summation."""
    coefficient = rms(audio) / rms(noise) * 10.0 ** (-snr_db / 20.0)
    return audio + np.float32(coefficient) * noise
