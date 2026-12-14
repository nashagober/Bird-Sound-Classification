"""Frame-based audio features and shared log-mel inputs."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import fft, ndimage, signal

from .audio import mix_at_snr
from .constants import FRAME, HOP, MELS, SAMPLES, SNRS, SR

FFT_SIZE = 1024
FRAME_COUNT = 1 + (SAMPLES - FRAME) // HOP
POOL = 3
CNN_FRAMES = FRAME_COUNT // POOL
FRAME_RATE = SR / HOP
WINDOW = signal.windows.hann(FRAME, sym=False).astype(np.float32)
BINS = fft.rfftfreq(FFT_SIZE, 1 / SR).astype(np.float32)
TRACK_BAND = (BINS >= 250) & (BINS <= 10500)
RATES = np.array([0.50, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16])
EPS = 1e-10

SPECTRAL = tuple(
    f"mfcc{i:02}_{stat}" for i in range(12) for stat in ("mean", "sd")
) + tuple(
    f"{measure}_{stat}"
    for measure in ("centroid_hz", "flatness", "bandwidth_hz", "zero_crossing_rate")
    for stat in ("mean", "sd")
)
TEMPORAL = tuple(f"rhythm_{rate:g}_hz" for rate in RATES) + (
    "rhythm_peak_hz", "rhythm_peak_similarity", "syllables_per_second",
    "interval_mean_s", "interval_sd_s", "interval_median_s", "interval_cv", "activity_fraction",
)
FREQUENCY = (
    "dominant_mean_hz", "dominant_sd_hz", "dominant_range_hz", "dominant_slope_hz_per_s",
    "spectral_peak_count_mean", "spectral_peak_count_sd",
)
CONTRAST = tuple(f"band_{i:02}_{s}" for s in ("rms", "peak") for i in range(MELS))
FEATURE_NAMES = SPECTRAL + TEMPORAL + FREQUENCY + CONTRAST
SPECTRAL5 = (*range(10), *range(24, len(SPECTRAL)))
TEMPORAL_COLS = tuple(range(len(SPECTRAL), len(SPECTRAL) + len(TEMPORAL)))
FREQUENCY_COLS = tuple(range(len(SPECTRAL) + len(TEMPORAL), len(FEATURE_NAMES) - len(CONTRAST)))
CONTRAST_COLS = tuple(range(len(FEATURE_NAMES) - len(CONTRAST), len(FEATURE_NAMES)))
FEATURE_SETS = {
    "spectral5": SPECTRAL5,
    "spectral12": tuple(range(len(SPECTRAL))),
    "temporal": TEMPORAL_COLS,
    "frequency": FREQUENCY_COLS,
    "original12": tuple(range(len(FEATURE_NAMES) - len(CONTRAST))),
    "contrast": CONTRAST_COLS,
    "all5": SPECTRAL5 + TEMPORAL_COLS + FREQUENCY_COLS + CONTRAST_COLS,
    "all12": tuple(range(len(FEATURE_NAMES))),
}
FEATURE_FAMILIES = {
    "timbral/spectral": FEATURE_SETS["spectral12"],
    "temporal": TEMPORAL_COLS,
    "frequency track": FREQUENCY_COLS,
    "band contrast": CONTRAST_COLS,
}


def mel_basis():
    bounds = 2595 * np.log10(1 + np.array([150, 11000]) / 700)
    edges = 700 * (10 ** (np.linspace(*bounds, MELS + 2) / 2595) - 1)
    filters = np.asarray([
        np.interp(BINS, [left, middle, right], [0.0, 1.0, 0.0], left=0.0, right=0.0)
        for left, middle, right in zip(edges, edges[1:], edges[2:])
    ], dtype=np.float32)
    return filters / filters.sum(axis=1, keepdims=True)


MEL_BASIS = mel_basis()


def frame_statistics(values):
    return np.column_stack((values.mean(axis=0), values.std(axis=0))).ravel()


def temporal_features(log_mel, envelope):
    # The zero-padded autocorrelation sums each diagonal of the cosine
    # self-similarity matrix without materializing the square matrix.
    centered = log_mel - log_mel.mean(axis=0)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), EPS)
    size = fft.next_fast_len(2 * len(unit) - 1)
    transform = fft.rfft(unit, n=size, axis=0)
    similarity = fft.irfft(np.sum(np.abs(transform) ** 2, axis=1), n=size)[:len(unit)]
    similarity /= np.arange(len(unit), 0, -1)
    rhythm = np.interp(FRAME_RATE / RATES, np.arange(len(unit)), similarity)
    low_lag, high_lag = round(FRAME_RATE / 16), round(FRAME_RATE / 0.5)
    periodic, _ = signal.find_peaks(similarity[low_lag:high_lag + 1])
    best_rate, best_strength = 0.0, 0.0
    if periodic.size:
        best = low_lag + periodic[np.argmax(similarity[low_lag + periodic])]
        best_rate, best_strength = FRAME_RATE / best, similarity[best]

    envelope = ndimage.uniform_filter1d(envelope, size=5)
    low, high = np.quantile(envelope, [0.15, 0.95])
    prominence = max(0.12 * (high - low), 0.03 * high, EPS)
    syllables, _ = signal.find_peaks(envelope, distance=round(0.07 * FRAME_RATE), prominence=prominence)
    intervals = np.diff(syllables) / FRAME_RATE
    interval_stats = (0.0, 0.0, 0.0, 0.0)
    if intervals.size:
        interval_stats = (intervals.mean(), intervals.std(), np.median(intervals), intervals.std() / intervals.mean())
    activity = np.mean(envelope > low + 0.4 * (high - low))
    return np.r_[rhythm, best_rate, best_strength, len(syllables) * FRAME_RATE / len(unit), interval_stats, activity]


def frequency_features(power):
    band_power = power[:, TRACK_BAND]
    peak_bin = band_power.argmax(axis=1)
    maximum = band_power.max(axis=1)
    frame_energy = band_power.sum(axis=1)
    active = frame_energy >= max(np.quantile(frame_energy, 0.40), 0.025 * frame_energy.max(), EPS)
    if not active.any():
        return np.zeros(len(FREQUENCY))
    pitch = BINS[TRACK_BAND][peak_bin][active]
    time = np.flatnonzero(active) / FRAME_RATE
    time -= time.mean()
    slope = np.dot(time, pitch) / max(np.dot(time, time), EPS)
    centers = band_power[:, 1:-1]
    peaks = (
        (centers > band_power[:, :-2]) & (centers >= band_power[:, 2:])
        & (centers >= 0.06 * maximum[:, None])
    ).sum(axis=1)[active]
    return np.array([pitch.mean(), pitch.std(), np.ptp(pitch), slope, peaks.mean(), peaks.std()])


def band_contrast(log_mel):
    """Estimate background independently in each clip. No corpus statistics."""
    # Ignore the bottom of the dynamic range, including codec cutoffs.
    energy = np.maximum(log_mel, log_mel.max() - 12.0)
    excess = energy - np.median(energy, axis=0)
    # Broad changes across bands often come from gusts or recording gain.
    excess -= np.maximum(np.median(excess, axis=1, keepdims=True), 0.0)
    activity = np.maximum(excess - 0.8, 0.0)
    activity /= max(float(np.sqrt(np.mean(activity ** 2))), 0.15)
    np.minimum(activity, 12.0, out=activity)
    # The eight strongest frames need not be contiguous. Preserve brief syllables.
    top = np.partition(activity, -8, axis=0)[-8:].mean(axis=0)
    profile = np.r_[np.sqrt(np.mean(activity ** 2, axis=0)), top]
    blocks = activity.reshape(CNN_FRAMES, POOL, MELS)
    image = 0.5 * (blocks.mean(axis=1) + blocks.max(axis=1))
    return profile, image.T


def extract(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    power = (np.abs(fft.rfft(frames * WINDOW, n=FFT_SIZE, axis=1)) ** 2) / FFT_SIZE
    mel = power @ MEL_BASIS.T
    log_mel = np.log(np.maximum(mel, EPS))
    mfcc = fft.dct(log_mel, type=2, norm="ortho", axis=1)[:, :12]
    denominator = np.maximum(power.sum(axis=1), EPS)
    centroid = (power @ BINS) / denominator
    bandwidth = np.sqrt(np.maximum((power @ (BINS ** 2)) / denominator - centroid ** 2, 0.0))
    power_floor = np.maximum(power, EPS)
    flatness = np.exp(np.mean(np.log(power_floor), axis=1)) / np.mean(power_floor, axis=1)
    crossing = np.mean(np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1]), axis=1)
    descriptors = np.column_stack((mfcc, centroid, flatness, bandwidth, crossing))
    spectral = frame_statistics(descriptors)
    temporal = temporal_features(log_mel, np.sqrt(np.maximum(mel.sum(axis=1), EPS)))
    frequency = frequency_features(power)
    profile, image = band_contrast(log_mel)
    return np.concatenate((spectral, temporal, frequency, profile)), image


@dataclass
class Representations:
    hand: dict
    mel: dict
    seconds: float


def featurize(clips, noise, test_noise, include_cnn):
    conditions = ("clean", *(str(snr) for snr in SNRS)) if test_noise else ("clean",)
    n = len(clips)
    hand = {condition: np.empty((n, len(FEATURE_NAMES)), dtype=np.float32) for condition in conditions}
    mel = {
        condition: np.empty((n, MELS, CNN_FRAMES), dtype=np.float32)
        for condition in conditions
    } if include_cnn else {}

    started = perf_counter()
    for index, clip in enumerate(clips):
        for condition in conditions:
            audio = clip.signal if condition == "clean" else mix_at_snr(
                clip.signal, noise[index].signal, int(condition)
            )
            hand[condition][index], spectrogram = extract(audio)
            if include_cnn:
                mel[condition][index] = spectrogram
        if (index + 1) % 200 == 0 or index + 1 == n:
            print(f"Features | {index + 1}/{n} clips across {len(conditions)} conditions", flush=True)
    return Representations(hand, mel, perf_counter() - started)
