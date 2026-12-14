"""Run the six-species bird sound classification experiments."""

import argparse
from pathlib import Path

from .constants import DEFAULT_SEED


def csv_values(text):
    return list(dict.fromkeys(value.strip() for value in text.split(",") if value.strip()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with birds.csv and (for noise tests) noise.csv")
    parser.add_argument("--output", type=Path, required=True, help="Experiment results directory")
    parser.add_argument("--models", type=csv_values, default="layered,ovr,ovo,cnn")
    parser.add_argument("--experiments", type=csv_values, default="clean,features,noise,learning")
    parser.add_argument("--budgets", type=csv_values, default="10,20,40", help="Source recordings per species")
    parser.add_argument("--clips-per-source", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--epochs", type=int, default=16, help="CNN training epochs per fold and setting")
    parser.add_argument("--bootstrap", type=int, default=1000, help="95%% confidence interval resamples")
    parser.add_argument("--threads", type=int, default=4, help="Number of PyTorch threads")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--white-only", action="store_true", help="Use generated white noise alone")
    args = parser.parse_args()
    if not (args.data / "birds.csv").is_file():
        parser.error("Missing birds.csv. Check --data or restore the bundled manifests.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Use a new or empty --output directory to protect completed runs.")
    if "noise" in args.experiments and not args.white_only and not (args.data / "noise.csv").is_file():
        parser.error("Missing noise.csv. Restore the noise files or explicitly request --white-only.")
    if not args.models or set(args.models) - {"layered", "ovr", "ovo", "cnn"}:
        parser.error("--models accepts layered,ovr,ovo,cnn")
    if not args.experiments or set(args.experiments) - {"clean", "features", "noise", "learning"}:
        parser.error("--experiments accepts clean,features,noise,learning")
    if "clean" not in args.experiments:
        args.experiments.insert(0, "clean")
    try:
        args.budgets = sorted({int(value) for value in args.budgets})
    except ValueError:
        parser.error("--budgets expects comma-separated integers")
    if not args.budgets or min(*args.budgets, args.epochs, args.bootstrap, args.threads) < 1 or args.seed < 0:
        parser.error("Use positive budgets, epochs, bootstrap iterations, and threads, and a nonnegative seed.")
    from .experiment import run

    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / ".running"
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        parser.error("A run already uses that directory. Choose another --output path.")
    try:
        run(args)
    finally:
        marker.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
