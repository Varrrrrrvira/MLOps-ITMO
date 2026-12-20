"""Create deterministic simulated absorbance measurements; no real lab data."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from spectraops.config import load_config

WAVELENGTHS = (420, 460, 500, 540, 580)
N_FEATURES = len(WAVELENGTHS)
HEADER = ",".join([f"abs_{w}" for w in WAVELENGTHS] + ["concentration"])
Array = NDArray[np.float64]


def generate(samples: int, seed: int, noise: float) -> Array:
    if samples < 10 or noise < 0:
        raise ValueError("Need at least 10 samples and nonnegative noise")
    rng = np.random.default_rng(seed)
    concentration = rng.uniform(0.05, 1.0, samples)
    coefficients = np.array([0.22, 0.71, 1.15, 0.58, 0.19])
    absorbance = concentration[:, None] * coefficients
    absorbance += rng.normal(0, noise, absorbance.shape)
    return np.column_stack((absorbance, concentration))


def save_csv(path: str, data: Array) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(target, data, delimiter=",", header=HEADER, comments="", fmt="%.8f")


def read_csv(path: str) -> Array:
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != N_FEATURES + 1 or not np.isfinite(data).all():
        raise ValueError("Invalid or non-finite spectral data")
    return data


def split(data: Array, seed: int) -> tuple[Array, Array, Array]:
    if len(data) < 10:
        raise ValueError("Not enough rows to split")
    shuffled = data[np.random.default_rng(seed).permutation(len(data))]
    a, b = int(len(data) * 0.7), int(len(data) * 0.85)
    return shuffled[:a], shuffled[a:b], shuffled[b:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", nargs="?", default="inspect", choices=["inspect", "generate", "split"]
    )
    args = parser.parse_args()
    cfg = load_config()["data"]
    if args.stage == "split":
        groups = split(read_csv("data/raw.csv"), int(cfg["seed"]))
        for name, group in zip(("train", "val", "test"), groups, strict=True):
            save_csv(f"data/{name}.csv", group)
            print(f"{name}: {len(group)} rows")
        return
    data = generate(**cfg)
    if args.stage == "generate":
        save_csv("data/raw.csv", data)
        print("Saved data/raw.csv")
    print(f"Samples: {len(data)}; features: {N_FEATURES}; target: concentration (relative units)")
    print(f"Target range: {data[:, -1].min():.3f}—{data[:, -1].max():.3f}")


if __name__ == "__main__":
    main()
