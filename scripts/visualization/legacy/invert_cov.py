#!/usr/bin/env python3
"""
Compute the matrix inverse of a covariance matrix stored in a .npy file
and save it in the same directory.

Usage examples:
  - Basic usage:
      python3 scripts/invert_cov.py path/to/calibration_cov.npy
  - Custom output path:
      python3 scripts/invert_cov.py path/to/cov.npy -o path/to/cov_inv.npy
"""

import argparse
from pathlib import Path
import numpy as np
import sys
from typing import Optional


def load_covariance(path: Path) -> np.ndarray:
    arr = np.load(str(path))
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {arr.shape}")
    return arr


def compute_inverse(cov: np.ndarray) -> np.ndarray:
    """Compute pseudo-inverse covariance for numerical stability (same as fail_server.py)."""
    return np.linalg.pinv(cov)


def default_output_path(input_path: Path) -> Path:
    name = input_path.name
    if name.endswith("_cov.npy"):
        out_name = name.replace("_cov.npy", "_cov_inv.npy")
    else:
        out_name = f"{input_path.stem}_inv.npy"
    return input_path.with_name(out_name)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute inverse of covariance matrix .npy file and save to same directory."
    )
    parser.add_argument("input", type=str, help="Path to input covariance .npy file")
    parser.add_argument(
        "-o", "--output", type=str,
        help="Path to save inverse .npy file. Defaults to same dir with *_inv.npy"
    )

    args = parser.parse_args(argv)

    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    try:
        cov = load_covariance(in_path)
    except Exception as e:
        print(f"Failed to load covariance: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        inv = compute_inverse(cov)
    except Exception as e:
        print(f"Failed to invert covariance: {e}", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output).expanduser().resolve() if args.output else default_output_path(in_path)

    try:
        np.save(str(out_path), inv)
    except Exception as e:
        print(f"Failed to save inverse to {out_path}: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Saved inverse to: {out_path}")


if __name__ == "__main__":
    main() 