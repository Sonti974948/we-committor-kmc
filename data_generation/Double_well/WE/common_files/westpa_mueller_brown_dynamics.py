#!/usr/bin/env python3
"""
Mueller-Brown overdamped Langevin dynamics for WESTPA-compatible workflows.

What this script does:
1) Runs dynamics for a requested time (default: 100 ps) at a requested timestep
   (default: 2 fs).
2) Writes a .dat file containing all visited x,y coordinates.
3) Reads initial x0,y0 from final.dat.
4) Writes bstates.dat containing that initial x0,y0.
4) Writes final.dat containing the final x,y at segment end.

Typical usage:
    python westpa_mueller_brown_dynamics.py

WESTPA-style usage (e.g., from runseg.sh):
    python westpa_mueller_brown_dynamics.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

DEFAULT_XY_DAT = Path("traj.dat")
DEFAULT_BSTATES_DAT = Path("bstates.dat")
DEFAULT_FINAL_DAT = Path("final.dat")


def mueller_brown_potential(x: float, y: float) -> float:
    """Potential matching the form used in Mueller_Brown.py."""
    e1 = math.exp(-(x**2) - (y - 1.0 / 3.0) ** 2)
    e2 = math.exp(-(x**2) - (y - 5.0 / 3.0) ** 2)
    e3 = math.exp(-((x - 1.0) ** 2) - y**2)
    e4 = math.exp(-((x + 1.0) ** 2) - y**2)
    return (
        3.0 * e1
        - 3.0 * e2
        - 5.0 * e3
        - 5.0 * e4
        + 0.2 * x**4
        + 0.2 * (y - 1.0 / 3.0) ** 4
    )


def grad_mueller_brown(x: float, y: float) -> tuple[float, float]:
    """Analytical gradient dV/dx, dV/dy for the potential above."""
    e1 = math.exp(-(x**2) - (y - 1.0 / 3.0) ** 2)
    e2 = math.exp(-(x**2) - (y - 5.0 / 3.0) ** 2)
    e3 = math.exp(-((x - 1.0) ** 2) - y**2)
    e4 = math.exp(-((x + 1.0) ** 2) - y**2)

    dv_dx = (
        -6.0 * x * e1
        + 6.0 * x * e2
        + 10.0 * (x - 1.0) * e3
        + 10.0 * (x + 1.0) * e4
        + 0.8 * x**3
    )
    dv_dy = (
        -6.0 * (y - 1.0 / 3.0) * e1
        + 6.0 * (y - 5.0 / 3.0) * e2
        + 10.0 * y * e3
        + 10.0 * y * e4
        + 0.8 * (y - 1.0 / 3.0) ** 3
    )
    return dv_dx, dv_dy


def run_overdamped_langevin(
    x0: float,
    y0: float,
    total_ps: float = 100.0,
    dt_fs: float = 2.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate overdamped Langevin dynamics.

    Returns:
      times_ps: shape (n_steps + 1,)
      coords: shape (n_steps + 1, 2) with columns (x, y)
    """
    if dt_fs <= 0.0:
        raise ValueError("dt_fs must be positive.")
    if total_ps <= 0.0:
        raise ValueError("total_ps must be positive.")

    dt_ps = dt_fs * 1.0e-3  # 1 fs = 1e-3 ps
    n_steps = int(round(total_ps / dt_ps))
    if n_steps < 1:
        raise ValueError("Computed n_steps < 1; check total_ps and dt_fs.")

    # No fixed seed: each run gets a random stream.
    rng = np.random.default_rng()
    noise_scale = math.sqrt(2.0 * dt_ps / (beta * gamma))

    times_ps = np.linspace(0.0, n_steps * dt_ps, n_steps + 1)
    coords = np.zeros((n_steps + 1, 2), dtype=float)
    coords[0, 0] = x0
    coords[0, 1] = y0

    x, y = x0, y0
    for i in range(1, n_steps + 1):
        dv_dx, dv_dy = grad_mueller_brown(x, y)
        noise = rng.normal(0.0, 1.0, size=2)
        x += -(dt_ps / gamma) * dv_dx + noise_scale * noise[0]
        y += -(dt_ps / gamma) * dv_dy + noise_scale * noise[1]
        coords[i, 0] = x
        coords[i, 1] = y

    return times_ps, coords


def write_bstates_dat(path: Path, x0: float, y0: float) -> None:
    """Write initial x,y in bstates.dat format."""
    with path.open("w", encoding="utf-8") as f:
        f.write("# bstates for Mueller-Brown WESTPA dynamics\n")
        f.write("# columns: x0 y0\n")
        f.write(f"{x0:.10f} {y0:.10f}\n")


def write_xy_dat(path: Path, times_ps: np.ndarray, coords: np.ndarray) -> None:
    """Write accessed x,y coordinates to .dat."""
    with path.open("w", encoding="utf-8") as f:
        f.write("# Mueller-Brown trajectory\n")
        f.write("# columns: step time_ps x y potential\n")
        for step, (time_ps, (x, y)) in enumerate(zip(times_ps, coords)):
            v = mueller_brown_potential(float(x), float(y))
            f.write(f"{step:d} {time_ps:.6f} {x:.10f} {y:.10f} {v:.10f}\n")


def write_final_dat(path: Path, x_final: float, y_final: float) -> None:
    """Write final x,y so the next walker can reference restart coordinates."""
    with path.open("w", encoding="utf-8") as f:
        f.write("# final coordinates for next walker\n")
        f.write("# columns: x y\n")
        f.write(f"{x_final:.10f} {y_final:.10f}\n")


def read_start_from_final(path: Path) -> tuple[float, float]:
    """Read initial x,y from final.dat (first non-comment data line)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required start file not found: {path}. "
            "Create final.dat with one line: 'x y'."
        )

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                x0 = float(parts[0])
                y0 = float(parts[1])
                return x0, y0
            except ValueError:
                continue

    raise ValueError(
        f"Could not parse coordinates from {path}. "
        "Expected one non-comment line with two numbers: 'x y'."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mueller-Brown dynamics and write WESTPA-friendly output files."
    )
    parser.add_argument(
        "--total-ps",
        type=float,
        default=100.0,
        help="Total simulation time in ps (default: 100)",
    )
    parser.add_argument(
        "--dt-fs",
        type=float,
        default=2.0,
        help="Timestep in fs (default: 2)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Inverse temperature (default: 1.0)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Friction coefficient (default: 1.0)",
    )
    parser.add_argument(
        "--output-interval-steps",
        type=int,
        default=1,
        help=(
            "Write one frame every N integration steps (default: 1). "
            "Initial frame (step 0) is always written first."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.output_interval_steps <= 0:
        raise ValueError("--output-interval-steps must be a positive integer.")

    xy_out = DEFAULT_XY_DAT
    bstates_out = DEFAULT_BSTATES_DAT
    final_out = DEFAULT_FINAL_DAT
    xy_out.parent.mkdir(parents=True, exist_ok=True)
    bstates_out.parent.mkdir(parents=True, exist_ok=True)
    final_out.parent.mkdir(parents=True, exist_ok=True)

    x0, y0 = read_start_from_final(final_out)
    write_bstates_dat(bstates_out, x0, y0)
    times_ps, coords = run_overdamped_langevin(
        x0=x0,
        y0=y0,
        total_ps=args.total_ps,
        dt_fs=args.dt_fs,
        beta=args.beta,
        gamma=args.gamma,
    )

    n_steps = len(times_ps) - 1
    sample_idx = [0]
    sample_idx.extend(range(args.output_interval_steps, n_steps + 1, args.output_interval_steps))

    sampled_times = times_ps[sample_idx]
    sampled_coords = coords[sample_idx]
    write_xy_dat(xy_out, sampled_times, sampled_coords)
    x_final, y_final = coords[-1, 0], coords[-1, 1]
    write_final_dat(final_out, float(x_final), float(y_final))

    print(
        f"Done: wrote {xy_out}, {bstates_out}, and {final_out} "
        f"(steps={n_steps}, total_ps={args.total_ps}, dt_fs={args.dt_fs}, "
        f"output_interval_steps={args.output_interval_steps}, frames_written={len(sample_idx)})"
    )


if __name__ == "__main__":
    main()
