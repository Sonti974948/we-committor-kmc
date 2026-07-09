#!/usr/bin/env python3
"""
Mueller-Brown overdamped Langevin with Gaussian Accelerated MD (GaMD) total-potential boost.

Reads initial x0,y0 from final.dat. Writes traj.dat, bstates.dat, final.dat, and
gamd_weights.dat (per-frame boost energy dV for reweighting: factor exp(beta * dV)).

GaMD boost (when V <= E):
  dV = 0.5 * k * (E - V)^2 / (V_max - V_min)
  Effective potential V_boost = V + dV; gradient scales as
  grad(V_boost) = (1 - k*(E-V)/(V_max - V_min)) * grad(V)
When V > E: conventional dynamics (no boost, dV = 0 at that step for reporting).

Supply GaMD parameters either via gamd_params.dat (written by westpa_mueller_brown_dynamics.py
in standalone 1 ns run) or via CLI --v-max, --v-min, --e-thresh, --k-gamd.

Typical usage (read from gamd_params.dat):
    python westpa_mueller_brown_gamd.py

Or with explicit parameters:
    python westpa_mueller_brown_gamd.py --v-max 2.0 --v-min -8.0 --e-thresh 2.0 --k-gamd 0.5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

DEFAULT_XY_DAT = Path("traj.dat")
DEFAULT_BSTATES_DAT = Path("bstates.dat")
DEFAULT_FINAL_DAT = Path("final.dat")
DEFAULT_GAMD_WEIGHTS_DAT = Path("gamd_weights.dat")
DEFAULT_GAMD_PARAMS_DAT = Path("gamd_params.dat")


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


def run_gamd_langevin(
    x0: float,
    y0: float,
    v_max: float,
    v_min: float,
    e_thresh: float,
    k_gamd: float,
    total_ps: float = 100.0,
    dt_fs: float = 2.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Overdamped Langevin on GaMD-boosted potential when V <= E.

    Returns:
      times_ps: shape (n_steps + 1,)
      coords: shape (n_steps + 1, 2)
      dV_per_step: shape (n_steps + 1,) — boost energy dV at each step (0 if V > E)
    """
    if dt_fs <= 0.0:
        raise ValueError("dt_fs must be positive.")
    if total_ps <= 0.0:
        raise ValueError("total_ps must be positive.")
    denom = v_max - v_min
    if denom <= 0.0:
        raise ValueError("v_max must be greater than v_min for GaMD denominator.")

    dt_ps = dt_fs * 1.0e-3
    n_steps = int(round(total_ps / dt_ps))
    if n_steps < 1:
        raise ValueError("Computed n_steps < 1; check total_ps and dt_fs.")

    rng = np.random.default_rng()
    noise_scale = math.sqrt(2.0 * dt_ps / (beta * gamma))

    times_ps = np.linspace(0.0, n_steps * dt_ps, n_steps + 1)
    coords = np.zeros((n_steps + 1, 2), dtype=float)
    dV_per_step = np.zeros(n_steps + 1, dtype=float)

    coords[0, 0] = x0
    coords[0, 1] = y0

    x, y = x0, y0
    for i in range(1, n_steps + 1):
        dv_dx, dv_dy = grad_mueller_brown(x, y)
        v = mueller_brown_potential(x, y)

        if v <= e_thresh:
            scale = 1.0 - k_gamd * (e_thresh - v) / denom
        else:
            scale = 1.0

        gx = scale * dv_dx
        gy = scale * dv_dy
        noise = rng.normal(0.0, 1.0, size=2)
        x += -(dt_ps / gamma) * gx + noise_scale * noise[0]
        y += -(dt_ps / gamma) * gy + noise_scale * noise[1]
        coords[i, 0] = x
        coords[i, 1] = y

    # Boost energy dV at each saved configuration (same frame as traj)
    for k in range(n_steps + 1):
        vk = mueller_brown_potential(float(coords[k, 0]), float(coords[k, 1]))
        if vk <= e_thresh:
            dV_per_step[k] = 0.5 * k_gamd * (e_thresh - vk) ** 2 / denom
        else:
            dV_per_step[k] = 0.0

    return times_ps, coords, dV_per_step


def write_bstates_dat(path: Path, x0: float, y0: float) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# bstates for Mueller-Brown GaMD WESTPA dynamics\n")
        f.write("# columns: x0 y0\n")
        f.write(f"{x0:.10f} {y0:.10f}\n")


def write_xy_dat(
    path: Path,
    step_indices: list[int],
    times_ps: np.ndarray,
    coords: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Mueller-Brown GaMD trajectory\n")
        f.write("# columns: step time_ps x y potential\n")
        for step_idx, time_ps, (x, y) in zip(step_indices, times_ps, coords):
            v = mueller_brown_potential(float(x), float(y))
            f.write(f"{step_idx:d} {time_ps:.6f} {x:.10f} {y:.10f} {v:.10f}\n")


def write_gamd_weights(
    path: Path,
    step_indices: list[int],
    times_ps: np.ndarray,
    dV_per_step: np.ndarray,
) -> None:
    """Per-frame boost energy dV; reweighting factor exp(beta * dV) per plan."""
    with path.open("w", encoding="utf-8") as f:
        f.write("# GaMD boost energy per output frame\n")
        f.write("# columns: step time_ps dV\n")
        for step_idx, t, dV in zip(step_indices, times_ps, dV_per_step):
            f.write(f"{step_idx:d} {t:.6f} {dV:.10f}\n")


def write_final_dat(path: Path, x_final: float, y_final: float) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# final coordinates for next walker\n")
        f.write("# columns: x y\n")
        f.write(f"{x_final:.10f} {y_final:.10f}\n")


def read_start_from_final(path: Path) -> tuple[float, float]:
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
                return float(parts[0]), float(parts[1])
            except ValueError:
                continue
    raise ValueError(
        f"Could not parse coordinates from {path}. "
        "Expected one non-comment line with two numbers: 'x y'."
    )


def read_gamd_params(path: Path) -> tuple[float, float, float, float]:
    """Read V_max, V_min, E, k from gamd_params.dat (written by westpa_mueller_brown_dynamics.py)."""
    if not path.exists():
        raise FileNotFoundError(
            f"GaMD parameters file not found: {path}. "
            "Run westpa_mueller_brown_dynamics.py --x0 <x> --y0 <y> first, or pass --v-max/--v-min/--e-thresh/--k-gamd."
        )
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                return (
                    float(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                )
            except ValueError:
                continue
    raise ValueError(
        f"Could not parse V_max V_min E k from {path}. "
        "Expected one non-comment line with four numbers."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Mueller-Brown GaMD dynamics for WESTPA (read gamd_params.dat or pass V_max/V_min/E/k)."
    )
    p.add_argument(
        "--gamd-params",
        type=Path,
        default=DEFAULT_GAMD_PARAMS_DAT,
        help="Read GaMD parameters from this file (default: gamd_params.dat)",
    )
    p.add_argument("--v-max", type=float, default=None, help="V_max (overridden by gamd_params if present)")
    p.add_argument("--v-min", type=float, default=None, help="V_min (overridden by gamd_params if present)")
    p.add_argument("--e-thresh", type=float, default=None, help="GaMD threshold E (overridden by gamd_params)")
    p.add_argument("--k-gamd", type=float, default=None, help="GaMD force constant k (overridden by gamd_params)")
    p.add_argument("--total-ps", type=float, default=100.0, help="Total time in ps (default 100)")
    p.add_argument("--dt-fs", type=float, default=2.0, help="Timestep in fs (default 2)")
    p.add_argument("--beta", type=float, default=1.0, help="Inverse temperature")
    p.add_argument("--gamma", type=float, default=1.0, help="Friction coefficient")
    p.add_argument(
        "--output-interval-steps",
        type=int,
        default=1,
        help="Write one frame every N steps; step 0 always first.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.output_interval_steps <= 0:
        raise ValueError("--output-interval-steps must be positive.")

    if args.gamd_params.exists():
        v_max, v_min, e_thresh, k_gamd = read_gamd_params(args.gamd_params)
    else:
        if args.v_max is None or args.v_min is None or args.e_thresh is None or args.k_gamd is None:
            raise ValueError(
                "gamd_params.dat not found. Either run westpa_mueller_brown_dynamics.py --x0 <x> --y0 <y> "
                "to create it, or pass --v-max, --v-min, --e-thresh, --k-gamd."
            )
        v_max, v_min, e_thresh, k_gamd = args.v_max, args.v_min, args.e_thresh, args.k_gamd

    xy_out = DEFAULT_XY_DAT
    bstates_out = DEFAULT_BSTATES_DAT
    final_out = DEFAULT_FINAL_DAT
    gamd_out = DEFAULT_GAMD_WEIGHTS_DAT
    for path in (xy_out, bstates_out, final_out, gamd_out):
        path.parent.mkdir(parents=True, exist_ok=True)

    x0, y0 = read_start_from_final(final_out)
    write_bstates_dat(bstates_out, x0, y0)

    times_ps, coords, dV_per_step = run_gamd_langevin(
        x0=x0,
        y0=y0,
        v_max=v_max,
        v_min=v_min,
        e_thresh=e_thresh,
        k_gamd=k_gamd,
        total_ps=args.total_ps,
        dt_fs=args.dt_fs,
        beta=args.beta,
        gamma=args.gamma,
    )

    n_steps = len(times_ps) - 1
    sample_idx = [0]
    sample_idx.extend(
        range(args.output_interval_steps, n_steps + 1, args.output_interval_steps)
    )

    sampled_times = times_ps[sample_idx]
    sampled_coords = coords[sample_idx]
    sampled_dV = dV_per_step[sample_idx]

    write_xy_dat(xy_out, sample_idx, sampled_times, sampled_coords)
    write_gamd_weights(gamd_out, sample_idx, sampled_times, sampled_dV)

    x_final, y_final = coords[-1, 0], coords[-1, 1]
    write_final_dat(final_out, float(x_final), float(y_final))

    print(
        f"Done: wrote {xy_out}, {bstates_out}, {final_out}, {gamd_out} "
        f"(steps={n_steps}, frames={len(sample_idx)}, GaMD E={e_thresh}, k={k_gamd})"
    )


if __name__ == "__main__":
    main()
