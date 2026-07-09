"""
Walker lineage extraction for Mueller-Brown GaMD WESTPA simulations.

Same as mb_lineage_extract.py but adds a 3rd column: bias dV from each
segment's gamd_weights.dat (per-frame GaMD boost energy for reweighting).

Reads traj.dat (x, y) and gamd_weights.dat (dV) from each segment directory,
traces lineages via west.h5 parent_id, and writes lineage_<root>.dat with
columns: x  y  dV.

Usage:
    python mb_lineage_extract_gamd.py
"""

import os
import numpy as np
import h5py

TRAJ_FILENAME = "traj.dat"
GAMD_WEIGHTS_FILENAME = "gamd_weights.dat"


def _resolve_iter_key(iterations_group, iteration: int):
    """Return the existing H5 group name for an iteration number."""
    candidates = [
        f"iter_{iteration:08d}",
        f"iter_{iteration:06d}",
        f"iter_{iteration:05d}",
    ]
    for key in candidates:
        if key in iterations_group:
            return key

    for key in iterations_group.keys():
        if not key.startswith("iter_"):
            continue
        suffix = key[5:]
        if suffix.isdigit() and int(suffix) == iteration:
            return key
    return None


def _resolve_parent_field(seg_index_dtype):
    """Pick the parent-id field name from seg_index dtype."""
    if not hasattr(seg_index_dtype, "names") or not seg_index_dtype.names:
        return None
    names = set(seg_index_dtype.names)
    for candidate in ("parent_id", "parent", "parentid", "parent_idx"):
        if candidate in names:
            return candidate
    return None


def build_children_map(west_path: str, n_iters: int):
    """
    Build a mapping:
        children[iter_num][parent_id] -> list of child walker_ids
    for iter_num = 2..n_iters.
    Also builds weights[iter_num][walker_id] = segment weight for iter_num 1..n_iters.
    """
    children = {}
    weights = {}
    with h5py.File(west_path, "r") as f:
        if "iterations" not in f:
            return children, weights
        iters_group = f["iterations"]

        for iter_num in range(1, n_iters + 1):
            iter_key = _resolve_iter_key(iters_group, iter_num)
            if not iter_key:
                continue
            iter_group = iters_group[iter_key]
            if "seg_index" not in iter_group:
                continue
            seg_index = iter_group["seg_index"][...]

            if "weight" in seg_index.dtype.names:
                weights[iter_num] = {
                    seg_id: float(rec["weight"])
                    for seg_id, rec in enumerate(seg_index)
                }
            else:
                weights[iter_num] = {}

            if iter_num == 1:
                continue
            parent_field = _resolve_parent_field(seg_index.dtype)
            if not parent_field:
                continue

            cmap = {}
            for seg_id, rec in enumerate(seg_index):
                parent_id = int(rec[parent_field])
                cmap.setdefault(parent_id, []).append(seg_id)
            children[iter_num] = cmap

    return children, weights


def _seg_dir(base_path: str, iter_num: int, walker_id: int) -> str:
    """Path to segment directory: base_path/traj_segs/00IIII/00WWWW."""
    iter_dir = f"00{iter_num:04d}"
    walker_dir = f"00{walker_id:04d}"
    return os.path.join(base_path, "traj_segs", iter_dir, walker_dir)


def read_traj_and_dv_for_segment(base_path: str, iter_num: int, walker_id: int):
    """
    Read x, y from traj.dat and dV from gamd_weights.dat for one segment.

    traj.dat columns: step time_ps x y potential
    gamd_weights.dat columns: step time_ps dV

    Returns (x_arr, y_arr, dV_arr) or (None, None, None) if traj.dat missing.
    If gamd_weights.dat is missing, dV is set to zeros (same length as x,y).
    """
    seg_dir = _seg_dir(base_path, iter_num, walker_id)
    traj_path = os.path.join(seg_dir, TRAJ_FILENAME)
    gamd_path = os.path.join(seg_dir, GAMD_WEIGHTS_FILENAME)

    try:
        data = np.loadtxt(traj_path, comments="#")
    except Exception:
        return None, None, None

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 4:
        return None, None, None

    x = data[:, 2]
    y = data[:, 3]
    n_frames = len(x)

    try:
        gamd_data = np.loadtxt(gamd_path, comments="#")
        if gamd_data.ndim == 1:
            gamd_data = gamd_data.reshape(1, -1)
        if gamd_data.shape[1] >= 3:
            dV = gamd_data[:, 2]
            if len(dV) != n_frames:
                dV = np.zeros(n_frames, dtype=float)
        else:
            dV = np.zeros(n_frames, dtype=float)
    except Exception:
        dV = np.zeros(n_frames, dtype=float)

    return x, y, dV


def count_iters_and_walkers(base_path: str):
    """
    Inspect traj_segs to determine number of iterations and walkers per iteration.
    """
    traj_root = os.path.join(base_path, "traj_segs")
    iters = len(next(os.walk(traj_root))[1])

    iter_sizes = []
    for i in range(iters):
        iter_dir = os.path.join(traj_root, f"00{i + 1:04d}")
        n_walkers = len(next(os.walk(iter_dir))[1])
        iter_sizes.append(n_walkers)
    return iters, iter_sizes


def extract_lineage_xy_dv(
    base_path: str,
    west_path: str = "west.h5",
):
    """
    For each walker in iteration 1:
      1. Read its x, y, dV from traj.dat and gamd_weights.dat.
      2. For each subsequent iteration, find all descendant walkers
         and read their x, y, dV.
      3. Write one output file per root walker: lineage_<root>.dat
         with columns: x  y  dV
    """
    n_iters, iter_sizes = count_iters_and_walkers(base_path)
    west_full_path = (
        west_path if os.path.isabs(west_path) else os.path.join(base_path, west_path)
    )

    children, weights = build_children_map(west_full_path, n_iters)

    n_walkers_iter1 = iter_sizes[0]
    for root_walker in range(n_walkers_iter1):
        per_walker_out = os.path.join(base_path, f"lineage_{root_walker}.dat")
        with open(per_walker_out, "w") as out:
            out.write(
                "# Mueller-Brown GaMD lineage: x, y, bias dV (from gamd_weights.dat)\n"
            )
            out.write("# Columns: x y dV\n\n")

            x, y, dV = read_traj_and_dv_for_segment(base_path, 1, root_walker)
            w1 = weights.get(1, {}).get(root_walker)
            w_str = f", weight={w1}" if w1 is not None else ""
            if x is not None and y is not None and dV is not None:
                out.write(
                    f"# walker_id={root_walker} iteration=1{w_str}"
                    f" ; parent_id=None, iteration=None\n"
                )
                for xi, yi, dvi in zip(x, y, dV):
                    out.write(f"{xi:12.6f} {yi:12.6f} {dvi:12.6f}\n")
                out.write("\n")

            current_generation = {root_walker}
            for iter_num in range(2, n_iters + 1):
                cmap = children.get(iter_num, {})
                next_generation = set()
                for parent_id in current_generation:
                    child_ids = cmap.get(parent_id, [])
                    for child_id in child_ids:
                        x, y, dV = read_traj_and_dv_for_segment(
                            base_path, iter_num, child_id
                        )
                        if x is None or y is None or dV is None:
                            continue
                        w = weights.get(iter_num, {}).get(child_id)
                        w_str = f", weight={w}" if w is not None else ""
                        out.write(
                            f"# walker_id={child_id} iteration={iter_num}{w_str}"
                            f" ; parent_id={parent_id}, iteration={iter_num - 1}\n"
                        )
                        for xi, yi, dvi in zip(x, y, dV):
                            out.write(f"{xi:12.6f} {yi:12.6f} {dvi:12.6f}\n")
                        out.write("\n")
                        next_generation.add(child_id)

                if not next_generation:
                    break
                current_generation = next_generation

        print(f"Wrote {per_walker_out}")


if __name__ == "__main__":
    BASE_PATH = "."
    WEST_PATH = "west.h5"

    extract_lineage_xy_dv(BASE_PATH, WEST_PATH)

