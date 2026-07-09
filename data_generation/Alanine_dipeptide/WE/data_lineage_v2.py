import os
import numpy as np
import h5py

# Filenames for per-segment observables; change here to use different files
RMSD_FILENAME = "phi.dat"
RG_FILENAME = "psi.dat"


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

    # Fallback: scan keys like "iter_####..." and match numeric part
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
        children[iter_num][parent_id] -> list of child walker_ids (segment indices)
    for iter_num = 2..n_iters.
    Also builds weights[iter_num][walker_id] = segment weight (float) for iter_num 1..n_iters.
    Returns (children, weights).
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

            # Weights for this iteration (seg_index has 'weight' field in WEST)
            if "weight" in seg_index.dtype.names:
                weights[iter_num] = {seg_id: float(rec["weight"]) for seg_id, rec in enumerate(seg_index)}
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


def read_rmsd_rg_for_segment(base_path: str, iter_num: int, walker_id: int):
    """
    Read RMSD and RG time series for a single segment.

    Assumes directory layout like:
        base_path/traj_segs/00IIII/00WWWW/{RMSD_FILENAME, RG_FILENAME}
    where IIII is iteration number and WWWW is walker_id, both zero-padded to 4 digits
    and prefixed with "00" (as in the original data_extract.py).
    """
    iter_dir = f"00{iter_num:04d}"
    walker_dir = f"00{walker_id:04d}"
    seg_dir = os.path.join(base_path, "traj_segs", iter_dir, walker_dir)

    rmsd_path = os.path.join(seg_dir, RMSD_FILENAME)
    rg_path = os.path.join(seg_dir, RG_FILENAME)

    try:
        # Drop the first row (usually header) and take the last column (value)
        rmsd = np.loadtxt(rmsd_path, skiprows=1, usecols=-1)
        rg = np.loadtxt(rg_path, skiprows=1, usecols=-1)
    except Exception:
        return None, None

    # Ensure 1D arrays and same length
    rmsd = np.atleast_1d(rmsd)
    rg = np.atleast_1d(rg)
    n = min(len(rmsd), len(rg))
    if n == 0:
        return None, None

    return rmsd[:n], rg[:n]


def count_iters_and_walkers(base_path: str):
    """
    Inspect traj_segs to determine number of iterations and walkers per iteration.
    Mirrors the logic of data_extract.py.
    """
    traj_root = os.path.join(base_path, "traj_segs")
    iters = len(next(os.walk(traj_root))[1])

    iter_sizes = []
    for i in range(iters):
        iter_dir = os.path.join(traj_root, f"00{i + 1:04d}")
        n_walkers = len(next(os.walk(iter_dir))[1])
        iter_sizes.append(n_walkers)
    return iters, iter_sizes


def extract_lineage_rmsd_rg(
    base_path: str,
    west_path: str = "west.h5",
    output_path: str = "rmsd_rg_lineage.dat",
):
    """
    For each walker in iteration 1:
      1. Copy its RMSD and RG data.
      2. For each subsequent iteration, find all walkers generated from it
         (via parent_id in west.h5) and copy their RMSD/RG.
      3. Label data for iteration >= 2 as:
           walker_id=<id> iteration=<iter> ; parent_id=<pid>, iteration=<prev_iter>
    All data are appended to a single output file.
    """
    n_iters, iter_sizes = count_iters_and_walkers(base_path)
    west_full_path = west_path if os.path.isabs(west_path) else os.path.join(base_path, west_path)

    children, weights = build_children_map(west_full_path, n_iters)

    # Loop over all walkers in iteration 1, creating one file per root walker
    n_walkers_iter1 = iter_sizes[0]
    for root_walker in range(n_walkers_iter1):
        # Files named lineage_0.dat, lineage_1.dat, ...
        per_walker_out = os.path.join(base_path, f"lineage_{root_walker}.dat")
        with open(per_walker_out, "w") as out:
            out.write("# RMSD and RG lineage data for walker in iteration 1\n")
            out.write("# Columns: rmsd rg\n\n")

            # Step 1: data for the walker in iteration 1
            rmsd, rg = read_rmsd_rg_for_segment(base_path, 1, root_walker)
            w1 = weights.get(1, {}).get(root_walker)
            w_str = f", weight={w1}" if w1 is not None else ""
            if rmsd is not None and rg is not None:
                out.write(
                    f"# walker_id={root_walker} iteration=1{w_str} ; parent_id=None, iteration=None\n"
                )
                for r, g in zip(rmsd, rg):
                    out.write(f"{r:12.6f} {g:12.6f}\n")
                out.write("\n")

            # Steps 2–3: propagate through subsequent iterations
            current_generation = {root_walker}
            for iter_num in range(2, n_iters + 1):
                cmap = children.get(iter_num, {})
                next_generation = set()
                for parent_id in current_generation:
                    child_ids = cmap.get(parent_id, [])
                    for child_id in child_ids:
                        rmsd, rg = read_rmsd_rg_for_segment(base_path, iter_num, child_id)
                        if rmsd is None or rg is None:
                            continue
                        w = weights.get(iter_num, {}).get(child_id)
                        w_str = f", weight={w}" if w is not None else ""
                        out.write(
                            f"# walker_id={child_id} iteration={iter_num}{w_str} ; "
                            f"parent_id={parent_id}, iteration={iter_num - 1}\n"
                        )
                        for r, g in zip(rmsd, rg):
                            out.write(f"{r:12.6f} {g:12.6f}\n")
                        out.write("\n")
                        next_generation.add(child_id)

                # Move to next generation of descendants
                if not next_generation:
                    break
                current_generation = next_generation


if __name__ == "__main__":
    # Default paths taken from original data_extract.py
    BASE_PATH = "/expanse/lustre/scratch/ssonti/temp_project/amber_learn/chignolin_tutorial/westpa_tutorials/tutorial7.3-chignolin/ParGaMD/WE"
    WEST_PATH = "west.h5"
    OUTPUT_PATH = "rmsd_rg_lineage.dat"

    extract_lineage_rmsd_rg(BASE_PATH, WEST_PATH, OUTPUT_PATH)


