"""SHAP feature-importance analysis for L vs D enantiomer classification.

Given two TIS/RETIS simulations (L and D enantiomers of the same permeating
molecule), trains a WHAM-weighted classifier to predict which simulation a
row came from, explains it with SHAP, and runs the same pipeline on control
problems that contain no chirality.

Rows (-rows)
------------
crossings (default)
    Every (path, interface) first-crossing point from both simulations,
    pooled into one dataset with the interface value λᵢ appended as an extra
    feature: one model for all interfaces. The rows are the flux through each
    interface, which is what a rate question needs (see shap-ml).
frames
    Every frame of the plus paths that lies inside a -slabs window of the
    order parameter, thinned by -stride and capped at -max-rows per
    simulation and window: one model per window. Within a window the two
    simulations get equal total weight, so the model compares
    p_L(x | window) with p_D(x | window), the equilibrium distributions at
    matched depth. That is the quantity cv-compare and chiral-compare's ΔΔG
    work with, and the model's log-odds estimate ln p_D(x|z) - ln p_L(x|z),
    a free-energy difference in kT. For a structural L/D question these are
    the right rows: a crossing is one frame per path, while a path that
    dwells in a window samples it many times over.

    Only frames between the first and last interface are used; the plus
    paths sample nothing below lambda_A beyond their end points.

Folds
-----
StratifiedGroupKFold, with a group per -block consecutive path numbers of
one simulation. Infinity-RETIS paths share only their shooting frame with
their parent, so single paths are nearly independent; but slow membrane
variables (area per lipid, thickness, lipid counts) drift over hundreds of
paths, and a block of 250 keeps such a stretch of the run in one fold.
-block 1 gives one group per path.

Controls (-controls, on by default)
-----------------------------------
With one run per enantiomer, a classifier separates *runs*: anything that
differs between the two runs (equilibration, drift, box size) separates them
as well as chirality would. Every window, or for crossings every interface,
therefore reports L vs D beside

  L_early_vs_late, D_early_vs_late
      the first against the second half of one run, split at the median path
      number (on a block edge), with the same features and pipeline. There is
      no chirality in it; an AUC above 0.5 is drift within one run.
  run_level
      L vs D on the -run-level CVs alone (box, area per lipid and thickness
      by default), which are taken out of the main model. An AUC above 0.5
      means the two runs' membranes differ whatever the permeant does.

The AUC table gives each with a 95% interval from a block bootstrap of the
out-of-fold predictions, and for L vs D the excess over the highest null
and whether its lower bound clears that null. The controls give a floor, not
a proof: only a second, independent run of one enantiomer tests the
replica-to-replica spread.

WHAM weights: in crossings mode each simulation's weights sum to 1, so both
carry the same total weight whatever their number of paths; they are pooled
as-is (the model fit rescales the pooled weights by one global factor, which
keeps that balance). With -no-reweight every path gets weight 1 instead.

Filtering (-paths):
  all         — all plus-ensemble paths (default)
  reactive    — only paths labelled reactive
  nonreactive — only paths labelled non-reactive

CLI command: ``chiroflux shap-enantiomer``
"""

import datetime
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated, Optional

import matplotlib.pyplot as plt
import numpy as np
import tomli
import typer

from . import panels
from .crossings import load_crossings, report_chiral_coverage
from .cvs import (
    _apply_angle_transforms,
    _apply_cv_flip,
    _apply_cv_mirror,
    _apply_cv_phase_shift,
    _apply_cv_rename,
    _apply_z_corrections,
)
from .pathdata import (
    _PATHS_CHOICES,
    _check_overwrite,
    _compute_path_weights,
    _discover_columns,
    _extract_cv_crossings,
    _extract_path_metadata,
    _load_interfaces_from_toml,
    _load_path_table,
    _load_trajectory,
    _matches_any,
)
from .plotting import _plot_importance_bar
from .shap_analysis import (
    _MODEL_LABELS,
    MODEL_CHOICES,
    SHAP_DEVICE_CHOICES,
    SVM_DEVICE_CHOICES,
    _calibration_metrics,
    _model_shap_kfold,
    _plot_calibration,
    _plot_roc_curves,
    _plot_shap_dependence,
    _plot_shap_summary,
)

ROWS_CHOICES = ("crossings", "frames")
RUN_LEVEL_DEFAULT = "Box,Mem_APL,Mem_thick"

#: The comparison every unit is about, and the controls reported beside it.
LD = "L_vs_D"
NULLS = ("L_early_vs_late", "D_early_vs_late", "run_level")

_Z_COLS = [
    "z_NTop", "z_NBot", "z_PTop", "z_PBot",
    "z_O2_T", "z_O2_B", "z_O3_T", "z_O3_B",
    "z_C2_T", "z_C2_B", "z_C3_T", "z_C3_B",
]


def _load_sim_data(
    toml_path, data_path, cv_dir, op_col, cv_cols_list, exclude_list, nskip,
    subgrid=None, reweight=True, crossings=None, label="",
):
    """Load one TIS simulation into the arrays needed for L/D analysis.

    Parameters
    ----------
    crossings : str or None
        A prepare-crossings table, read instead of the CV files in `cv_dir`.
    label : str
        Prefix for the CX_-coverage report, e.g. "L: ".
    subgrid : array-like or None
        Interface values at which to extract CV crossing points.  If None,
        the simulation's own interfaces are used.  Pass a common grid shared
        between L and D so that the lambda feature has identical values for
        both simulations and cannot confound the classifier.
        WHAM weights are always computed with the simulation's own interfaces.
    reweight : bool
        If False, every path gets weight 1 instead of its WHAM weight.

    Returns
    -------
    interfaces   : (M,) float — simulation's own TIS interface values.
    pnr          : (N,) int  — path numbers.
    path_weights : (N,) float — WHAM path weights (all 1 if not reweight).
    cv_array     : (N, N_cvs, M_grid) float — CV values at first crossing.
    cv_names     : list[str] — CV column names, length N_cvs.
    labels       : (N,) float — 1 = reactive, 0 = non-reactive, NaN = missing.
    is_plus      : (N,) bool  — True for plus-ensemble paths.
    """
    with open(toml_path, "rb") as f:
        cfg = tomli.load(f)
    interfaces = np.asarray(cfg["simulation"]["interfaces"], dtype=float)
    M = len(interfaces)

    pnr, maxop, path_f, path_w = _load_path_table(data_path, nskip, M)
    path_weights = _compute_path_weights(maxop, path_f, path_w, interfaces)
    if not reweight:
        path_weights = np.ones_like(path_weights)

    crossing_grid = subgrid if subgrid is not None else interfaces
    if crossings:
        cv_array, cv_names, labels, is_plus, info = load_crossings(
            crossings, pnr, crossing_grid, op_col,
            cv_cols=cv_cols_list, exclude=exclude_list,
        )
        report_chiral_coverage(info, path_weights, is_plus, label=label)
    else:
        cv_array, cv_names, _ = _extract_cv_crossings(
            cv_dir=cv_dir,
            pnr_expected=pnr,
            subgrid=crossing_grid,
            op_col=op_col,
            cv_cols=cv_cols_list,
            exclude=exclude_list,
        )
        labels, is_plus = _extract_path_metadata(cv_dir, pnr)

    return interfaces, pnr, path_weights, cv_array, cv_names, labels, is_plus


def _keep_paths(labels, is_plus, paths_filter):
    """Plus-ensemble paths with a label, filtered by -paths."""
    keep = is_plus & np.isfinite(labels)
    if paths_filter == "reactive":
        keep &= labels == 1.0
    elif paths_filter == "nonreactive":
        keep &= labels == 0.0
    return keep


def _block_groups(pnr, sim, block):
    """Fold group of each row: its simulation and its block of `block`
    consecutive path numbers (block 1: one group per path)."""
    b = np.asarray(pnr, dtype=np.int64) // max(int(block), 1)
    pairs = np.stack([np.asarray(sim, dtype=np.int64), b], axis=1)
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)


def _half_split(pnr, block):
    """Path number splitting a run into an early and a late half (early:
    pnr < split): the median of `pnr`, moved to the nearest block edge so
    that no fold group holds paths of both halves."""
    med = float(np.median(np.asarray(pnr, dtype=float)))
    if block > 1:
        return float(round(med / block) * block)
    return med


def _pool_ld_dataset(
    cv_array_l, path_weights_l, pnr_l, labels_l, is_plus_l,
    cv_array_d, path_weights_d, pnr_d, labels_d, is_plus_d,
    interfaces,
    paths_filter="all",
    block=1,
):
    """Pool L and D crossing points into a single (X, y, weights, groups) array.

    Each (path, interface) pair that exists becomes one row.  λᵢ is appended
    as the last feature column so the model can capture interface-specific
    L/D differences. Group IDs are per block of `block` consecutive path
    numbers of one simulation, so StratifiedGroupKFold keeps all rows of a
    block in the same fold.

    Returns
    -------
    X      : (N_rows, N_cvs + 1) — CV values at crossing + lambda.
    y      : (N_rows,) float     — 0 = L, 1 = D.
    w      : (N_rows,) float     — WHAM path weight of each row's path.
    groups : (N_rows,) int       — fold group (simulation, path-number block).
    pnr    : (N_rows,) int       — path number of each row.
    """
    M = len(interfaces)
    X_parts, y_parts, w_parts, p_parts = [], [], [], []

    for sim_id, (cv_array, path_weights, pnr, labels, is_plus) in enumerate([
        (cv_array_l, path_weights_l, pnr_l, labels_l, is_plus_l),  # 0 = L
        (cv_array_d, path_weights_d, pnr_d, labels_d, is_plus_d),  # 1 = D
    ]):
        sim_name = "L" if sim_id == 0 else "D"
        mask = _keep_paths(labels, is_plus, paths_filter)

        cv_arr = cv_array[mask]      # (N, N_cvs, M)
        pw     = path_weights[mask]  # (N,)
        N      = cv_arr.shape[0]
        N_cvs  = cv_arr.shape[1]

        if N == 0:
            warnings.warn(
                f"Simulation {sim_name}: no paths remain after applying "
                f"paths='{paths_filter}'. Check your filter and data.",
                stacklevel=3,
            )
            continue

        # (N, N_cvs, M) → (N*M, N_cvs); tile interfaces to (N*M, 1)
        X_flat  = cv_arr.transpose(0, 2, 1).reshape(N * M, N_cvs)
        lam_col = np.tile(interfaces, N)[:, np.newaxis]
        X_parts.append(np.hstack([X_flat, lam_col]))

        y_parts.append(np.full(N * M, float(sim_id)))
        w_parts.append(np.repeat(pw, M))
        p_parts.append(np.repeat(np.asarray(pnr)[mask], M))

    if not X_parts:
        raise ValueError(
            "No paths remain in either simulation after filtering. "
            "Cannot build dataset."
        )

    y = np.concatenate(y_parts)
    pnr_rows = np.concatenate(p_parts).astype(np.int64)
    return (
        np.vstack(X_parts),
        y,
        np.concatenate(w_parts),
        _block_groups(pnr_rows, y, block),
        pnr_rows,
    )


def _monotone_nearest(shorter, longer):
    """For each element of `shorter` (sorted), return the nearest element of
    `longer` (sorted) while preserving order: no element of `longer` is reused
    and the selected indices are strictly increasing.

    Uses a greedy O(n + m) scan that is exact for sorted inputs.
    """
    matched = np.empty(len(shorter))
    j = 0
    for i, s in enumerate(shorter):
        # j_max: must leave enough elements in `longer` for the remaining matches
        j_max = len(longer) - (len(shorter) - i)
        while j < j_max and abs(longer[j + 1] - s) <= abs(longer[j] - s):
            j += 1
        matched[i] = longer[j]
        j += 1
    return matched


def _compute_common_grid(interfaces_l, interfaces_d):
    """Compute a common interface grid from two (possibly unequal-length) arrays.

    Equal counts: elementwise mean (unchanged from before).

    Unequal counts: the shorter array is taken as the skeleton; for each of its
    points the nearest point in the longer array is found via
    :func:`_monotone_nearest` (preserving order), and the pair is averaged.
    This keeps every common-grid point close to an actual interface position from
    both simulations, with no assumption about even spacing.

    Shared endpoints are pinned exactly so physical boundaries are not shifted
    by floating-point rounding.

    Returns
    -------
    common_grid : ndarray, shape (min(M_L, M_D),)
    """
    M_l, M_d = len(interfaces_l), len(interfaces_d)
    if M_l == M_d:
        grid = (interfaces_l + interfaces_d) / 2.0
    elif M_l < M_d:
        grid = (interfaces_l + _monotone_nearest(interfaces_l, interfaces_d)) / 2.0
    else:
        grid = (_monotone_nearest(interfaces_d, interfaces_l) + interfaces_d) / 2.0
    if np.isclose(interfaces_l[0],  interfaces_d[0]):
        grid[0]  = interfaces_l[0]
    if np.isclose(interfaces_l[-1], interfaces_d[-1]):
        grid[-1] = interfaces_l[-1]
    return np.round(grid, decimals=3)  # round to avoid floating-point noise


# ── frames mode ───────────────────────────────────────────────────────────


def _parse_slabs(spec, grid):
    """The order-parameter windows of -slabs, as [(lo, hi), ...].

    'e0,e1,e2,...' gives the adjacent windows between consecutive edges;
    'lo:hi,lo:hi,...' gives any windows, which may leave gaps or overlap.
    Empty: the windows between consecutive points of `grid`. Every window
    must lie between the first and the last point of `grid`.
    """
    items = [s.strip() for s in (spec or "").split(",") if s.strip()]
    try:
        if not items:
            edges = [float(v) for v in grid]
            windows = list(zip(edges[:-1], edges[1:]))
        elif any(":" in s for s in items):
            if not all(s.count(":") == 1 for s in items):
                raise typer.BadParameter(
                    f"-slabs: give either edges 'e0,e1,...' or windows "
                    f"'lo:hi,lo:hi,...', not a mix; got {spec!r}"
                )
            windows = [tuple(float(v) for v in s.split(":")) for s in items]
        else:
            edges = [float(s) for s in items]
            if len(edges) < 2:
                raise typer.BadParameter(f"-slabs: need at least two edges, got {spec!r}")
            windows = list(zip(edges[:-1], edges[1:]))
    except ValueError as exc:
        raise typer.BadParameter(f"-slabs: not a number in {spec!r} ({exc})") from exc

    lo_ok, hi_ok = float(grid[0]) - 1e-9, float(grid[-1]) + 1e-9
    for lo, hi in windows:
        if not hi > lo:
            raise typer.BadParameter(f"-slabs: window {lo:g}:{hi:g} is empty or reversed")
        if lo < lo_ok or hi > hi_ok:
            raise typer.BadParameter(
                f"-slabs: window {lo:g}:{hi:g} leaves the interfaces' range "
                f"[{grid[0]:g}, {grid[-1]:g}]; the plus paths do not sample outside it"
            )
    return [(float(lo), float(hi)) for lo, hi in windows]


def _slab_label(lo, hi):
    return f"{lo:g}:{hi:g}"


def _frame_rows(job):
    """Worker: the frames of one CV file that fall inside any window.

    Returns ((op, X float32), None), or (None, reason) for a file that
    cannot be used."""
    fpath, op_idx, cv_idxs, windows, stride, encoding = job
    try:
        frames = _load_trajectory(Path(fpath), encoding)
    except Exception as exc:  # noqa: BLE001 - reported by the caller, file skipped
        return None, f"could not parse {fpath}: {exc}"
    if frames.shape[1] <= max(op_idx, *cv_idxs):
        return None, f"{fpath}: too few columns"
    frames = frames[:: max(int(stride), 1)]
    op = frames[:, op_idx]
    keep = np.zeros(len(op), dtype=bool)
    for lo, hi in windows:
        keep |= (op >= lo) & (op < hi)
    return (op[keep], frames[keep][:, cv_idxs].astype(np.float32)), None


def _n_workers(n_jobs):
    """joblib-style n_jobs (-1 = all cores) as a worker count."""
    if n_jobs > 0:
        return int(n_jobs)
    return max(1, (os.cpu_count() or 1) + 1 + int(n_jobs))


def _load_slab_frames(
    toml_path, data_path, cv_dir, op_col, cv_cols, exclude, nskip, windows,
    stride=1, reweight=True, paths_filter="all", workers=1, encoding="utf-8",
):
    """Every frame of one simulation's kept plus paths inside the windows.

    Returns a dict with X (n, C) float32, op (n,), pnr (n,), w (n,) — the
    WHAM weight of the frame's path, or 1 without reweight — the CV names,
    and paths: the kept path numbers whose file could be read.
    """
    cv_dir = Path(cv_dir)
    interfaces = _load_interfaces_from_toml(toml_path)
    pnr, maxop, path_f, path_w = _load_path_table(data_path, nskip, len(interfaces))
    weights = _compute_path_weights(maxop, path_f, path_w, interfaces)
    if not reweight:
        weights = np.ones_like(weights)

    labels, is_plus = _extract_path_metadata(cv_dir, pnr, encoding=encoding)
    keep = _keep_paths(labels, is_plus, paths_filter)
    pnr, weights = pnr[keep], weights[keep]
    if len(pnr) == 0:
        raise ValueError(f"{cv_dir}: no paths remain after paths='{paths_filter}'.")

    names, op_idx, cv_idxs = _discover_columns(
        cv_dir, pnr, op_col, cv_cols, encoding, exclude=exclude
    )
    jobs, rows = [], []
    for j, p in enumerate(pnr):
        fpath = cv_dir / f"{p}.txt"
        if fpath.exists():
            jobs.append((str(fpath), op_idx, cv_idxs, windows, stride, encoding))
            rows.append(j)

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_frame_rows, jobs, chunksize=8))
    else:
        results = [_frame_rows(job) for job in jobs]

    ops, xs, ps, ws, used, problems = [], [], [], [], [], []
    for j, (got, why) in zip(rows, results):
        if got is None:
            problems.append(why)
            continue
        op, x = got
        used.append(pnr[j])
        ops.append(op)
        xs.append(x)
        ps.append(np.full(len(op), pnr[j], dtype=np.int64))
        ws.append(np.full(len(op), weights[j]))
    if len(jobs) < len(pnr):
        warnings.warn(
            f"{len(pnr) - len(jobs)}/{len(pnr)} trajectory files not found in {cv_dir}.",
            stacklevel=2,
        )
    for why in problems[:5]:
        warnings.warn(why, stacklevel=2)
    if len(problems) > 5:
        warnings.warn(f"... and {len(problems) - 5} more unusable files.", stacklevel=2)
    if not xs:
        raise ValueError(f"{cv_dir}: none of the kept paths could be read.")

    return {
        "X": np.concatenate(xs),
        "op": np.concatenate(ops),
        "pnr": np.concatenate(ps),
        "w": np.concatenate(ws),
        "names": names,
        "paths": np.asarray(used, dtype=np.int64),
    }


def _subsample_windows(fr, windows, max_rows, rng):
    """Cap every window at `max_rows` rows of this simulation, drawn at random,
    and drop the rows no window keeps. Uniform row sampling leaves the
    weighted distribution unbiased: each kept row keeps its path's weight.

    Returns the compacted dict and, per window, the indices of its rows."""
    chosen = []
    for lo, hi in windows:
        idx = np.flatnonzero((fr["op"] >= lo) & (fr["op"] < hi))
        if max_rows and len(idx) > max_rows:
            idx = np.sort(rng.choice(idx, size=max_rows, replace=False))
        chosen.append(idx)
    union = np.unique(np.concatenate(chosen)) if chosen else np.zeros(0, np.int64)
    small = {k: (v[union] if k in ("X", "op", "pnr", "w") else v) for k, v in fr.items()}
    return small, [np.searchsorted(union, idx) for idx in chosen]


# ── corrections ───────────────────────────────────────────────────────────


def _correct(arr, names, *, cos, cos2, exclude, drop_z_ref, mirror, flip, phase, rename):
    """One simulation's representation and symmetry corrections, in order:
    angles, z re-referencing, mirror, flip, phase shift, then renaming.
    `arr` is (N, N_cvs, M); frames use M = 1."""
    arr, names = _apply_angle_transforms(arr, names, cos, cos2)
    arr, names = _apply_z_corrections(arr, names, _Z_COLS, exclude, drop_ref=drop_z_ref)
    # θ → −θ: signed chirality-odd CVs (dihedrals in [-180,180]), where L has
    # φ and D has −φ by symmetry alone.
    arr, names = _apply_cv_mirror(arr, names, mirror)
    # θ → 180 − θ: unsigned angles against the membrane normal, whose +z and
    # −z face swap for a permeant entering from the other leaflet.
    arr, names = _apply_cv_flip(arr, names, flip)
    # φ → φ + 180: periodic phases whose mirror image is half a cycle away
    # (the Cremer-Pople puckering phase).
    arr, names = _apply_cv_phase_shift(arr, names, phase)
    if rename:
        names = _apply_cv_rename(names, rename)
    return arr, names


# ── fitting a unit: L vs D and its controls ───────────────────────────────


def _balance(w, y, ok):
    """Rescale the weights so both classes carry the same total weight over
    the usable rows `ok` (a 1:1 prior: the log-odds are then a density ratio)."""
    w = np.asarray(w, dtype=float).copy()
    for c in (0.0, 1.0):
        m = y == c
        s = w[m & ok].sum()
        if s > 0:
            w[m] /= s
    return w


def _auc_ci(y, score, w, groups, n_boot=200, seed=0):
    """Weighted ROC AUC of `score` for y = 1 against y = 0, with a 95%
    percentile interval from a block bootstrap: the fold groups are drawn
    with replacement within each class, each bringing all of its rows.

    Ties count one half, as in scikit-learn. The interval covers the
    sampling of the evaluated rows, not the refitting of the models.
    Returns (auc, lo, hi); NaN where a class is missing.
    """
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(y) & np.isfinite(score) & np.isfinite(w)
    y, s, w, g = y[ok], score[ok], w[ok], np.asarray(groups)[ok]
    nan = (np.nan, np.nan, np.nan)
    if not (np.any(y == 0) and np.any(y == 1)):
        return nan

    _, tie = np.unique(s, return_inverse=True)
    tie = tie.reshape(-1)
    n_tie = int(tie.max()) + 1
    pos = y == 1

    def auc(mult):
        ww = w * mult
        w1 = np.bincount(tie, weights=np.where(pos, ww, 0.0), minlength=n_tie)
        w0 = np.bincount(tie, weights=np.where(pos, 0.0, ww), minlength=n_tie)
        W1, W0 = w1.sum(), w0.sum()
        if W1 <= 0 or W0 <= 0:
            return np.nan
        below = np.cumsum(w0) - w0
        return float(np.sum(w1 * (below + 0.5 * w0)) / (W1 * W0))

    point = auc(np.ones(len(y)))
    if not n_boot:
        return point, np.nan, np.nan
    units, unit_of = np.unique(
        np.asarray(g, dtype=np.int64) * 2 + pos, return_inverse=True
    )
    unit_of = unit_of.reshape(-1)
    unit_pos = units % 2 == 1
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        count = np.zeros(len(units))
        for cls in (False, True):
            idx = np.flatnonzero(unit_pos == cls)
            count[idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)))
        reps[b] = auc(count[unit_of])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return point, float(lo), float(hi)


def _comparisons(sim, pnr, splits, main_cols, run_cols, controls):
    """The problems fitted on one dataset: (name, rows, labels, columns)."""
    every = np.ones(len(sim), dtype=bool)
    out = [(LD, every, sim.astype(float), main_cols)]
    if not controls:
        return out
    for s, name in ((0, "L"), (1, "D")):
        rows = sim == s
        out.append((f"{name}_early_vs_late", rows,
                    (pnr[rows] >= splits[s]).astype(float), main_cols))
    if run_cols:
        out.append(("run_level", every, sim.astype(float), run_cols))
    return out


def _fit_unit(
    X, sim, w, pnr, groups, names, main_cols, run_cols, splits, report, *,
    controls, balance, n_boot, seed, fit_kw, where,
):
    """Fit L vs D (with SHAP) and its controls (AUC only) on one dataset.

    report : [(label, position, mask)], the row subsets whose AUC is
             reported; the first must be the whole dataset, and only it gets
             the per-fold AUCs.

    Returns (main, records). main is None if L vs D had too few blocks;
    otherwise a dict with its feature matrix, names and _model_shap_kfold
    result.
    """
    n_splits = fit_kw["n_splits"]
    main, records = None, []
    for name, rows, y, cols in _comparisons(sim, pnr, splits, main_cols, run_cols, controls):
        idx = np.flatnonzero(rows)
        Xc = X[np.ix_(idx, cols)]
        ok = np.all(np.isfinite(Xc), axis=1)
        wc = _balance(w[idx], y, ok) if balance else w[idx]
        gc = groups[idx]
        blocks = [len(np.unique(gc[ok & (y == c)])) for c in (0.0, 1.0)]
        base = {"comparison": name, "blocks_0": blocks[0], "blocks_1": blocks[1]}
        if min(blocks) < n_splits:
            print(f"  {where}{name}: skipped, {blocks[0]} and {blocks[1]} fold "
                  f"groups in the two classes, fewer than -n-splits {n_splits}.")
            for label, position, _ in report:
                records.append({**base, "unit": label, "position": position})
            continue

        print(f"  {where}{name} ({int(ok.sum())} rows) …")
        res = _model_shap_kfold(
            Xc, y, [names[i] for i in cols], sample_weight=wc, groups=gc,
            explain=name == LD, **fit_kw,
        )
        fold_auc, proba = res[2], res[5]
        if name == LD:
            main = {"X": Xc, "names": [names[i] for i in cols], "result": res}
        for k, (label, position, mask) in enumerate(report):
            m = mask[idx]
            auc, lo, hi = _auc_ci(y[m], proba[m], wc[m], gc[m], n_boot=n_boot, seed=seed)
            used = m & np.isfinite(proba)
            records.append({
                **base, "unit": label, "position": position,
                "auc": auc, "lo": lo, "hi": hi,
                "fold_auc_mean": float(np.nanmean(fold_auc)) if k == 0 else np.nan,
                "fold_auc_sd": float(np.nanstd(fold_auc)) if k == 0 else np.nan,
                "rows_0": int(np.sum(used & (y == 0))),
                "rows_1": int(np.sum(used & (y == 1))),
            })
    return main, records


def _summarise(records):
    """Add, to every L vs D record, the highest null AUC of its unit, the
    excess over it, and whether the L vs D lower bound clears it."""
    for rec in records:
        if rec["comparison"] != LD:
            continue
        nulls = [r.get("auc", np.nan) for r in records
                 if r["unit"] == rec["unit"] and r["comparison"] in NULLS]
        nulls = [a for a in nulls if np.isfinite(a)]
        if not nulls or not np.isfinite(rec.get("auc", np.nan)):
            continue
        rec["null_max"] = max(nulls)
        rec["excess"] = rec["auc"] - rec["null_max"]
        rec["clears_nulls"] = bool(np.isfinite(rec["lo"]) and rec["lo"] > rec["null_max"])
    return records


_TABLE_COLS = (
    "unit", "position", "comparison", "auc", "lo", "hi", "fold_auc_mean",
    "fold_auc_sd", "rows_0", "rows_1", "blocks_0", "blocks_1", "null_max",
    "excess", "clears_nulls",
)


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{float(v):.4f}"
    return str(v)


def _write_auc_table(path, records, header):
    with open(path, "w") as f:
        for line in header:
            f.write(f"# {line}\n")
        f.write("\t".join(_TABLE_COLS) + "\n")
        for rec in records:
            f.write("\t".join(_fmt(rec.get(c)) for c in _TABLE_COLS) + "\n")
    print(f"AUC table with controls saved to {path}.")


def _print_summary(records):
    """One line per unit: L vs D, the nulls, and the verdict."""
    units = list(dict.fromkeys(r["unit"] for r in records))
    print("\n  unit           L_vs_D [95%]            L half  D half  run   excess  clears")
    for u in units:
        by = {r["comparison"]: r for r in records if r["unit"] == u}
        ld = by.get(LD, {})

        def a(name):
            v = by.get(name, {}).get("auc", np.nan)
            return f"{v:6.3f}" if np.isfinite(v) else "     -"

        ci = (f"[{ld['lo']:.3f}, {ld['hi']:.3f}]"
              if np.isfinite(ld.get("lo", np.nan)) else " " * 14)
        ex = ld.get("excess", np.nan)
        print(f"  {u:<14} {a(LD)} {ci:<16} {a('L_early_vs_late')}  "
              f"{a('D_early_vs_late')}  {a('run_level')}  "
              f"{(f'{ex:+.3f}' if np.isfinite(ex) else '     -')}  "
              f"{_fmt(ld.get('clears_nulls')) or '-'}")


# Categorical slots 1-4 of the reference palette, in fixed order, each with
# its own marker so a series is never told apart by colour alone.
_SERIES_STYLE = {
    LD:                ("#257de0", "o", "L vs D"),
    "L_early_vs_late": ("#f47230", "s", "L early vs late"),
    "D_early_vs_late": ("#00b894", "^", "D early vs late"),
    "run_level":       ("#f2a600", "D", "run-level CVs, L vs D"),
}


def _plot_auc_controls(records, out_path, xlabel, title, overw=False):
    """AUC of L vs D and of each control along the order parameter."""
    _check_overwrite(out_path, overw)
    pts = [r for r in records
           if np.isfinite(r.get("position", np.nan)) and np.isfinite(r.get("auc", np.nan))]
    if not pts:
        return
    xs = np.unique([r["position"] for r in pts])
    step = float(np.min(np.diff(xs))) if len(xs) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(max(6.0, 0.45 * len(xs) + 3.0), 4.2))
    ax.axhline(0.5, color="#9c9c9c", lw=1.0, ls="--", zorder=1)
    names = [n for n in _SERIES_STYLE if any(r["comparison"] == n for r in pts)]
    for k, name in enumerate(names):
        color, marker, label = _SERIES_STYLE[name]
        rs = sorted((r for r in pts if r["comparison"] == name), key=lambda r: r["position"])
        dodge = (k - (len(names) - 1) / 2) * 0.08 * step
        x = np.array([r["position"] for r in rs]) + dodge
        y = np.array([r["auc"] for r in rs])
        lo = np.array([r.get("lo", np.nan) for r in rs])
        hi = np.array([r.get("hi", np.nan) for r in rs])
        err = np.vstack([np.where(np.isfinite(lo), y - lo, 0.0),
                         np.where(np.isfinite(hi), hi - y, 0.0)])
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, ms=5, lw=1.2,
                    elinewidth=1.0, capsize=0, label=label, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ROC AUC, out of fold (95% block bootstrap)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, color="#e0e0e0", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"AUC-vs-controls plot saved to {out_path}")


def _explain_plots(main, out_dir, model_type, top_n, overw):
    """The per-model figures of the L vs D fit: beeswarm, importance bar,
    dependence, ROC and calibration."""
    shap_values, mean_abs_shap, _, fold_roc, oof_true, oof_proba = main["result"]
    X, names = main["X"], main["names"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if shap_values is not None:
        _plot_shap_summary(shap_values, X, names, str(out_dir / "shap_beeswarm.png"), overw=overw)
    _plot_importance_bar(
        mean_abs_shap, names, str(out_dir / "shap_bar.png"), overw=overw,
        xlabel="Mean permutation importance" if model_type == "svm" else "Mean |SHAP value|",
        title="Feature Importance (permutation)" if model_type == "svm" else "SHAP Feature Importance",
    )
    if shap_values is not None:
        _plot_shap_dependence(shap_values, X, names, str(out_dir), prefix="", top_n=top_n, overw=overw)
    _plot_roc_curves(fold_roc, str(out_dir / "roc.png"), overw=overw)
    _plot_calibration(oof_true, oof_proba, str(out_dir / "calibration.png"), overw=overw)
    return _calibration_metrics(oof_true, oof_proba)


def _split_list(value):
    return [p.strip() for p in value.split(",") if p.strip()] if value else []


def shap_enantiomer(
    # ── Input data ────────────────────────────────────────────────────────
    dir_l: Annotated[str, typer.Option("-dir-l", help="Root directory of the L simulation", rich_help_panel=panels.INPUT)] = "L",
    dir_d: Annotated[str, typer.Option("-dir-d", help="Root directory of the D simulation", rich_help_panel=panels.INPUT)] = "D",
    toml_l: Annotated[str, typer.Option("-toml-l", help="Toml filename inside -dir-l", rich_help_panel=panels.INPUT)] = "infretis.toml",
    data_l: Annotated[str, typer.Option("-data-l", help="Data filename inside -dir-l", rich_help_panel=panels.INPUT)] = "infretis_data.txt",
    toml_d: Annotated[str, typer.Option("-toml-d", help="Toml filename inside -dir-d", rich_help_panel=panels.INPUT)] = "infretis.toml",
    data_d: Annotated[str, typer.Option("-data-d", help="Data filename inside -dir-d", rich_help_panel=panels.INPUT)] = "infretis_data.txt",
    crossings_l: Annotated[Optional[str], typer.Option("-crossings-l", help="Crossing table (prepare-crossings) inside -dir-l, read instead of <dir-l>/ML: the same values without parsing every CV file, plus any CX_ columns from the chiral-extract cache. -rows crossings only", rich_help_panel=panels.INPUT)] = None,
    crossings_d: Annotated[Optional[str], typer.Option("-crossings-d", help="Crossing table inside -dir-d, read instead of <dir-d>/ML; see -crossings-l", rich_help_panel=panels.INPUT)] = None,
    op_col: Annotated[str, typer.Option("-op-col", help="Order-parameter column name", rich_help_panel=panels.INPUT)] = "OP_Lamb",

    # ── Dataset construction ──────────────────────────────────────────────
    paths: Annotated[str, typer.Option("-paths", help="Which paths to include: 'all', 'reactive', 'nonreactive'", rich_help_panel=panels.DATASET)] = "all",
    nskip: Annotated[int, typer.Option("-nskip", help="Skip first nskip rows of each infretis_data.txt", rich_help_panel=panels.DATASET)] = 1000,
    force_interfaces: Annotated[bool, typer.Option("-force-interfaces", help="Allow different interface counts between L and D; both grids are resampled to the shorter length via linear interpolation before averaging into a common grid", rich_help_panel=panels.DATASET)] = False,
    reweight: Annotated[bool, typer.Option("-reweight/-no-reweight", help="Weight each row by its path's WHAM weight (training, AUC and permutation importance), unbiasing across the TIS ensembles; disable to give every path weight 1.", rich_help_panel=panels.DATASET)] = True,
    rows: Annotated[str, typer.Option("-rows", help="What a row is. 'crossings': each path's first crossing of each interface, one model for all of them, lambda as a feature (the flux through each interface). 'frames': every frame inside each -slabs window, one model per window, L and D weighted equally in it (the equilibrium distributions at matched depth, as in cv-compare; the right rows for a structural L/D question)", rich_help_panel=panels.DATASET)] = "crossings",
    slabs: Annotated[Optional[str], typer.Option("-slabs", help="-rows frames: order-parameter windows, either edges 'e0,e1,e2' (adjacent windows) or 'lo:hi,lo:hi' (any windows, gaps allowed). Default: between consecutive interfaces, e.g. -slabs -16:-13.5,-10.6:-7.7", rich_help_panel=panels.DATASET)] = None,
    stride: Annotated[int, typer.Option("-stride", help="-rows frames: keep every Nth frame of each path. Consecutive frames are nearly identical, so thinning costs little information and much memory", rich_help_panel=panels.DATASET)] = 5,
    max_rows: Annotated[int, typer.Option("-max-rows", help="-rows frames: at most this many rows per simulation and window, drawn at random (-seed); 0 = no cap", rich_help_panel=panels.DATASET)] = 100000,

    # ── CV selection ──────────────────────────────────────────────────────
    cv_cols: Annotated[Optional[str], typer.Option("-cv-cols", help="Comma-separated CV columns to use; default = all except -op-col", rich_help_panel=panels.SELECT)] = None,
    exclude: Annotated[Optional[str], typer.Option("-exclude", help="Comma-separated substrings; CVs whose name matches are dropped from both simulations", rich_help_panel=panels.SELECT)] = None,
    exclude_l: Annotated[Optional[str], typer.Option("-exclude-l", help="Comma-separated substrings; CVs whose name matches are dropped from the L simulation only", rich_help_panel=panels.SELECT)] = None,
    exclude_d: Annotated[Optional[str], typer.Option("-exclude-d", help="Comma-separated substrings; CVs whose name matches are dropped from the D simulation only", rich_help_panel=panels.SELECT)] = None,
    name_cv_cols: Annotated[Optional[str], typer.Option("-name-cv-cols", help="Comma-separated 'old:new' pairs to normalise CV names, e.g. '_l_:_u_' or '_l_:_u_,foo:bar'. Applied to both simulations after angle transforms, before the compatibility check. NOTE: substitutions run in order, so a two-way swap ('_u_:_l_,_l_:_u_') collapses both onto one name.", rich_help_panel=panels.SELECT)] = None,
    run_level: Annotated[str, typer.Option("-run-level", help="Comma-separated patterns (matched like -exclude, after renaming) of CVs that describe the whole run rather than the permeant: box size, area per lipid, thickness. They are taken out of the main model and fitted alone as the run_level control; '' keeps them in and skips that control", rich_help_panel=panels.SELECT)] = RUN_LEVEL_DEFAULT,

    # ── CV corrections (representation) ───────────────────────────────────
    angle_cols: Annotated[Optional[str], typer.Option("-angle-cols", help="CV columns in degrees → cos(θ)  [asymmetric molecule]", rich_help_panel=panels.REPR)] = None,
    sym_angle_cols: Annotated[Optional[str], typer.Option("-sym-angle-cols", help="CV columns in degrees → cos²(θ)  [symmetric molecule, or any angle whose reference vector has an arbitrary sign]", rich_help_panel=panels.REPR)] = None,
    drop_z_ref: Annotated[bool, typer.Option("-drop-z-ref", help="Remove the z-reference column (z_Memb) from the feature set after z-corrections are applied; the column is still used as the reference during correction", rich_help_panel=panels.REPR)] = False,

    # ── CV corrections (symmetry, per simulation) ─────────────────────────
    mirror_l: Annotated[Optional[str], typer.Option("-mirror-l", help="Enantiomer mirror (θ → −θ) for the L simulation: comma-separated substrings (a trailing '$' anchors one to the end of the name, e.g. '_tilt$' leaves Mem_u_tiltN alone); matching CVs are multiplied by -1. Also for a column that already holds a cosine against +z (Mem_*_tilt, PRO_mode_*) in a run entered from the other face, where -flip would give 180 - cos. For SIGNED chirality-odd CVs such as dihedrals in [-180,180], where L has φ and D has −φ. Not for arccos angles in [0,180] - use -flip-l (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,
    mirror_d: Annotated[Optional[str], typer.Option("-mirror-d", help="Enantiomer mirror (θ → −θ) for the D simulation: comma-separated substrings (a trailing '$' anchors one to the end of the name, e.g. '_tilt$' leaves Mem_u_tiltN alone); matching CVs are multiplied by -1. Also for a column that already holds a cosine against +z (Mem_*_tilt, PRO_mode_*) in a run entered from the other face, where -flip would give 180 - cos. For SIGNED chirality-odd CVs such as dihedrals in [-180,180], where L has φ and D has −φ. Not for arccos angles in [0,180] - use -flip-d (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,
    flip_l: Annotated[Optional[str], typer.Option("-flip-l", help="Opposite-leaflet entry correction (θ → 180 − θ) for the L simulation: comma-separated substrings. For UNSIGNED angles measured against the membrane normal in [0,180]; swaps the +z (extracellular) and −z (intracellular) face. Degrees only: a column that already holds a cosine needs the mirror instead. Not a chirality operation (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,
    flip_d: Annotated[Optional[str], typer.Option("-flip-d", help="Opposite-leaflet entry correction (θ → 180 − θ) for the D simulation: comma-separated substrings. For UNSIGNED angles measured against the membrane normal in [0,180]; swaps the +z (extracellular) and −z (intracellular) face. Degrees only: a column that already holds a cosine needs the mirror instead. Not a chirality operation (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,
    phase_shift_l: Annotated[Optional[str], typer.Option("-phase-shift-l", help="Half-turn phase advance (φ → φ + 180, wrapped to (-180,180]) for the L simulation: comma-separated substrings. For PERIODIC PHASES whose mirror image is half a cycle away rather than negated - e.g. the Cremer-Pople puckering phase PRO_CP_phi2, whose mirror is φ+180, not −φ (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,
    phase_shift_d: Annotated[Optional[str], typer.Option("-phase-shift-d", help="Half-turn phase advance (φ → φ + 180, wrapped to (-180,180]) for the D simulation: comma-separated substrings. For PERIODIC PHASES whose mirror image is half a cycle away rather than negated - e.g. the Cremer-Pople puckering phase PRO_CP_phi2, whose mirror is φ+180, not −φ (applied after z-corrections, before renaming)", rich_help_panel=panels.SYMMETRY)] = None,

    # ── Model and training ────────────────────────────────────────────────
    models: Annotated[str, typer.Option("-models", help=f"Comma-separated models to run; choices: {', '.join(MODEL_CHOICES)}", rich_help_panel=panels.MODEL)] = "rf,gbm,lgbm,logreg,svm",
    n_splits: Annotated[int, typer.Option("-n-splits", help="Number of stratified group CV folds", rich_help_panel=panels.MODEL)] = 5,
    block: Annotated[int, typer.Option("-block", help="Fold groups are blocks of this many consecutive path numbers of one simulation, so a stretch of slow membrane drift stays in one fold; 1 = one path per group", rich_help_panel=panels.MODEL)] = 250,
    controls: Annotated[bool, typer.Option("-controls/-no-controls", help="Also fit the controls with the same pipeline (AUC only, no SHAP): each run's early vs late half, and L vs D on the -run-level CVs alone. The L vs D AUC means something only above them", rich_help_panel=panels.MODEL)] = True,
    n_boot: Annotated[int, typer.Option("-n-boot", help="Block-bootstrap replicates for the AUC intervals; 0 = none", rich_help_panel=panels.MODEL)] = 200,
    n_estimators: Annotated[int, typer.Option("-n-estimators", help="Trees per RandomForest / GradientBoosting", rich_help_panel=panels.MODEL)] = 300,
    optimize: Annotated[bool, typer.Option("-optimize", help="Run random hyperparameter search before the main k-fold loop; best params override -n-estimators and model defaults. Each control is searched the same way", rich_help_panel=panels.MODEL)] = False,
    n_search_iter: Annotated[int, typer.Option("-n-search-iter", help="Number of random hyperparameter configurations to evaluate when -optimize is set", rich_help_panel=panels.MODEL)] = 20,
    seed: Annotated[int, typer.Option("-seed", help="Random seed for fold splits, models, row caps and the bootstrap", rich_help_panel=panels.MODEL)] = 42,
    n_jobs: Annotated[int, typer.Option("-n-jobs", help="CPU cores, also for reading the CV files in -rows frames; -1 = all", rich_help_panel=panels.MODEL)] = -1,
    shap_device: Annotated[str, typer.Option("-shap-device", help="Where to compute tree SHAP values: 'auto' uses shap's CUDA TreeSHAP when a usable GPU is present and falls back to the multi-core CPU explainer otherwise, 'gpu' fails instead of falling back, 'cpu' forces the CPU path. Explaining dominates a fold's runtime, so this is the main speed knob; attributions agree between the two to float rounding.", rich_help_panel=panels.MODEL)] = "auto",
    svm_device: Annotated[str, typer.Option("-svm-device", help="Where to fit the SVM: 'auto' uses cuML on the GPU when available and falls back to scikit-learn otherwise, 'gpu' fails instead of falling back, 'cpu' forces scikit-learn. Only affects -models svm. The SVM path is dominated by permutation importance, which is predict-bound: ~78x faster on the GPU, rankings agreeing to Spearman 0.9998.", rich_help_panel=panels.MODEL)] = "auto",

    # ── Output ────────────────────────────────────────────────────────────
    out: Annotated[str, typer.Option("-out", help="Base name for ranking files; '_<model>_<paths>.txt' is appended, and the AUC table with the controls goes to '_<model>_<paths>_auc.txt'", rich_help_panel=panels.OUTPUT)] = "shap_ld_ranking.txt",
    plot_dir: Annotated[str, typer.Option("-plot-dir", help="Base name for root directory for plots; each model gets a subdirectory, and in -rows frames each window one below it", rich_help_panel=panels.OUTPUT)] = "ld_plots",
    top_n: Annotated[int, typer.Option("-top-n", help="Top N CVs for SHAP dependence plots", rich_help_panel=panels.OUTPUT)] = 5,
    overw: Annotated[bool, typer.Option("-O", help="Overwrite existing files", rich_help_panel=panels.OUTPUT)] = False,
):
    """L vs D enantiomer SHAP analysis: which CVs distinguish the two simulations?

    Trains a classifier to tell L (0) from D (1), either on every path's first
    crossing of each interface (-rows crossings, with λ as a feature) or on
    the frames inside order-parameter windows (-rows frames, one model per
    window), and explains it with SHAP.

    Folds are StratifiedGroupKFold over blocks of -block consecutive path
    numbers, so slow drift within a run cannot leak between train and test.

    With one run per enantiomer the classifier separates runs, not only
    enantiomers. The controls fit the same pipeline to each run's early vs
    late half and to the -run-level CVs alone, and the AUC table reports
    L vs D beside them with block-bootstrap intervals.
    """
    # ── Resolve full paths from directory + filename components ───────────
    toml_l_path   = str(Path(dir_l) / toml_l)
    data_l_path   = str(Path(dir_l) / data_l)
    cv_dir_l_path = str(Path(dir_l) / "analysis/ML_mda")
    toml_d_path   = str(Path(dir_d) / toml_d)
    data_d_path   = str(Path(dir_d) / data_d)
    cv_dir_d_path = str(Path(dir_d) / "analysis/ML_mda")

    if paths not in _PATHS_CHOICES:
        raise typer.BadParameter(f"paths={paths!r} — choose from {_PATHS_CHOICES}.")
    if rows not in ROWS_CHOICES:
        raise typer.BadParameter(f"-rows {rows!r} — choose from {ROWS_CHOICES}.")
    if rows == "frames" and (crossings_l or crossings_d):
        raise typer.BadParameter(
            "-crossings-l/-d hold first crossings only; -rows frames reads the CV files."
        )
    if rows == "crossings" and slabs:
        raise typer.BadParameter("-slabs applies to -rows frames only.")
    if block < 1:
        raise typer.BadParameter("-block must be at least 1.")
    if stride < 1:
        raise typer.BadParameter("-stride must be at least 1.")
    if svm_device not in SVM_DEVICE_CHOICES:
        raise typer.BadParameter(
            f"svm-device={svm_device!r} — choose from {SVM_DEVICE_CHOICES}."
        )
    if shap_device not in SHAP_DEVICE_CHOICES:
        raise typer.BadParameter(
            f"shap-device={shap_device!r} — choose from {SHAP_DEVICE_CHOICES}."
        )
    model_list = [m.strip() for m in models.split(",")]
    unknown = [m for m in model_list if m not in MODEL_CHOICES]
    if unknown:
        raise typer.BadParameter(
            f"Unknown model(s): {unknown}. Available: {list(MODEL_CHOICES)}"
        )

    cv_cols_list   = cv_cols.split(",")        if cv_cols        else None
    cos_cols_list  = angle_cols.split(",")     if angle_cols     else None
    _excl_shared = exclude.split(",")   if exclude   else []
    _excl_l_only = exclude_l.split(",") if exclude_l else []
    _excl_d_only = exclude_d.split(",") if exclude_d else []
    exclude_list_l = (_excl_shared + _excl_l_only) or None
    exclude_list_d = (_excl_shared + _excl_d_only) or None
    cos2_cols_list = sym_angle_cols.split(",") if sym_angle_cols else None
    rename_pairs: list[tuple[str, str]] = []
    if name_cv_cols:
        for pair in name_cv_cols.split(","):
            old, sep, new = pair.partition(":")
            if not sep:
                raise typer.BadParameter(
                    f"-name-cv-cols: each substitution must be 'old:new', got {pair!r}"
                )
            rename_pairs.append((old, new))
    run_level_list = _split_list(run_level)

    # ── Interface compatibility check (fast, no trajectory I/O) ───────────
    interfaces_l_raw = _load_interfaces_from_toml(toml_l_path)
    interfaces_d_raw = _load_interfaces_from_toml(toml_d_path)
    M_l, M_d = len(interfaces_l_raw), len(interfaces_d_raw)
    if M_l != M_d:
        if not force_interfaces:
            raise ValueError(
                f"Interface count mismatch: L has {M_l} interfaces, D has {M_d}. "
                f"Use -force-interfaces to interpolate both to {min(M_l, M_d)} common points."
            )
    if not np.isclose(interfaces_l_raw[0], interfaces_d_raw[0]) or not np.isclose(
        interfaces_l_raw[-1], interfaces_d_raw[-1]
    ):
        raise ValueError(
            f"Endpoint mismatch: L boundaries [{interfaces_l_raw[0]}, {interfaces_l_raw[-1]}] "
            f"vs D [{interfaces_d_raw[0]}, {interfaces_d_raw[-1]}]. "
            "First and last interfaces must agree."
        )
    common_grid = _compute_common_grid(interfaces_l_raw, interfaces_d_raw)
    if M_l != M_d:
        print(
            f"Interface count mismatch (L: {M_l}, D: {M_d}). "
            f"Resampled to {len(common_grid)} common points via nearest-interface matching."
        )
        print(f"  L interfaces : {interfaces_l_raw.tolist()}")
        print(f"  D interfaces : {interfaces_d_raw.tolist()}")
        print(f"  Common grid  : {common_grid.tolist()}")
    elif np.max(np.abs(interfaces_l_raw - interfaces_d_raw)) > 1e-8:
        max_diff = float(np.max(np.abs(interfaces_l_raw - interfaces_d_raw)))
        print(
            f"Interface grids differ (max Δλ = {max_diff:.4f}). "
            "Using elementwise-mean common grid so λ values are identical for L and D."
        )
        print(f"  L interfaces : {interfaces_l_raw.tolist()}")
        print(f"  D interfaces : {interfaces_d_raw.tolist()}")
        print(f"  Common grid  : {common_grid.tolist()}")
    windows = _parse_slabs(slabs, common_grid) if rows == "frames" else None

    # ── Output file check, before any heavy I/O or model training ─────────
    full_plot_dir = os.path.join(plot_dir, paths)
    Path(full_plot_dir).mkdir(parents=True, exist_ok=True)
    out_stem   = Path(out).stem
    out_suffix = Path(out).suffix

    def _outputs(model_type):
        stem = Path(out).parent / f"{out_stem}_{model_type}_{paths}"
        return f"{stem}{out_suffix}", f"{stem}_auc.txt"

    if overw is False:
        for model_type in model_list:
            for f in _outputs(model_type):
                _check_overwrite(f, overw)

    # ── Load both simulations ─────────────────────────────────────────────
    fix = dict(cos=cos_cols_list, cos2=cos2_cols_list, drop_z_ref=drop_z_ref,
               rename=rename_pairs)
    rng = np.random.default_rng(seed)
    if rows == "crossings":
        print("Loading L simulation …")
        _, pnr_l, pw_l, cv_arr_l, cv_names_l, labels_l, is_plus_l = _load_sim_data(
            toml_l_path, data_l_path, cv_dir_l_path, op_col, cv_cols_list, exclude_list_l, nskip,
            subgrid=common_grid, reweight=reweight,
            crossings=str(Path(dir_l) / crossings_l) if crossings_l else None, label="L: ",
        )
        print("Loading D simulation …")
        _, pnr_d, pw_d, cv_arr_d, cv_names_d, labels_d, is_plus_d = _load_sim_data(
            toml_d_path, data_d_path, cv_dir_d_path, op_col, cv_cols_list, exclude_list_d, nskip,
            subgrid=common_grid, reweight=reweight,
            crossings=str(Path(dir_d) / crossings_d) if crossings_d else None, label="D: ",
        )
    else:
        workers = _n_workers(n_jobs)
        frames = []
        for name, toml_p, data_p, cv_dir_p, excl in (
            ("L", toml_l_path, data_l_path, cv_dir_l_path, exclude_list_l),
            ("D", toml_d_path, data_d_path, cv_dir_d_path, exclude_list_d),
        ):
            print(f"Loading {name} frames in {len(windows)} window(s), stride {stride} …")
            # Capped straight away, so the uncapped frames of L are freed
            # before those of D are read.
            frames.append(_subsample_windows(
                _load_slab_frames(
                    toml_p, data_p, cv_dir_p, op_col, cv_cols_list, excl, nskip,
                    windows, stride=stride, reweight=reweight, paths_filter=paths,
                    workers=workers,
                ),
                windows, max_rows, rng,
            ))
        (fr_l, sel_l), (fr_d, sel_d) = frames
        cv_arr_l, cv_names_l = fr_l["X"][:, :, np.newaxis], fr_l["names"]
        cv_arr_d, cv_names_d = fr_d["X"][:, :, np.newaxis], fr_d["names"]

    # ── Corrections, one simulation at a time ─────────────────────────────
    cv_arr_l, cv_names_l = _correct(
        cv_arr_l, cv_names_l, exclude=exclude_list_l, mirror=_split_list(mirror_l),
        flip=_split_list(flip_l), phase=_split_list(phase_shift_l), **fix,
    )
    cv_arr_d, cv_names_d = _correct(
        cv_arr_d, cv_names_d, exclude=exclude_list_d, mirror=_split_list(mirror_d),
        flip=_split_list(flip_d), phase=_split_list(phase_shift_d), **fix,
    )

    # ── CV compatibility check ─────────────────────────────────────────────
    if cv_names_l != cv_names_d:
        raise ValueError(
            f"CV column mismatch between L and D (after name normalisation).\n"
            f"L: {cv_names_l}\nD: {cv_names_d}\n"
            "Use -name-cv-cols 'old:new' to normalise differing column names."
        )
    cv_names = cv_names_l

    # ── Run-level CVs: out of the main model, into their own control ──────
    run_cols = [i for i, n in enumerate(cv_names) if _matches_any(n, run_level_list)]
    main_cols = [i for i in range(len(cv_names)) if i not in set(run_cols)]
    if not main_cols:
        raise typer.BadParameter(
            f"-run-level {run_level!r} matches every CV; nothing is left for the main model."
        )
    if run_cols:
        print(f"Run-level CVs (run_level control only, not in the main model): "
              f"{', '.join(cv_names[i] for i in run_cols)}")
    elif run_level_list:
        print(f"No CV matches -run-level {run_level!r}; no run_level control.")

    # ── Build the units: one pooled dataset (crossings) or one per window ─
    units = []
    if rows == "crossings":
        X, y, w, groups, pnr_rows = _pool_ld_dataset(
            cv_arr_l, pw_l, pnr_l, labels_l, is_plus_l,
            cv_arr_d, pw_d, pnr_d, labels_d, is_plus_d,
            common_grid, paths_filter=paths, block=block,
        )
        C = len(cv_names)
        names = cv_names + ["lambda"]
        lam = X[:, -1]
        blocks = [len(np.unique(groups[y == s])) for s in (0, 1)]
        if min(blocks) < n_splits:
            raise ValueError(
                f"L and D have {blocks[0]} and {blocks[1]} blocks of -block {block} "
                f"path numbers, fewer than -n-splits {n_splits}; lower -block."
            )
        report = [("all", np.nan, np.ones(len(y), dtype=bool))]
        report += [(f"{g:g}", float(g), lam == g) for g in common_grid]
        splits = [_half_split(np.unique(pnr_rows[y == s]), block) for s in (0, 1)]
        units.append({
            "label": "all", "X": X, "sim": y, "w": w, "pnr": pnr_rows,
            "groups": groups, "report": report, "plot_dir": "",
            "main_cols": main_cols + [C], "run_cols": run_cols + [C] if run_cols else [],
        })
        print(
            f"L: {int(np.sum(is_plus_l))} plus-ensemble paths  |  "
            f"D: {int(np.sum(is_plus_d))} plus-ensemble paths  |  "
            f"{len(main_cols)} CVs + lambda  |  {len(common_grid)} interfaces  |  "
            f"paths='{paths}'  |  "
            f"{'WHAM-weighted' if reweight else 'unweighted (all paths weight 1)'}"
        )
        print(
            f"Pooled: {int(np.sum(y == 0))} L rows + {int(np.sum(y == 1))} D rows "
            f"= {len(y)} total (NaN rows dropped inside k-fold)."
        )
    else:
        X_l, X_d = cv_arr_l[:, :, 0], cv_arr_d[:, :, 0]
        splits = [_half_split(fr_l["paths"], block), _half_split(fr_d["paths"], block)]
        names = cv_names
        for (lo, hi), il, i_d in zip(windows, sel_l, sel_d):
            sim = np.r_[np.zeros(len(il)), np.ones(len(i_d))]
            pnr_rows = np.r_[fr_l["pnr"][il], fr_d["pnr"][i_d]]
            label = _slab_label(lo, hi)
            units.append({
                "label": label,
                "X": np.vstack([X_l[il], X_d[i_d]]),
                "sim": sim, "w": np.r_[fr_l["w"][il], fr_d["w"][i_d]],
                "pnr": pnr_rows, "groups": _block_groups(pnr_rows, sim, block),
                "report": [(label, 0.5 * (lo + hi), np.ones(len(sim), dtype=bool))],
                "plot_dir": f"slab_{lo:g}_{hi:g}",
                "main_cols": main_cols, "run_cols": run_cols,
            })
        print(
            f"L: {len(fr_l['paths'])} paths  |  D: {len(fr_d['paths'])} paths  |  "
            f"{len(main_cols)} CVs  |  frames, stride {stride}, at most "
            f"{max_rows or 'all'} rows per simulation and window  |  paths='{paths}'  |  "
            f"{'WHAM-weighted' if reweight else 'unweighted (all paths weight 1)'}"
        )
        for u in units:
            print(f"  window {u['label']:>14}: {int(np.sum(u['sim'] == 0))} L rows, "
                  f"{int(np.sum(u['sim'] == 1))} D rows")
    print(f"Fold groups: blocks of {block} path number(s); early/late split at path "
          f"{splits[0]:g} (L) and {splits[1]:g} (D).")

    fit_common = dict(
        n_splits=n_splits, n_estimators=n_estimators, n_jobs=n_jobs,
        shap_device=shap_device, svm_device=svm_device, random_state=seed,
        optimize=optimize, n_search_iter=n_search_iter,
    )

    # ── Run each model ─────────────────────────────────────────────────────
    for model_type in model_list:
        label = _MODEL_LABELS[model_type]
        sep = "=" * 62
        print(f"\n{sep}\n  Model: {label}\n  Paths: {paths}  |  rows: {rows}\n{sep}\n")
        model_plot_dir = Path(full_plot_dir) / model_type
        model_plot_dir.mkdir(parents=True, exist_ok=True)
        model_out, auc_out = _outputs(model_type)
        fit_kw = dict(fit_common, model_type=model_type)

        start = datetime.datetime.now()
        records, ranked = [], []
        for u in units:
            where = "" if rows == "crossings" else f"[{u['label']}] "
            main, recs = _fit_unit(
                u["X"], u["sim"], u["w"], u["pnr"], u["groups"], names,
                u["main_cols"], u["run_cols"], splits, u["report"],
                controls=controls, balance=rows == "frames", n_boot=n_boot,
                seed=seed, fit_kw=fit_kw, where=where,
            )
            records += recs
            if main is None:
                continue
            brier, ece = _explain_plots(
                main, model_plot_dir / u["plot_dir"], model_type, top_n, overw
            )
            print(f"  {where}calibration: Brier = {brier:.4f}   ECE = {ece:.4f}")
            ranked.append((u["label"], main, brier, ece))
        print(f"Done in {datetime.datetime.now() - start}.")

        _summarise(records)
        _print_summary(records)
        _write_auc_table(auc_out, records, [
            f"shap-enantiomer, model {model_type}, paths {paths}, rows {rows}, "
            f"block {block}, {'WHAM-weighted' if reweight else 'unweighted'}",
            "auc: weighted ROC AUC of the out-of-fold predictions; lo/hi: 95% "
            f"block bootstrap ({n_boot} replicates) over the fold groups",
            "classes: L_vs_D and run_level 0 = L, 1 = D; *_early_vs_late "
            f"0 = early, 1 = late half (split at path {splits[0]:g} for L, "
            f"{splits[1]:g} for D)",
            "null_max: highest control AUC of the unit; clears_nulls: L_vs_D's "
            "lower bound is above it",
        ])
        _plot_auc_controls(
            records, str(model_plot_dir / "auc_controls.png"),
            xlabel="interface λ" if rows == "crossings" else "window midpoint (order parameter)",
            title=f"{label}: L vs D beside its controls ({rows})", overw=overw,
        )

        if not ranked:
            print(f"No window had enough fold groups for L vs D; no ranking for {model_type}.")
            continue
        with open(model_out, "w") as f:
            if rows == "crossings":
                _, _, brier, ece = ranked[0]
                f.write(f"# calibration: Brier={brier:.6f} ECE={ece:.6f}\n")
                f.write("# model\tpaths\trank\tfeature\tmean_abs_shap\tmean_fold_AUC\n")
            else:
                f.write("# one model per window; calibration per window in brier/ece\n")
                f.write("# model\tpaths\tslab\trank\tfeature\tmean_abs_shap\t"
                        "mean_fold_AUC\tbrier\tece\n")
            for slab, main, brier, ece in ranked:
                _, mean_abs_shap, fold_auc, *_ = main["result"]
                fold_mean = float(np.nanmean(fold_auc))
                order = np.argsort(mean_abs_shap)[::-1]
                for rank, idx in enumerate(order, 1):
                    feat = main["names"][idx]
                    if rows == "crossings":
                        f.write(f"{model_type}\t{paths}\t{rank}\t{feat}\t"
                                f"{mean_abs_shap[idx]:.6f}\t{fold_mean:.4f}\n")
                    else:
                        f.write(f"{model_type}\t{paths}\t{slab}\t{rank}\t{feat}\t"
                                f"{mean_abs_shap[idx]:.6f}\t{fold_mean:.4f}\t"
                                f"{brier:.6f}\t{ece:.6f}\n")
        print(f"Ranking saved to {model_out}.")
