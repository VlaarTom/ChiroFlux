"""
Crossing tables: what shap-ml and shap-enantiomer read from a simulation,
prepared once.

Both SHAP commands reduce a path to its CVs at the first frame where the
order parameter reaches each interface (pathdata._extract_cv_crossings).
Reading the per-path CV files for that parses every file in full on every
run, which for one stage can be close to 100 GB of text.

The first frame with OP >= lambda is always a frame where the OP sets a new
running maximum: every frame before it is below lambda, so it beats them all.
And no earlier such "record" frame reaches lambda.  So a table of a path's
record frames holds its first crossing of EVERY lambda: the run's own
interfaces, and the common L/D grid shap-enantiomer builds.  That is a few
percent of the rows; on the PRO runs a median of 61 of 4513 frames per path
in an internal stage, and 20 of 533 in an entry stage.

`prepare-crossings` writes that table, one compressed .npz per stage.
`shap-ml -crossings` and `shap-enantiomer -crossings-l/-crossings-d` read it
instead of the CV files and get identical values.

Joining the chiral-extract cache
--------------------------------
With -cache-dir, the per-frame features chiral-extract cached for the same
stage are added at the same frames, named CX_<cache column>.  The cache has
one row per traj.txt phase point, untrimmed.  Line 3 of each CV file says how
many phase points there were and whether generate-cvs deleted the first
and/or last one, so CV-file row i is cache row i + 1 if the first was
deleted, else cache row i.  The cache must hold exactly that many rows.

A path gets NaN in every CX_ column when
  * it is not in the cache,
  * its row counts disagree, or its line 3 is in a format older than the
    frame-mapping fix (those files' rows are not aligned with anything),
  * -load-dir is given and its traj.txt no longer has the SHA-1 the cache
    entry was extracted from.
The SHAP commands drop a row with any NaN feature, so such paths drop out
whenever a CX_ column is selected; they report how much WHAM weight is left.

Each permeant donor's H-bond partner becomes 0/1 columns
CX_hb_<donor>_<class>.  Donor NH is the ring N-H, XH the second donor (the
COOH O-H of pro, the amide N-H of pro_yne); the classes are
chiral_interface_analysis.CLASS_NAMES.  All zero means no H-bond.
CX_bidentate is 1 when both donors are H-bonded to the same lipid.  The
nearest lipid's index and the bulk histograms (G, H) are left out: neither
is a feature of the permeant.

Every other CX_ column is the cached value as is; chiral_interface_analysis
defines them.  Three things follow from those definitions:
  * The contacted-lipid columns (pose_*, axis_l*, chi_l*, glyc_*, co*_n,
    ltor_*) describe the NEAREST lipid stereocentre at any distance.
    chiral-compare uses them only within -contact-cut (0.7 nm) of it; here
    they are raw, so read them together with CX_d_c2.
  * The conf_* torsions are stored with D's sign already reversed, so they
    must not get -mirror-*.  CX_cos_chi_n is D = -L by construction and
    needs it; CX_chi_l* partly inherit that sign.  CX_z is signed along lab
    z.  CX_cos_axis_n, CX_cos_chi_n and CX_co*_n are already folded onto
    each leaflet's outward normal.
  * Some columns repeat generate-cvs ones (CX_conf_r_nh_o is PRO_rHB_NH_O,
    CX_d_c2 is the smallest PRO_rMin_*_C2_*, ...).  Two copies of one
    feature split its SHAP importance, so exclude one of each pair.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import typer

from . import panels
from .pathdata import (
    _check_overwrite,
    _load_trajectory,
    _read_path_header,
    _select_cv_columns,
)

#: Bumped whenever the layout of the table changes.
TABLE_VERSION = 1
#: Prefix of every column taken from the chiral-extract cache.
CHIRAL_PREFIX = "CX_"
#: Donor labels for a permeant with two donors (both PERMEANTS have two).
DONOR_LABELS = ("NH", "XH")

_CV_FILE = re.compile(r"^(\d+)\.txt$")
#: Line 3 as write_ML_txt has written it since the frame-mapping fix.
_LINE3 = re.compile(r"^#\s*(\d+)\s+phase points mapped from traj\.txt,\s*"
                    r"deleted phase points:\s*(.*?)\s*$")


# ══════════════════════════════════════════════════════════════════════════════
# Record frames
# ══════════════════════════════════════════════════════════════════════════════

def record_frames(op):
    """
    Indices of the frames where `op` sets a new running maximum, in order.

    The first frame with op >= lam is, for every lam, the first of these
    whose op is >= lam (pathdata._first_crossing_idx).  NaN frames are never
    records, as NaN never meets a threshold there either.
    """
    op = np.asarray(op, dtype=float)
    if op.size == 0:
        return np.zeros(0, dtype=np.int64)
    v = np.where(np.isnan(op), -np.inf, op)
    before = np.maximum.accumulate(np.r_[-np.inf, v[:-1]])
    return np.flatnonzero(v > before)


def _parse_line3(line):
    """(phase points, first deleted, last deleted) from line 3 of a CV file,
    or None if it is not in the current write_ML_txt format."""
    m = _LINE3.match(line.strip())
    if m is None:
        return None
    deleted = {d.strip() for d in m.group(2).split(",")}
    if not deleted <= {"first", "last", "none"}:
        return None
    return int(m.group(1)), "first" in deleted, "last" in deleted


# ══════════════════════════════════════════════════════════════════════════════
# Building a table
# ══════════════════════════════════════════════════════════════════════════════

def _scan_cv_file(job):
    """One CV file -> its header facts and its record frames.  Runs in a
    worker, so it returns a plain dict, with `error` set instead of raising."""
    fpath, op_col, encoding = job
    fpath = Path(fpath)
    out = {"pnr": int(fpath.stem), "error": None}
    try:
        with fpath.open(encoding=encoding) as fh:
            head = [fh.readline() for _ in range(4)]
        reactive, plus = _read_path_header(fpath, encoding)
        names = head[3].split()
        if op_col not in names:
            raise ValueError(f"no {op_col!r} column")
        data = _load_trajectory(fpath, encoding)
        if data.shape[1] != len(names):
            raise ValueError(f"{data.shape[1]} data columns under {len(names)} names")
        k = names.index(op_col)
        rec = record_frames(data[:, k])
        align = _parse_line3(head[2])
        if align is None:
            problem = "format"
        elif align[0] - align[1] - align[2] != len(data):
            align, problem = None, "rows"
        else:
            problem = None
        out.update(reactive=reactive, plus=plus, n_rows=len(data),
                   names=[n for n in names if n != op_col],
                   op=data[rec, k], frame=rec, X=np.delete(data[rec], k, axis=1),
                   align=align, align_problem=problem)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _index_cache(cache_dir):
    """
    Where each path's entry sits in a chiral-extract cache folder.

    Returns (where {key: (chunk file, position, signature)}, cache columns
    in first-seen order, permeant, {version: number of chunks}).  Any cache
    version is read, since each chunk names its own columns; a path in two
    chunks is taken from the newer version.
    """
    from .chiral_interface_analysis import CHUNK_SUFFIX

    files = sorted(glob.glob(os.path.join(cache_dir, f"*{CHUNK_SUFFIX}")))
    if not files:
        raise FileNotFoundError(f"no *{CHUNK_SUFFIX} files in {cache_dir}")
    where, best, columns, permeants, versions = {}, {}, [], set(), {}
    clashes = 0
    for f in files:
        try:
            with np.load(f) as z:
                version = int(z["version"])
                permeants.add(str(z["permeant"]))
                cols = z["columns"].tolist()
                keys = z["keys"].tolist()
                sigs = z["signatures"].tolist()
        except Exception as exc:
            warnings.warn(f"skipped unreadable cache chunk {f}: {exc}", stacklevel=2)
            continue
        versions[version] = versions.get(version, 0) + 1
        columns += [c for c in cols if c not in columns]
        for pos, (key, sig) in enumerate(zip(keys, sigs)):
            if key in where:
                if version > best[key]:
                    where[key], best[key] = (f, pos, sig), version
                elif version == best[key] and sig != where[key][2]:
                    clashes += 1
                continue
            where[key], best[key] = (f, pos, sig), version
    if len(permeants) > 1:
        raise ValueError(f"{cache_dir} mixes caches of {sorted(permeants)}")
    if clashes:
        warnings.warn(f"{clashes} path(s) are cached twice in {cache_dir} from different "
                      "traj.txt files; the first chunk's entry is used", stacklevel=2)
    return where, columns, next(iter(permeants)), versions


def _donor_labels(n_donors):
    return DONOR_LABELS if n_donors == len(DONOR_LABELS) else tuple(
        f"d{k + 1}" for k in range(n_donors))


def _hbond_columns(n_donors):
    from .chiral_interface_analysis import CLASS_NAMES

    names = [f"{CHIRAL_PREFIX}hb_{d}_{c}" for d in _donor_labels(n_donors) for c in CLASS_NAMES]
    if n_donors >= 2:
        names.append(f"{CHIRAL_PREFIX}bidentate")
    return names


def _hbond_features(I, n_donors):
    """(n_frames, len(_hbond_columns)) 0/1 from the cache's integer rows
    [nearest lipid, class_1, lipid_1, class_2, lipid_2, ...]."""
    from .chiral_interface_analysis import CLASS_NAMES, WATER_CLASS

    n_cls = len(CLASS_NAMES)
    out = np.zeros((len(I), len(_hbond_columns(n_donors))))
    for k in range(n_donors):
        cls = I[:, 1 + 2 * k]
        for c in range(n_cls):
            out[:, k * n_cls + c] = cls == c
    if n_donors >= 2:
        c0, r0, c1, r1 = (I[:, j] for j in (1, 2, 3, 4))
        on_lipid = (c0 >= 0) & (c0 != WATER_CLASS) & (c1 >= 0) & (c1 != WATER_CLASS)
        out[:, -1] = on_lipid & (r0 == r1)
    return out


def _traj_signature(load_dir, key):
    """SHA-1 of load_dir/<key>/traj.txt (what chiral-extract keys a path by),
    or None if there is no such file."""
    path = os.path.join(load_dir, str(key), "traj.txt")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def _n_donors(permeant):
    from .chiral_interface_analysis import PERMEANTS

    return len(PERMEANTS[permeant].donors) if permeant in PERMEANTS else 0


def _chiral_names(index):
    """CX_ column names of a cache index (see _index_cache)."""
    _, columns, permeant, _ = index
    n_donors = _n_donors(permeant)
    return ([CHIRAL_PREFIX + c for c in columns]
            + (_hbond_columns(n_donors) if n_donors else []))


def _join_cache(paths, X, starts, col, index, load_dir):
    """Fill the CX_ columns of X from the cache, path by path, chunk by
    chunk.  Returns (chiral_ok per path, {reason: count})."""
    where, _, permeant, _ = index
    n_donors = _n_donors(permeant)
    hb_cols = [col[n] for n in _hbond_columns(n_donors)] if n_donors else []
    ok = np.zeros(len(paths), dtype=bool)
    why = dict.fromkeys(("not in cache", "line 3 older format", "line 3 row count",
                         "cache row count", "stale traj.txt", "traj.txt not found"), 0)

    by_chunk = {}
    for j, r in enumerate(paths):
        entry = where.get(str(r["pnr"]))
        if entry is None:
            why["not in cache"] += 1
        elif r["align"] is None:
            why["line 3 older format" if r["align_problem"] == "format"
                else "line 3 row count"] += 1
        else:
            by_chunk.setdefault(entry[0], []).append((j, entry[1], entry[2]))

    for f in sorted(by_chunk):
        with np.load(f) as z:
            c_starts = z["starts"]
            cidx = [col[CHIRAL_PREFIX + c] for c in z["columns"].tolist()]
            F, I = z["F"], z["I"]
        if hb_cols and I.shape[1] != 1 + 2 * n_donors:
            raise ValueError(f"{f}: {I.shape[1]} integer columns, expected "
                             f"{1 + 2 * n_donors} for {permeant}")
        for j, pos, sig in by_chunk[f]:
            r = paths[j]
            n_op, first, _ = r["align"]
            a, b = int(c_starts[pos]), int(c_starts[pos + 1])
            if b - a != n_op:
                why["cache row count"] += 1
                continue
            if load_dir is not None:
                have = _traj_signature(load_dir, r["pnr"])
                if have is None:
                    why["traj.txt not found"] += 1     # kept: nothing contradicts it
                elif have != sig:
                    why["stale traj.txt"] += 1
                    continue
            rows = a + int(first) + r["frame"]
            s, e = starts[j], starts[j + 1]
            X[s:e, cidx] = F[rows]
            if hb_cols:
                X[s:e, hb_cols] = _hbond_features(I[rows], n_donors)
            ok[j] = True
        del F, I
    return ok, why


def build_crossing_table(cv_dir, out, op_col="OP_Lamb", cache_dir=None, load_dir=None,
                         workers=8, encoding="utf-8", overwrite=False):
    """
    Write the crossing table of the CV files in `cv_dir` (one <path>.txt per
    path, as generate-cvs writes them) to `out`, joining the chiral-extract
    cache in `cache_dir` if given.  Returns a summary dict.
    """
    out = str(out) if str(out).endswith(".npz") else f"{out}.npz"
    _check_overwrite(out, overwrite)
    cv_dir = Path(cv_dir)
    files = sorted((p for p in cv_dir.iterdir() if _CV_FILE.match(p.name)),
                   key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no <path number>.txt files in {cv_dir}")
    print(f"  reading {len(files)} CV files in {cv_dir} with {workers} worker(s) ...")
    jobs = [(str(p), op_col, encoding) for p in files]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_scan_cv_file, jobs, chunksize=8))
    else:
        results = [_scan_cv_file(j) for j in jobs]

    failed = [r for r in results if r["error"]]
    paths = [r for r in results if not r["error"]]
    for r in failed[:10]:
        print(f"    [!] {r['pnr']}.txt: {r['error']}")
    if not paths:
        raise ValueError(f"none of the CV files in {cv_dir} could be read")

    # Columns: every name of any file, in first-seen order.  Files written
    # before a column existed get NaN in it (by name, not by position).
    names = []
    for r in paths:
        names += [n for n in r["names"] if n not in names]
    short = sum(len(r["names"]) < len(names) for r in paths)

    index, chiral_names = None, []
    if cache_dir is not None:
        index = _index_cache(cache_dir)
        chiral_names = _chiral_names(index)
        clash = sorted(set(names) & set(chiral_names))
        if clash:
            raise ValueError(f"CV files already have columns named {clash}")
    all_names = names + chiral_names
    col = {n: i for i, n in enumerate(all_names)}

    counts = np.array([len(r["frame"]) for r in paths])
    starts = np.r_[0, np.cumsum(counts)].astype(np.int64)
    X = np.full((int(starts[-1]), len(all_names)), np.nan)
    for j, r in enumerate(paths):
        X[starts[j]:starts[j + 1], [col[n] for n in r["names"]]] = r["X"]
        r["X"] = None                                    # free as we go

    chiral_ok = np.zeros(len(paths), dtype=bool)
    summary = {"files": len(files), "failed": len(failed), "paths": len(paths),
               "rows": int(starts[-1]), "rows_in_files": int(sum(r["n_rows"] for r in paths)),
               "files_missing_columns": short, "out": out}
    permeant = ""
    if index is not None:
        chiral_ok, why = _join_cache(paths, X, starts, col, index, load_dir)
        permeant = index[2]
        summary.update(chiral_joined=int(chiral_ok.sum()), chiral_skipped=why,
                       permeant=permeant, cache_versions=index[3])

    is_chiral = set(chiral_names)
    np.savez_compressed(
        out[:-len(".npz")] + ".tmp.npz",
        version=TABLE_VERSION, op_col=op_col, names=np.array(all_names),
        chiral=np.array([n in is_chiral for n in all_names], dtype=bool),
        pnr=np.array([r["pnr"] for r in paths], dtype=np.int64),
        labels=np.array([float(r["reactive"]) for r in paths]),
        is_plus=np.array([r["plus"] for r in paths], dtype=bool),
        chiral_ok=chiral_ok, starts=starts,
        op=np.concatenate([r["op"] for r in paths]),
        frame=np.concatenate([r["frame"] for r in paths]).astype(np.int64),
        X=X, cv_dir=str(cv_dir.resolve()),
        cache_dir="" if cache_dir is None else str(Path(cache_dir).resolve()),
        permeant=permeant)
    os.replace(out[:-len(".npz")] + ".tmp.npz", out)

    _print_summary(summary, X, all_names, op_col, paths, starts, chiral_ok)
    return summary


def _print_summary(s, X, names, op_col, paths, starts, chiral_ok):
    print(f"  {s['paths']} paths read, {s['failed']} failed; kept {s['rows']} of "
          f"{s['rows_in_files']} rows ({100 * s['rows'] / max(s['rows_in_files'], 1):.1f}%), "
          f"{len(names)} columns")
    if s["files_missing_columns"]:
        print(f"  [!] {s['files_missing_columns']} file(s) lack some of the columns; "
              "those are NaN for them")
    if "chiral_joined" in s:
        vers = ", ".join(f"v{v} x{n}" for v, n in sorted(s["cache_versions"].items()))
        print(f"  chiral-extract cache ({s['permeant']}; chunks {vers}): joined "
              f"{s['chiral_joined']} of {s['paths']} paths")
        for reason, n in s["chiral_skipped"].items():
            if n:
                kept = " (kept)" if reason == "traj.txt not found" else ""
                print(f"    {reason}: {n}{kept}")
        z = f"{CHIRAL_PREFIX}z"
        if z in names and chiral_ok.any():
            rows = np.concatenate([np.arange(starts[j], starts[j + 1])
                                   for j in np.flatnonzero(chiral_ok)])
            op = np.concatenate([paths[j]["op"] for j in np.flatnonzero(chiral_ok)])
            zv = X[rows, names.index(z)]
            good = np.isfinite(zv) & np.isfinite(op)
            if good.sum() > 2:
                r = np.corrcoef(zv[good], op[good])[0, 1]
                print(f"    check: r({z}, {op_col}) = {r:+.3f} over the joined frames "
                      "(|r| near 1; negative for a run that entered from +z)")
    print(f"  wrote {s['out']}")


# ══════════════════════════════════════════════════════════════════════════════
# Reading a table
# ══════════════════════════════════════════════════════════════════════════════

def load_crossings(table, pnr_expected, subgrid, op_col, cv_cols=None, exclude=None):
    """
    The crossing-table counterpart of pathdata._extract_cv_crossings plus
    _extract_path_metadata, with the same column selection.

    Returns
    -------
    cv_array : (N_paths, N_cvs, N_sub) float64, NaN where not reached.
    cv_names : list of the selected column names.
    labels   : (N_paths,) 1.0 reactive, 0.0 not, NaN where the path is missing.
    is_plus  : (N_paths,) bool, False where the path is missing.
    info     : {"chiral_ok": (N_paths,) bool, "chiral_selected": bool,
                "table": str}, for report_chiral_coverage.
    """
    with np.load(table) as z:
        d = {k: z[k] for k in z.files}
    if int(d["version"]) != TABLE_VERSION:
        raise ValueError(f"{table} is crossing-table version {int(d['version'])}; "
                         f"this chiroflux reads version {TABLE_VERSION}. Rerun prepare-crossings.")
    if str(d["op_col"]) != op_col:
        raise ValueError(f"{table} was built on {str(d['op_col'])!r}, not {op_col!r}; "
                         "rerun prepare-crossings with that -op-col.")
    names = d["names"].tolist()
    cv_names = _select_cv_columns([op_col] + names, op_col, cv_cols, exclude)
    at = {n: i for i, n in enumerate(names)}
    sel = np.array([at[n] for n in cv_names], dtype=int)

    grid = np.asarray(subgrid, dtype=float)
    pnr_expected = np.asarray(pnr_expected)
    N, C, M = len(pnr_expected), len(sel), len(grid)
    cv_array = np.full((N, C, M), np.nan)
    labels = np.full(N, np.nan)
    is_plus = np.zeros(N, dtype=bool)
    chiral_ok = np.zeros(N, dtype=bool)

    row = {int(p): j for j, p in enumerate(d["pnr"])}
    op, starts, Xs = d["op"], d["starts"], d["X"][:, sel]
    missing = 0
    for i, p in enumerate(pnr_expected):
        j = row.get(int(p))
        if j is None:
            missing += 1
            continue
        a, b = int(starts[j]), int(starts[j + 1])
        k = np.searchsorted(op[a:b], grid, side="left")
        hit = k < b - a
        cv_array[i][:, hit] = Xs[a + k[hit]].T
        labels[i] = d["labels"][j]
        is_plus[i] = d["is_plus"][j]
        chiral_ok[i] = d["chiral_ok"][j]
    if missing:
        warnings.warn(f"{missing}/{N} paths are not in {table}. "
                      "Corresponding rows are all-NaN.", stacklevel=2)
    info = {"chiral_ok": chiral_ok, "table": str(table),
            "chiral_selected": bool(C and d["chiral"][sel].any())}
    return cv_array, cv_names, labels, is_plus, info


def report_chiral_coverage(info, weights, is_plus, label=""):
    """Print how much of the plus ensemble keeps its CX_ columns.  Rows
    without them have NaN features, which the SHAP commands drop."""
    if not info["chiral_selected"]:
        return
    plus = is_plus & np.isfinite(weights)
    ok = plus & info["chiral_ok"]
    total = float(np.sum(weights[plus]))
    share = 100.0 * float(np.sum(weights[ok])) / total if total > 0 else float("nan")
    print(f"  {label}chiral-extract (CX_) columns: {int(ok.sum())} of {int(plus.sum())} "
          f"plus paths, {share:.1f}% of their WHAM weight; the rest are dropped.")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def prepare_crossings(
    # ── Input data ────────────────────────────────────────────────────────
    cv_dir: Annotated[str, typer.Option("-cv-dir", help="Folder of per-path CV files (<path number>.txt) written by generate-cvs", rich_help_panel=panels.INPUT)] = "ML",
    op_col: Annotated[str, typer.Option("-op-col", help="Order-parameter column; the SHAP commands must use the same", rich_help_panel=panels.INPUT)] = "OP_Lamb",
    cache_dir: Annotated[Optional[str], typer.Option("-cache-dir", help="chiral-extract cache folder of the SAME stage; its features are added as CX_ columns. Any cache version is read", rich_help_panel=panels.INPUT)] = None,
    load_dir: Annotated[Optional[str], typer.Option("-load-dir", help="The stage's load/ folder. With -cache-dir, a path whose traj.txt no longer matches its cache entry gets no CX_ values", rich_help_panel=panels.INPUT)] = None,

    # ── Model and training (parallelism) ──────────────────────────────────
    workers: Annotated[int, typer.Option("-workers", help="Processes reading the CV files", rich_help_panel=panels.MODEL)] = 8,

    # ── Output ────────────────────────────────────────────────────────────
    out: Annotated[str, typer.Option("-out", help="Table to write (.npz); pass it to shap-ml -crossings or shap-enantiomer -crossings-l/-d", rich_help_panel=panels.OUTPUT)] = "crossings.npz",
    overw: Annotated[bool, typer.Option("-O", help="Overwrite an existing table", rich_help_panel=panels.OUTPUT)] = False,
):
    """Prepare a stage's crossing table for the SHAP commands.

    Keeps, of every path's CV file, only the frames where the order parameter
    sets a new maximum. Those include the first crossing of any interface, so
    shap-ml and shap-enantiomer get the same values as from the CV files,
    for any interface grid, without parsing the files again. With -cache-dir
    the chiral-extract features of the same frames are added as CX_ columns.
    """
    if load_dir is not None and cache_dir is None:
        raise typer.BadParameter("-load-dir only checks a -cache-dir; give both.")
    try:
        build_crossing_table(cv_dir, out, op_col=op_col, cache_dir=cache_dir,
                             load_dir=load_dir, workers=workers, overwrite=overw)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc))
