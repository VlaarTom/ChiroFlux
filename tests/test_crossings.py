"""prepare-crossings and the SHAP commands' -crossings options.

A crossing table must give the SHAP commands exactly what the CV files give
them, for any interface grid, and the chiral-extract cache must land on the
same frames as the CV-file rows it is joined to.
"""

import hashlib
import warnings

import numpy as np
import pytest

from chiroflux import chiral_interface_analysis as cia
from chiroflux.crossings import (
    CHIRAL_PREFIX,
    build_crossing_table,
    load_crossings,
    record_frames,
    report_chiral_coverage,
)
from chiroflux.pathdata import (
    _extract_cv_crossings,
    _extract_path_metadata,
    _first_crossing_idx,
)

NAMES = ["OP_Lamb", "A", "B", "C"]


def _cv_file(folder, pnr, op, *, reactive=True, plus=True, deleted=("first",),
             names=NAMES, line3=None):
    """A CV file as write_ML_txt writes it; returns the data as read back."""
    rng = np.random.default_rng(pnr)
    data = np.column_stack([op] + [rng.normal(size=len(op)) for _ in names[1:]])
    if line3 is None:
        line3 = (f"# {len(op) + len(deleted)} phase points mapped from traj.txt, "
                 f"deleted phase points: {', '.join(deleted) if deleted else 'none'}")
    with open(folder / f"{pnr}.txt", "w") as fh:
        fh.write(f"# {'reactive' if reactive else 'non-reactive'}\n")
        fh.write(f"# {'plus' if plus else 'minus'} ensemble\n{line3}\n")
        fh.write(" ".join(names) + "\n")
        for row in data:
            fh.write(" ".join(f"{v:.5f}" for v in row) + "\n")
    return np.loadtxt(folder / f"{pnr}.txt", skiprows=4, ndmin=2)


def _walk(rng, n):
    return -1.0 + np.cumsum(rng.normal(0.0, 0.3, size=n))


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


# ── Record frames ─────────────────────────────────────────────────────────────

def test_record_frames_hold_every_first_crossing():
    rng = np.random.default_rng(1)
    for _ in range(300):
        op = np.round(np.cumsum(rng.normal(size=rng.integers(1, 60))), 1)   # ties
        op[rng.random(len(op)) < 0.05] = np.nan
        rec = record_frames(op)
        assert np.all(np.diff(op[rec]) > 0)
        for lam in np.r_[np.linspace(-6, 6, 49), op[np.isfinite(op)]]:
            k = np.searchsorted(op[rec], lam, side="left")
            assert (rec[k] if k < len(rec) else None) == _first_crossing_idx(op, lam)


def test_record_frames_of_nothing():
    assert record_frames([]).size == 0
    assert record_frames([np.nan, np.nan]).size == 0


# ── The table against the CV files ────────────────────────────────────────────

@pytest.fixture
def cv_folder(tmp_path):
    ml = tmp_path / "ML"
    ml.mkdir()
    rng = np.random.default_rng(7)
    for pnr in range(1, 15):
        _cv_file(ml, pnr, _walk(rng, int(rng.integers(1, 90))),
                 reactive=pnr % 3 == 0, plus=pnr % 5 != 0,
                 deleted=(("first",), ("first", "last"), ("last",), ())[pnr % 4])
    return ml


def test_table_reproduces_the_cv_files(cv_folder, tmp_path):
    table = tmp_path / "crossings.npz"
    summary = build_crossing_table(cv_folder, table, workers=1)
    assert summary["paths"] == 14 and summary["failed"] == 0
    assert summary["rows"] < summary["rows_in_files"]

    pnr = np.array([3, 1, 2, 99, 7, 14, 10])            # unordered, 99 missing
    grids = (np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 3.0]), np.array([-0.75, 0.25, 0.4]))
    selections = ((None, None), (["C", "A"], None), (None, ["B"]))
    for grid in grids:
        for cv_cols, exclude in selections:
            want, names_w, _ = _quiet(_extract_cv_crossings, cv_folder, pnr, grid,
                                      "OP_Lamb", cv_cols, exclude=exclude)
            labels_w, plus_w = _quiet(_extract_path_metadata, cv_folder, pnr)
            got, names_g, labels_g, plus_g, info = _quiet(
                load_crossings, table, pnr, grid, "OP_Lamb", cv_cols, exclude)
            assert names_g == names_w
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(labels_g, labels_w)
            np.testing.assert_array_equal(plus_g, plus_w)
            assert not info["chiral_selected"]


def test_workers_do_not_change_the_table(cv_folder, tmp_path):
    build_crossing_table(cv_folder, tmp_path / "one.npz", workers=1)
    build_crossing_table(cv_folder, tmp_path / "two.npz", workers=2)
    with np.load(tmp_path / "one.npz") as a, np.load(tmp_path / "two.npz") as b:
        for key in ("pnr", "labels", "is_plus", "starts", "op", "frame", "X", "names"):
            np.testing.assert_array_equal(a[key], b[key])


def test_table_refuses_another_order_parameter(cv_folder, tmp_path):
    table = tmp_path / "crossings.npz"
    build_crossing_table(cv_folder, table, workers=1)
    with pytest.raises(ValueError, match="OP_Lamb"):
        load_crossings(table, np.array([1]), np.array([0.0]), "A")


def test_existing_table_is_not_overwritten_without_O(cv_folder, tmp_path):
    table = tmp_path / "crossings.npz"
    build_crossing_table(cv_folder, table, workers=1)
    with pytest.raises(ValueError, match="already exists"):
        build_crossing_table(cv_folder, table, workers=1)
    build_crossing_table(cv_folder, table, workers=1, overwrite=True)


def test_older_files_get_nan_in_the_columns_they_lack(tmp_path):
    ml = tmp_path / "ML"
    ml.mkdir()
    op = np.linspace(-1.0, 2.0, 20)
    _cv_file(ml, 1, op, names=["OP_Lamb", "A", "B"])           # before C existed
    data = _cv_file(ml, 2, op)
    summary = build_crossing_table(ml, tmp_path / "t.npz", workers=1)
    assert summary["files_missing_columns"] == 1
    got, names, *_ = load_crossings(tmp_path / "t.npz", np.array([1, 2]),
                                    np.array([0.0, 1.0]), "OP_Lamb")
    assert names == ["A", "B", "C"]
    assert np.isnan(got[0, 2]).all() and np.isfinite(got[0, :2]).all()
    k = _first_crossing_idx(op, 1.0)
    np.testing.assert_array_equal(got[1, :, 1], data[k, 1:])


# ── Joining the chiral-extract cache ─────────────────────────────────────────

def _cache_entry(n_rows, pnr):
    """F: column 'z' = cache row, 'cos_axis_n' = path number; I cycles through
    every partner class, with both donors on one lipid now and then."""
    i = np.arange(n_rows)
    F = np.full((n_rows, len(cia.FLOAT_COLS)), 0.5, dtype=np.float32)
    F[:, cia.FLOAT_COLS.index("z")] = i
    F[:, cia.FLOAT_COLS.index("cos_axis_n")] = pnr
    I = np.zeros((n_rows, 5), dtype=np.int32)
    I[:, 1] = i % 8 - 1
    I[:, 2] = 10
    I[:, 3] = (i // 2) % 8 - 1
    I[:, 4] = np.where(i % 3 == 0, 11, 10)
    return {"F": F, "I": I,
            "G": np.zeros((n_rows, 2, cia.N_GLYC_BINS), dtype=np.uint16),
            "H": np.zeros((n_rows, len(cia.LIPID_TORSIONS), cia.N_TORS_BINS), dtype=np.uint8),
            "dt": 0.2, "stereo": {}}


@pytest.fixture
def stage(tmp_path):
    """Six paths, one per way a join can go, plus their cache and load/."""
    ml, cache, load = tmp_path / "ML", tmp_path / "cache", tmp_path / "load"
    for d in (ml, cache, load):
        d.mkdir()
    rng = np.random.default_rng(3)
    deleted = {1: ("first",), 2: ("first", "last"), 3: (), 4: ("last",),
               5: ("first",), 6: ("first",)}
    data, entries = {}, {}
    for pnr, dele in deleted.items():
        line3 = ("# 40 phase points randomly removed: 1" if pnr == 6 else None)
        data[pnr] = _cv_file(ml, pnr, _walk(rng, 40), deleted=dele, line3=line3)
        n_op = 40 + len(dele)
        traj = f"traj of path {pnr}\n".encode()
        (load / str(pnr)).mkdir()
        if pnr != 3:                                   # 3: traj.txt is gone
            (load / str(pnr) / "traj.txt").write_bytes(traj)
        sig = hashlib.sha1(b"another traj" if pnr == 2 else traj).hexdigest()
        if pnr == 5:
            continue                                   # 5: not in the cache
        rows = n_op + 1 if pnr == 4 else n_op          # 4: cache has a row too many
        entries[str(pnr)] = (sig, _cache_entry(rows, pnr))
    cia._write_chunk(str(cache / f"stage_0000000-0000499{cia.CHUNK_SUFFIX}"), entries, "pro")
    return tmp_path, data, deleted


def test_cache_joins_at_the_cv_file_frames(stage):
    root, data, deleted = stage
    table = root / "t.npz"
    s = build_crossing_table(root / "ML", table, cache_dir=root / "cache",
                             load_dir=root / "load", workers=1)
    assert s["chiral_joined"] == 2                     # paths 1 and 3
    assert {k: v for k, v in s["chiral_skipped"].items() if v} == {
        "not in cache": 1, "line 3 older format": 1, "cache row count": 1,
        "stale traj.txt": 1, "traj.txt not found": 1}

    grid = np.array([-1.0, -0.5, 0.0, 0.5])
    pnr = np.array(sorted(deleted))
    got, names, _, _, info = load_crossings(table, pnr, grid, "OP_Lamb")
    assert info["chiral_selected"]
    np.testing.assert_array_equal(info["chiral_ok"], [True, False, True, False, False, False])
    z, axis = names.index(f"{CHIRAL_PREFIX}z"), names.index(f"{CHIRAL_PREFIX}cos_axis_n")
    nh = {c: names.index(f"{CHIRAL_PREFIX}hb_NH_{c}") for c in cia.CLASS_NAMES}
    xh = {c: names.index(f"{CHIRAL_PREFIX}hb_XH_{c}") for c in cia.CLASS_NAMES}
    bid = names.index(f"{CHIRAL_PREFIX}bidentate")
    for row, p in enumerate(pnr):
        for m, lam in enumerate(grid):
            k = _first_crossing_idx(data[p][:, 0], lam)
            if k is None:
                assert np.isnan(got[row, :, m]).all()
                continue
            np.testing.assert_array_equal(got[row, :3, m], data[p][k, 1:])
            if not info["chiral_ok"][row]:
                assert np.isnan(got[row, 3:, m]).all()
                continue
            i = k + ("first" in deleted[p])            # the cache row
            assert got[row, z, m] == i and got[row, axis, m] == p
            c0, c1 = i % 8 - 1, (i // 2) % 8 - 1
            for c, name in enumerate(cia.CLASS_NAMES):
                assert got[row, nh[name], m] == (c0 == c)
                assert got[row, xh[name], m] == (c1 == c)
            lipid = 0 <= c0 < cia.WATER_CLASS and 0 <= c1 < cia.WATER_CLASS
            assert got[row, bid, m] == (lipid and i % 3 != 0)

    _, names_x, _, _, info_x = load_crossings(table, pnr, grid, "OP_Lamb",
                                              exclude=[CHIRAL_PREFIX])
    assert names_x == ["A", "B", "C"] and not info_x["chiral_selected"]


def test_without_load_dir_a_stale_traj_is_not_noticed(stage):
    root, _, _ = stage
    s = build_crossing_table(root / "ML", root / "t.npz", cache_dir=root / "cache", workers=1)
    assert s["chiral_joined"] == 3                     # 1, 2 and 3
    assert s["chiral_skipped"]["stale traj.txt"] == 0


def test_an_older_cache_version_brings_its_own_columns(tmp_path):
    ml, cache = tmp_path / "ML", tmp_path / "cache"
    ml.mkdir()
    cache.mkdir()
    _cv_file(ml, 1, np.linspace(-1.0, 1.0, 10))
    cols = cia.FLOAT_COLS[:18]                          # what version 4 stored
    F = np.tile(np.arange(11, dtype=np.float32)[:, None], (1, len(cols)))
    np.savez_compressed(
        cache / f"stage_0000000-0000499{cia.CHUNK_SUFFIX}", version=4, permeant="pro",
        columns=np.array(cols), keys=np.array(["1"]), signatures=np.array(["x"]),
        starts=np.array([0, 11]), dt=np.array([0.2]), F=F,
        I=np.full((11, 5), -1, dtype=np.int32),
        G=np.zeros((11, 2, cia.N_GLYC_BINS), dtype=np.uint16))
    s = build_crossing_table(ml, tmp_path / "t.npz", cache_dir=cache, workers=1)
    assert s["chiral_joined"] == 1 and s["cache_versions"] == {4: 1}
    _, names, *_ = load_crossings(tmp_path / "t.npz", np.array([1]), np.array([0.0]), "OP_Lamb")
    chiral = [n for n in names if n.startswith(CHIRAL_PREFIX)]
    assert chiral[:len(cols)] == [CHIRAL_PREFIX + c for c in cols]
    assert len(chiral) == len(cols) + 2 * len(cia.CLASS_NAMES) + 1   # + H-bond flags
    assert f"{CHIRAL_PREFIX}conf_chi1" not in names


def test_coverage_report_counts_plus_weight(capsys):
    info = {"chiral_selected": True, "chiral_ok": np.array([True, False, True, True])}
    report_chiral_coverage(info, np.array([1.0, 1.0, 2.0, 5.0]),
                           np.array([True, True, True, False]), label="L: ")
    out = capsys.readouterr().out
    assert "L: " in out and "2 of 3 plus paths, 75.0%" in out
    report_chiral_coverage({**info, "chiral_selected": False}, np.ones(4), np.ones(4, bool))
    assert capsys.readouterr().out == ""


# ── Through shap-enantiomer's loader ─────────────────────────────────────────

def test_shap_enantiomer_loader_gives_the_same_data(cv_folder, tmp_path):
    pytest.importorskip("shap")
    from chiroflux.shap_analysis_ld import _load_sim_data

    interfaces = [-1.0, -0.5, 0.0, 0.5, 1.0]
    M = len(interfaces)
    (tmp_path / "infretis.toml").write_text(
        f"[simulation]\ninterfaces = {interfaces}\n")
    rng = np.random.default_rng(5)
    rows = []
    for pnr in range(1, 15):
        f = rng.random(M - 1).round(3) + 0.1
        w = rng.random(M - 1).round(3) + 0.1
        maxop = float(rng.uniform(-1.0, 1.5))
        rows.append(" ".join([str(pnr), "50", f"{maxop:.3f}", "----"]
                             + [f"{v}" for v in f] + ["----"] + [f"{v}" for v in w]))
    (tmp_path / "infretis_data.txt").write_text("\n".join(rows) + "\n")
    table = tmp_path / "crossings.npz"
    build_crossing_table(cv_folder, table, workers=1)

    args = (str(tmp_path / "infretis.toml"), str(tmp_path / "infretis_data.txt"),
            str(cv_folder), "OP_Lamb", None, ["B"], 0)
    grid = np.array([-0.9, -0.2, 0.3, 0.8])
    want = _quiet(_load_sim_data, *args, subgrid=grid)
    got = _quiet(_load_sim_data, *args, subgrid=grid, crossings=str(table))
    for a, b in zip(want, got):
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b
