"""shap-enantiomer: block folds, the controls, and the frames mode.

The synthetic L and D runs below carry three planted signals:

  perm   a permeant CV, shifted in D: a real L/D difference
  drift  a CV that drifts with the path number in L only: early vs late
  BoxXY  a box size that differs between the runs: a run-level difference

so each control has something to find (or, for D's halves, nothing).
"""

import numpy as np
import pytest
import typer

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

INTERFACES = [0.0, 1.0, 2.0]
N_FRAMES = 40
#: Where shap-enantiomer reads each run's CV files.
CV_SUBDIR = ("analysis", "ML_mda")


def _write_sim(root, n_paths=60, shift=0.0, drift=0.0, box=6.8, seed=0):
    """infretis.toml, infretis_data.txt and analysis/ML_mda/<pnr>.txt for one run."""
    rng = np.random.default_rng(seed)
    ml = root.joinpath(*CV_SUBDIR)
    ml.mkdir(parents=True)
    (root / "infretis.toml").write_text(f"[simulation]\ninterfaces = {INTERFACES}\n")
    rows = []
    for k in range(n_paths):
        pnr = 100 + k
        maxop = rng.uniform(1.1, 2.5)
        # unequal ensemble weights, so the WHAM weights are not uniform
        rows.append(f"{pnr} 10 {maxop:.3f} ---- 1.0 1.0 ---- "
                    f"{rng.uniform(0.5, 2.0):.3f} {rng.uniform(0.5, 2.0):.3f}")
        op = np.linspace(-0.2, maxop, N_FRAMES)
        perm = rng.normal(size=N_FRAMES) + shift
        dr = rng.normal(size=N_FRAMES) + drift * k / n_paths
        bx = box + 0.01 * rng.normal(size=N_FRAMES)
        lines = [
            "# reactive" if maxop > 2.0 else "# non-reactive",
            "# plus ensemble",
            f"# {N_FRAMES} phase points mapped from traj.txt, deleted phase points: none",
            "OP_Lamb perm drift BoxXY z_Memb",
        ]
        lines += [f"{o:.4f} {a:.4f} {b:.4f} {c:.4f} 0.0"
                  for o, a, b, c in zip(op, perm, dr, bx)]
        (ml / f"{pnr}.txt").write_text("\n".join(lines) + "\n")
    (root / "infretis_data.txt").write_text("\n".join(rows) + "\n")
    return root


@pytest.fixture
def runs(tmp_path):
    dir_l = _write_sim(tmp_path / "L", drift=8.0, seed=1)
    dir_d = _write_sim(tmp_path / "D", shift=1.5, box=6.9, seed=2)
    return dir_l, dir_d


def _args(tmp_path, dir_l, dir_d, **kw):
    args = dict(
        dir_l=str(dir_l), dir_d=str(dir_d), nskip=0, n_splits=2, block=10,
        models="logreg", n_boot=50, n_jobs=1, shap_device="cpu", seed=0,
        out=str(tmp_path / "rank.txt"), plot_dir=str(tmp_path / "plots"),
    )
    args.update(kw)
    return args


def _read_auc(path):
    lines = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    cols = lines[0].split("\t")
    return [dict(zip(cols, ln.split("\t"))) for ln in lines[1:]]


# ── fold groups and splits ─────────────────────────────────────────────────

def test_block_groups_keep_blocks_and_simulations_apart():
    from chiroflux.shap_analysis_ld import _block_groups

    pnr = np.array([0, 9, 10, 19, 20, 0, 9, 10])
    sim = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    g = _block_groups(pnr, sim, 10)
    assert g[0] == g[1] and g[2] == g[3]          # same block, same group
    assert len({g[0], g[2], g[4]}) == 3            # consecutive blocks differ
    assert g[5] != g[0] and g[7] != g[2]           # same block numbers, other run
    assert len(np.unique(_block_groups(pnr, sim, 1))) == 8  # one per path and run


def test_half_split_falls_on_a_block_edge():
    from chiroflux.shap_analysis_ld import _half_split

    pnr = np.arange(1000, 1600)                    # median 1299.5
    assert _half_split(pnr, 250) == 1250.0
    assert _half_split(pnr, 1) == 1299.5           # early: pnr < 1299.5, 300 paths
    assert np.sum(pnr < _half_split(pnr, 1)) == 300


# ── the AUC and its interval ───────────────────────────────────────────────

def test_auc_matches_scikit_learn_with_weights_and_ties():
    from sklearn.metrics import roc_auc_score

    from chiroflux.shap_analysis_ld import _auc_ci

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500).astype(float)
    score = np.round(y * 0.3 + rng.normal(size=500), 1)   # many ties
    w = rng.lognormal(size=500)
    groups = np.arange(500) // 5
    auc, lo, hi = _auc_ci(y, score, w, groups, n_boot=200, seed=1)
    assert auc == pytest.approx(roc_auc_score(y, score, sample_weight=w), abs=1e-12)
    assert lo < auc < hi

    score[:3] = np.nan                                    # dropped, not fatal
    assert np.isfinite(_auc_ci(y, score, w, groups, n_boot=0)[0])
    assert np.isnan(_auc_ci(np.zeros(5), np.arange(5.0), np.ones(5), np.arange(5))[0])


def test_auc_interval_resamples_whole_blocks():
    """Ten copies of each row add no information; resampled as one block they
    must give the interval of the rows alone, not a ten times narrower one."""
    from chiroflux.shap_analysis_ld import _auc_ci

    rng = np.random.default_rng(3)
    y = np.repeat([0.0, 1.0], 40)
    score = y * 0.5 + rng.normal(size=80)
    w = np.ones(80)
    _, lo1, hi1 = _auc_ci(y, score, w, np.arange(80), n_boot=400, seed=0)
    rep = np.repeat(np.arange(80), 10)
    _, lo_b, hi_b = _auc_ci(y[rep], score[rep], w[rep], rep, n_boot=400, seed=0)
    _, lo_r, hi_r = _auc_ci(y[rep], score[rep], w[rep], np.arange(800), n_boot=400, seed=0)
    assert hi_b - lo_b == pytest.approx(hi1 - lo1, rel=0.25)
    assert hi_r - lo_r < 0.5 * (hi1 - lo1)


def test_summary_compares_l_vs_d_with_the_highest_null():
    from chiroflux.shap_analysis_ld import _summarise

    recs = [
        {"unit": "a", "comparison": "L_vs_D", "auc": 0.60, "lo": 0.56, "hi": 0.64},
        {"unit": "a", "comparison": "L_early_vs_late", "auc": 0.52},
        {"unit": "a", "comparison": "run_level", "auc": 0.55},
        {"unit": "b", "comparison": "L_vs_D", "auc": 0.60, "lo": 0.54, "hi": 0.66},
        {"unit": "b", "comparison": "D_early_vs_late", "auc": 0.57},
    ]
    _summarise(recs)
    assert recs[0]["null_max"] == 0.55 and recs[0]["clears_nulls"]
    assert recs[0]["excess"] == pytest.approx(0.05)
    assert recs[3]["null_max"] == 0.57 and not recs[3]["clears_nulls"]


# ── windows ────────────────────────────────────────────────────────────────

def test_slabs_as_edges_or_windows():
    from chiroflux.shap_analysis_ld import _parse_slabs

    grid = np.array([-25.0, -20.0, -13.5])
    assert _parse_slabs(None, grid) == [(-25.0, -20.0), (-20.0, -13.5)]
    assert _parse_slabs("-25,-16,-13.5", grid) == [(-25.0, -16.0), (-16.0, -13.5)]
    assert _parse_slabs("-16:-13.5, -24:-22", grid) == [(-16.0, -13.5), (-24.0, -22.0)]
    for bad in ("-16", "-16:-13.5,-20", "-13.5:-16", "-30:-20", "-16:x"):
        with pytest.raises(typer.BadParameter):
            _parse_slabs(bad, grid)


def test_negative_slabs_reach_the_command():
    from chiroflux.cli import _build_command

    cmd = _build_command("shap-enantiomer")
    ctx = cmd.make_context("shap-enantiomer", ["-slabs", "-16:-13.5", "-rows", "frames"])
    assert ctx.params["slabs"] == "-16:-13.5"


def test_frames_are_the_rows_inside_the_windows(tmp_path):
    from chiroflux.pathdata import _compute_path_weights, _load_path_table
    from chiroflux.shap_analysis_ld import _load_slab_frames

    root = _write_sim(tmp_path / "L", n_paths=12)
    windows = [(0.2, 0.9), (1.3, 1.8)]
    common = (str(root / "infretis.toml"), str(root / "infretis_data.txt"),
              str(root.joinpath(*CV_SUBDIR)), "OP_Lamb", None, None, 0, windows)
    fr = _load_slab_frames(*common, stride=3)

    pnr, maxop, f, w = _load_path_table(str(root / "infretis_data.txt"), 0, 3)
    weight = dict(zip(pnr, _compute_path_weights(maxop, f, w, np.array(INTERFACES))))
    want_op, want_x, want_p = [], [], []
    for p in pnr:
        data = np.loadtxt(root.joinpath(*CV_SUBDIR, f"{p}.txt"), skiprows=4)[::3]
        keep = np.zeros(len(data), bool)
        for lo, hi in windows:
            keep |= (data[:, 0] >= lo) & (data[:, 0] < hi)
        want_op.append(data[keep, 0])
        want_x.append(data[keep, 1:])
        want_p += [p] * int(keep.sum())
    np.testing.assert_allclose(fr["op"], np.concatenate(want_op))
    np.testing.assert_allclose(fr["X"], np.concatenate(want_x), rtol=1e-6)
    np.testing.assert_array_equal(fr["pnr"], want_p)
    np.testing.assert_allclose(fr["w"], [weight[p] for p in want_p])
    assert fr["names"] == ["perm", "drift", "BoxXY", "z_Memb"]

    parallel = _load_slab_frames(*common, stride=3, workers=2)
    for key in ("op", "X", "pnr", "w"):
        np.testing.assert_array_equal(parallel[key], fr[key])

    reactive = _load_slab_frames(*common, stride=3, paths_filter="reactive")
    assert set(reactive["paths"]) < set(fr["paths"])


def test_row_cap_is_per_window():
    from chiroflux.shap_analysis_ld import _subsample_windows

    op = np.linspace(0, 2, 1000, endpoint=False)
    fr = {"op": op, "X": op[:, None], "pnr": np.arange(1000), "w": np.ones(1000),
          "names": ["a"], "paths": np.arange(1000)}
    small, sel = _subsample_windows(fr, [(0, 0.5), (0.5, 2)], 100, np.random.default_rng(0))
    assert [len(s) for s in sel] == [100, 100]
    assert len(small["op"]) == 200
    assert np.all(small["op"][sel[0]] < 0.5) and np.all(small["op"][sel[1]] >= 0.5)
    _, sel_all = _subsample_windows(fr, [(0, 0.5)], 0, np.random.default_rng(0))
    assert len(sel_all[0]) == 250


# ── what each fit receives ─────────────────────────────────────────────────

def _recording_kfold(calls):
    def fake(X, y, names, sample_weight=None, groups=None, explain=True, **kw):
        calls.append({"names": list(names), "y": np.asarray(y), "explain": explain,
                      "w": np.asarray(sample_weight), "groups": np.asarray(groups),
                      "n": len(y)})
        rng = np.random.default_rng(len(calls))
        n_feat = len(names)
        return (None, np.zeros(n_feat), np.array([0.5, 0.5]), [],
                np.asarray(y, float), rng.uniform(size=len(y)))
    return fake


def test_crossings_controls_get_the_right_rows_and_columns(runs, tmp_path, monkeypatch):
    from chiroflux import shap_analysis_ld

    calls = []
    monkeypatch.setattr(shap_analysis_ld, "_model_shap_kfold", _recording_kfold(calls))
    shap_analysis_ld.shap_enantiomer(**_args(tmp_path, *runs))

    main, l_half, d_half, run, lam = calls
    # L vs D and the drift halves are explained; the AUC-only controls not
    assert main["explain"] and l_half["explain"] and d_half["explain"]
    assert not run["explain"] and not lam["explain"]
    # BoxXY moved out; the noise reference comes last
    assert main["names"] == ["perm", "drift", "z_Memb", "lambda", "noise_gauss"]
    assert l_half["names"] == main["names"]
    assert run["names"] == ["BoxXY", "lambda"]
    assert lam["names"] == ["lambda"]
    assert lam["n"] == main["n"]
    assert l_half["n"] + d_half["n"] == main["n"]
    # the halves are split on a block edge: no group holds both halves
    for half in (l_half, d_half):
        for g in np.unique(half["groups"]):
            assert len(np.unique(half["y"][half["groups"] == g])) == 1
        assert 0 < half["y"].mean() < 1
    # crossings keep the WHAM weights as they are (no per-class balancing)
    assert main["w"].sum() != pytest.approx(2.0)


def test_frames_mode_balances_each_window(runs, tmp_path, monkeypatch):
    from chiroflux import shap_analysis_ld

    calls = []
    monkeypatch.setattr(shap_analysis_ld, "_model_shap_kfold", _recording_kfold(calls))
    shap_analysis_ld.shap_enantiomer(**_args(
        tmp_path, *runs, rows="frames", slabs="0,1,2", stride=2, max_rows=300,
    ))
    assert len(calls) == 8                     # 2 windows x 4 fits, no lambda in frames
    for c in calls:
        assert "lambda" not in c["names"]
        for cls in (0.0, 1.0):                               # 1:1 prior per fit
            assert c["w"][c["y"] == cls].sum() == pytest.approx(1.0)
    assert calls[0]["n"] <= 600


def test_controls_can_be_switched_off(runs, tmp_path, monkeypatch):
    from chiroflux import shap_analysis_ld

    calls = []
    monkeypatch.setattr(shap_analysis_ld, "_model_shap_kfold", _recording_kfold(calls))
    shap_analysis_ld.shap_enantiomer(**_args(tmp_path, *runs, controls=False, run_level=""))
    assert len(calls) == 1 and "BoxXY" in calls[0]["names"]


def test_too_few_blocks_is_an_error(runs, tmp_path):
    from chiroflux import shap_analysis_ld

    with pytest.raises(ValueError, match="lower -block"):
        shap_analysis_ld.shap_enantiomer(**_args(tmp_path, *runs, block=1000))


# ── end to end, with a real model ──────────────────────────────────────────

@pytest.mark.parametrize("rows", ["crossings", "frames"])
def test_each_control_finds_its_planted_signal(runs, tmp_path, rows):
    from chiroflux import shap_analysis_ld

    extra = {"rows": rows}
    if rows == "frames":
        extra.update(slabs="0:1,1:2", stride=2)
    shap_analysis_ld.shap_enantiomer(**_args(tmp_path, *runs, **extra))

    table = _read_auc(tmp_path / "rank_logreg_all_auc.txt")
    units = ["all"] if rows == "crossings" else ["0:1", "1:2"]
    for unit in units:
        auc = {r["comparison"]: float(r["auc"]) for r in table if r["unit"] == unit}
        assert auc["L_vs_D"] > 0.85             # perm is shifted in D
        assert auc["run_level"] > 0.95          # the boxes differ
        assert auc["L_early_vs_late"] > 0.75    # L drifts
        assert auc["D_early_vs_late"] < 0.75    # D does not
    if rows == "crossings":                     # and per interface, from the same fit
        assert {r["unit"] for r in table} == {"all", "0", "1", "2"}
        # both runs cross the same interfaces: lambda alone tells them apart
        # only through the weights, which here are alike
        lam = next(r for r in table if r["unit"] == "all" and r["comparison"] == "lambda_only")
        assert abs(float(lam["auc"]) - 0.5) < 0.15
    else:
        assert not any(r["comparison"] == "lambda_only" for r in table)
    main = next(r for r in table if r["unit"] == units[0] and r["comparison"] == "L_vs_D")
    assert float(main["ess_0"]) > 10 and float(main["train_auc_mean"]) > 0.5

    text = (tmp_path / "rank_logreg_all.txt").read_text()
    assert "BoxXY" not in text and "perm" in text
    # the run-level control reaches 1.0, so L vs D cannot clear it
    assert "# WARNING" in text
    lines = text.splitlines()
    cols = next(ln[2:] for ln in lines if ln.startswith("# model")).split("\t")
    rank = [dict(zip(cols, ln.split("\t"))) for ln in lines if not ln.startswith("#")]
    first = {r["feature"]: r for r in rank if r.get("slab", units[0]) == units[0]}
    # perm separates L from D far better than it separates a run's halves;
    # drift separates L's halves at least as well as it separates L from D
    assert float(first["perm"]["ld_over_drift"]) > 3
    assert float(first["drift"]["ld_over_drift"]) < 1.5
    assert float(first["drift"]["drift_L"]) > float(first["drift"]["drift_D"])

    plots = tmp_path / "plots" / "all" / "logreg"
    assert (plots / "auc_controls.png").exists()
    sub = [""] if rows == "crossings" else ["slab_0_1", "slab_1_2"]
    for s in sub:
        for name in ("shap_bar.png", "ld_vs_drift.png", "pr.png", "calibration.png"):
            assert (plots / s / name).exists(), name
