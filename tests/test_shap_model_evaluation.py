"""How shap-ml and shap-enantiomer train, evaluate and explain a model.

WHAM weights make the reactive share of the path ensemble 1e-3..1e-6 while
it is 10-40% of the rows, and leave only a few percent of the paths as an
effective sample. These tests pin the parts that have to respect that:

* every metric, curve and SHAP average uses the weights;
* the scaler is fitted inside each fold, and the hyperparameter search is
  nested inside each outer training fold;
* the models (a spline GAM, regularised LightGBM with early stopping) and
  the references an importance is read against (noise features, groups of
  correlated CVs, the fold spread);
* the shap-ml command's outputs.
"""

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FIT = dict(n_splits=3, n_jobs=1, shap_device="cpu", verbose=False)


def _signal(n=1200, seed=0):
    """Column 0 decides the label; columns 1 and 2 are noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.7 * rng.normal(size=n) > 0).astype(float)
    return X, y, rng


# ── weighted metrics ───────────────────────────────────────────────────────

def test_weighted_calibration_metrics():
    from chiroflux.shap_analysis import _calibration_metrics

    rng = np.random.default_rng(0)
    y = (rng.random(500) > 0.7).astype(float)
    p = np.clip(0.6 * y + 0.4 * rng.random(500), 0, 1)
    assert _calibration_metrics(y, p, sample_weight=np.ones(500)) == pytest.approx(
        _calibration_metrics(y, p))
    w = rng.lognormal(size=500)
    assert _calibration_metrics(y, p, sample_weight=w) == pytest.approx(
        _calibration_metrics(y, p, sample_weight=w * 1e-6))
    # a weight of 2 is the same row counted twice
    w2 = np.ones(500)
    w2[0] = 2.0
    assert _calibration_metrics(y, p, sample_weight=w2) == pytest.approx(
        _calibration_metrics(np.r_[y, y[:1]], np.r_[p, p[:1]]))


def test_ece_counts_probabilities_of_exactly_zero():
    from chiroflux.shap_analysis import _calibration_metrics

    y = np.array([1.0] * 10 + [0.0] * 10)
    p = np.zeros(20)                       # always 0, wrong half the time
    assert _calibration_metrics(y, p)[1] == pytest.approx(0.5)


def test_brier_skill_is_zero_for_the_prior_and_one_for_a_perfect_model():
    from chiroflux.shap_analysis import _brier_skill

    rng = np.random.default_rng(1)
    y = (rng.random(400) > 0.9).astype(float)
    w = rng.lognormal(size=400)
    prev = np.average(y, weights=w)
    skill, ref, p = _brier_skill(y, np.full(400, prev), w)
    assert skill == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(prev) and ref == pytest.approx(prev * (1 - prev))
    assert _brier_skill(y, y, w)[0] == pytest.approx(1.0)


def test_kish_ess_counts_paths_not_rows():
    from chiroflux.shap_analysis import _class_ess, _kish_ess

    assert _kish_ess(np.ones(7)) == pytest.approx(7.0)
    assert _kish_ess(np.array([1.0, 1e-9, 1e-9])) == pytest.approx(1.0, rel=1e-6)
    y = np.array([0, 0, 0, 1, 1.0])
    w = np.ones(5)
    # rows 0 and 1 are one path: weights 2 and 1 -> (3)^2 / 5
    assert _class_ess(y, w, unit=[0, 0, 1, 2, 3]) == pytest.approx((1.8, 2.0))
    assert _class_ess(y, w) == pytest.approx((3.0, 2.0))


def test_auc_interval_is_shared_by_both_commands():
    from chiroflux import shap_analysis, shap_analysis_ld

    assert shap_analysis_ld._auc_ci is shap_analysis._auc_ci


# ── the k-fold result ──────────────────────────────────────────────────────

def test_result_keeps_the_six_tuple_and_weighs_everything():
    from chiroflux.shap_analysis import _model_shap_kfold

    X, y, rng = _signal()
    w = rng.lognormal(sigma=1.5, size=len(y))
    res = _model_shap_kfold(X, y, ["a", "b", "c"], model_type="logreg",
                            sample_weight=w, groups=np.arange(len(y)) // 20, **FIT)
    sv, imp, fold_auc, fold_roc, oof_true, oof_proba = res
    assert isinstance(res, tuple) and len(res) == 6
    # the plotted ROC is the weighted one: its area is the reported AUC
    for fpr, tpr, auc in fold_roc:
        assert np.trapezoid(tpr, fpr) == pytest.approx(auc)
    # importance = weighted mean |SHAP| under the weights the fit used
    ok = np.all(np.isfinite(sv), axis=1)
    assert res.weights[ok].mean() == pytest.approx(1.0)
    np.testing.assert_allclose(
        imp, np.average(np.abs(sv[ok]), axis=0, weights=res.weights[ok]))
    assert np.argmax(imp) == 0
    assert np.isfinite(res.fold_train_auc).all() and res.fold_importance.shape == (3, 3)
    assert res.units == "log-odds"
    np.testing.assert_allclose(res.oof_score, oof_proba)


def test_constant_columns_are_left_out_and_keep_importance_zero():
    from chiroflux.shap_analysis import _model_shap_kfold

    X, y, _ = _signal(600)
    X[:, 2] = 3.0
    res = _model_shap_kfold(X, y, ["a", "b", "c"], model_type="gam", **FIT)
    assert res.constant == ["c"]
    assert res[1][2] == 0.0
    ok = np.all(np.isfinite(res[0]), axis=1)
    assert np.all(res[0][ok, 2] == 0.0)


def test_scaler_choice_per_model():
    from chiroflux.shap_analysis import _make_scaler, _resolve_scaler

    for m in ("logreg", "svm"):
        assert _resolve_scaler("auto", m) == "quantile"
    for m in ("rf", "gbm", "lgbm", "gam"):
        assert _resolve_scaler("auto", m) == "none"
    assert _resolve_scaler("power", "lgbm") == "power"
    assert _make_scaler("none", 10) is None
    with pytest.raises(ValueError):
        _resolve_scaler("minmax", "logreg")


def test_the_scaler_is_fitted_on_training_rows_only(monkeypatch):
    """A quantile map fitted on all rows would leak the test fold's
    distribution into the training; each fold must fit its own."""
    from chiroflux import shap_analysis as sa

    sizes = []
    real = sa._make_scaler

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, X):
            sizes.append(len(X))
            self.inner.fit(X)
            return self

        def transform(self, X):
            return self.inner.transform(X)

    monkeypatch.setattr(sa, "_make_scaler", lambda *a, **k: Spy(real(*a, **k)))
    X, y, _ = _signal(900)
    sa._model_shap_kfold(X, y, ["a", "b", "c"], model_type="logreg", tune_c=False, **FIT)
    assert len(sizes) == 3 and all(s < 900 for s in sizes)
    assert sum(900 - s for s in sizes) == 900     # each row held out once

    # the inner search for C refits its scaler on inner training rows only
    sizes.clear()
    sa._model_shap_kfold(X, y, ["a", "b", "c"], model_type="logreg", **FIT)
    assert len(sizes) == 3 + 3 * 13 * 3 and max(sizes) == 600 and min(sizes) < 600


# ── models ─────────────────────────────────────────────────────────────────

def test_linear_shap_is_what_shap_linear_explainer_gives():
    import shap
    from sklearn.linear_model import LogisticRegression

    from chiroflux.shap_analysis import _linear_shap_values

    X, y, _ = _signal(400)
    model = LogisticRegression().fit(X, y)
    ours = _linear_shap_values(model, X, X[:50])
    theirs = shap.LinearExplainer(
        model, shap.maskers.Independent(X, max_samples=len(X))).shap_values(X[:50])
    np.testing.assert_allclose(ours, np.asarray(theirs), atol=1e-10)


def test_gam_terms_add_up_to_its_decision_function():
    from chiroflux.shap_analysis import _gam_shap_values, _SplineGAM

    X, y, rng = _signal(800)
    gam = _SplineGAM(n_knots=5).fit(X, y)
    np.testing.assert_allclose(
        gam.contributions(X).sum(axis=1) + gam.logreg_.intercept_[0],
        gam.decision_function(X), atol=1e-8)
    w = rng.lognormal(size=len(y))
    sv = _gam_shap_values(gam, X, X, sample_weight=w)
    np.testing.assert_allclose(np.average(sv, axis=0, weights=w), 0.0, atol=1e-10)


def test_gam_fits_a_shape_a_linear_model_cannot():
    from chiroflux.shap_analysis import _model_shap_kfold

    rng = np.random.default_rng(2)
    X = rng.uniform(-3, 3, size=(2000, 2))
    y = (X[:, 0] ** 2 + 0.5 * rng.normal(size=2000) > 3).astype(float)
    auc = {m: np.nanmean(_model_shap_kfold(X, y, ["u", "v"], model_type=m,
                                           explain=False, **FIT)[2])
           for m in ("logreg", "gam")}
    assert auc["gam"] > 0.9 and auc["logreg"] < 0.65


def test_lightgbm_stops_early_on_noise():
    from chiroflux.shap_analysis import _model_shap_kfold

    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 4))
    y = (rng.random(1500) > 0.5).astype(float)
    res = _model_shap_kfold(X, y, list("abcd"), model_type="lgbm", n_estimators=300,
                            groups=np.arange(1500) // 15, explain=False, **FIT)
    assert len(res.n_trees) == 3 and max(res.n_trees) < 300


def test_the_search_is_nested_in_the_outer_training_folds(monkeypatch):
    from chiroflux import shap_analysis as sa

    seen = []

    def spy(model_type, X_f, y_f, sw, groups_f, **kw):
        seen.append(len(X_f))
        return {}, [{"params": {}, "val_mean": 0.5, "val_sd": 0.0, "train_mean": 0.5}]

    monkeypatch.setattr(sa, "_optimize_hyperparams", spy)
    X, y, _ = _signal(900)
    res = sa._model_shap_kfold(X, y, ["a", "b", "c"], model_type="logreg",
                               optimize=True, explain=False, **FIT)
    assert len(seen) == 3 and sum(900 - s for s in seen) == 900
    assert [h["fold"] for h in res.hpo] == [0, 1, 2]


def test_search_records_validation_and_training_scores(tmp_path):
    from chiroflux.shap_analysis import (
        _PARAM_GRIDS,
        _model_shap_kfold,
        _plot_validation_curves,
        _write_hpo_table,
    )

    X, y, _ = _signal(600)
    res = _model_shap_kfold(X, y, ["a", "b", "c"], model_type="logreg", optimize=True,
                            n_search_iter=4, groups=np.arange(600) // 10,
                            explain=False, **FIT)
    for h in res.hpo:
        assert len(h["table"]) == 4
        assert h["best"]["C"] in _PARAM_GRIDS["logreg"]["C"]
        assert all(np.isfinite(t["val_mean"]) and np.isfinite(t["train_mean"])
                   for t in h["table"])
    _plot_validation_curves(res.hpo, str(tmp_path / "vc.png"))
    _write_hpo_table(str(tmp_path / "hpo.txt"), res.hpo)
    assert (tmp_path / "vc.png").stat().st_size > 0
    lines = (tmp_path / "hpo.txt").read_text().splitlines()
    assert len(lines) == 2 + 3 * 4 and sum(ln.endswith("yes") for ln in lines) >= 3


def test_logreg_and_gam_choose_their_penalty_on_inner_folds():
    from chiroflux.shap_analysis import _TUNE_C_GRIDS, _model_shap_kfold

    X, y, _ = _signal(900)
    groups = np.arange(900) // 30
    for m in ("logreg", "gam"):
        res = _model_shap_kfold(X, y, list("abc"), model_type=m, groups=groups,
                                explain=False, **FIT)
        assert len(res.hpo) == 3
        assert all(h["grid"] == _TUNE_C_GRIDS[m] and set(h["best"]) == {"C"} for h in res.hpo)
        assert all(len(h["table"]) == len(_TUNE_C_GRIDS[m]["C"]) for h in res.hpo)
        off = _model_shap_kfold(X, y, list("abc"), model_type=m, groups=groups,
                                explain=False, tune_c=False, **FIT)
        assert off.hpo == []
    lgbm = _model_shap_kfold(X, y, list("abc"), model_type="lgbm", groups=groups,
                             explain=False, **FIT)
    assert lgbm.hpo == []
    # 3 groups in all: a training fold has 2, too few for 3 inner folds
    few = _model_shap_kfold(X, y, list("abc"), model_type="logreg",
                            groups=np.arange(900) // 300, explain=False, **FIT)
    assert few.hpo == [] and np.isfinite(few[2]).all()


def test_the_search_chooses_by_the_pooled_inner_auc():
    """The per-fold AUC is blind to a C that shrinks every fold model to its
    own prevalence; the AUC of the inner folds pooled - what the outer loop
    reports - is not, and it is the criterion."""
    from chiroflux.shap_analysis import _model_shap_kfold

    X, y, rng = _signal(900)
    w = rng.lognormal(sigma=1.0, size=900)
    res = _model_shap_kfold(X, y, list("abc"), model_type="logreg", sample_weight=w,
                            groups=np.arange(900) // 30, explain=False, **FIT)
    for h in res.hpo:
        pooled = [t["val_pooled"] for t in h["table"]]
        assert np.isfinite(pooled).all()
        assert all(np.isfinite(t["val_loss"]) and np.isfinite(t["train_loss"]) for t in h["table"])
        chosen = next(t for t in h["table"] if t["params"] == h["best"])
        assert chosen["val_pooled"] == max(pooled)
        # the smallest C ranks within a fold as well as any, but not pooled
        tiny = min(h["table"], key=lambda t: t["params"]["C"])
        assert abs(tiny["val_mean"] - chosen["val_mean"]) < 0.02
        assert tiny["val_pooled"] < chosen["val_pooled"] - 0.02


def test_a_tie_in_the_search_goes_to_c_nearest_one(monkeypatch):
    from chiroflux import shap_analysis as sa

    monkeypatch.setattr(sa, "_search_task",
                        lambda *a, **k: (0.7, 0.8, 0.5, 0.4, np.full(len(a[6]), 0.5)))
    X, y, _ = _signal(300)
    best, table = sa._optimize_hyperparams(
        "logreg", X, y, np.ones(300), None, n_splits=3, n_jobs=1, random_state=0,
        n_iter=13, grid=sa._TUNE_C_GRIDS["logreg"], verbose=False)
    assert best == {"C": 1.0} and len(table) == 13


def test_grid_edge_is_judged_against_the_whole_grid():
    from chiroflux.shap_analysis import _grid_edge_hits

    grid = {"C": [0.01, 0.1, 1.0, 10.0], "kind": ["a", "b", "c"]}
    hpo = [{"fold": 0, "best": {"C": 0.1, "kind": "a"}, "table": [], "grid": grid},
           {"fold": 1, "best": {"C": 10.0, "kind": "c"}, "table": [], "grid": grid}]
    assert _grid_edge_hits(hpo) == [("C", 10.0, [2])]


# ── references for reading an importance ───────────────────────────────────

def test_noise_features():
    from chiroflux.shap_analysis import NOISE_NAMES, _add_noise_features

    X = np.zeros((40, 2))
    groups = np.arange(40) // 10
    X1, n1 = _add_noise_features(X, ["a", "b"], groups, seed=0)
    assert n1 == ["a", "b", NOISE_NAMES[0]] and X1.shape == (40, 3)
    X2, n2 = _add_noise_features(X, ["a", "b"], groups, seed=0, block=True)
    assert n2[-1] == "noise_block"
    for g in np.unique(groups):
        assert np.ptp(X2[groups == g, -1]) == 0          # constant per group
    assert len(np.unique(X2[:, -1])) == 4
    np.testing.assert_array_equal(X1[:, -1], X2[:, -2])   # same seed, same gauss


def test_a_planted_cv_outranks_the_noise_feature():
    from chiroflux.shap_analysis import _add_noise_features, _model_shap_kfold

    X, y, _ = _signal(1500)
    Xn, names = _add_noise_features(X[:, :1], ["sig"], None, seed=0)
    for m in ("logreg", "gam", "lgbm"):
        imp = _model_shap_kfold(Xn, y, names, model_type=m, **FIT)[1]
        assert imp[0] > 3 * imp[1], m


def test_correlated_groups():
    from chiroflux.shap_analysis import _correlated_groups

    rng = np.random.default_rng(4)
    a = rng.normal(size=500)
    X = np.column_stack([a, a + 0.05 * rng.normal(size=500), rng.normal(size=500),
                         a + 0.01 * rng.normal(size=500)])
    names = ["a", "a2", "b", "noise_gauss"]
    assert _correlated_groups(X, names, 0.8) == [[0, 1], [2], [3]]   # noise stays alone
    assert _correlated_groups(X, names, 0.0) == [[0], [1], [2], [3]]


def test_grouped_permutation_sees_what_a_correlated_pair_carries():
    from chiroflux.shap_analysis import _model_shap_kfold

    X, y, rng = _signal(1500)
    X = np.column_stack([X[:, 0], X[:, 0] + 0.05 * rng.normal(size=1500), X[:, 1]])
    res = _model_shap_kfold(X, y, ["a", "a2", "b"], model_type="logreg",
                            feature_groups=[[0, 1], [2]], perm_repeats=3, **FIT)
    assert res.group_perm[0] > 0.2
    assert abs(res.group_perm[1]) < 0.03


@pytest.mark.parametrize("model_type", ["logreg", "gam"])
def test_additive_permutation_shortcut_equals_predicting_again(model_type):
    """logreg and gam move the permuted group's terms between rows instead of
    predicting again; the AUC drops must be those of predicting again."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from chiroflux.shap_analysis import _grouped_permutation, _SplineGAM

    X, y, rng = _signal(900, seed=5)
    X = np.column_stack([X, X[:, 0] ** 2 + 0.3 * rng.normal(size=900)])
    w = rng.lognormal(sigma=1.5, size=len(y))
    model = (LogisticRegression() if model_type == "logreg"
             else _SplineGAM(n_knots=5)).fit(X[:600], y[:600])
    Xt, yt, wt = X[600:], y[600:], w[600:]
    groups, repeats = [[0, 3], [1], [2]], 4
    fast = _grouped_permutation(model, model_type, Xt, yt, wt, groups, repeats,
                                np.random.default_rng(7), list("abcd"))

    slow_rng = np.random.default_rng(7)
    base = roc_auc_score(yt, model.predict_proba(Xt)[:, 1], sample_weight=wt)
    slow = []
    for cols in groups:
        drops = []
        for _ in range(repeats):
            perm = slow_rng.permutation(len(Xt))
            Xp = Xt.copy()
            Xp[:, cols] = Xt[perm][:, cols]
            drops.append(base - roc_auc_score(yt, model.predict_proba(Xp)[:, 1],
                                              sample_weight=wt))
        slow.append(np.mean(drops))
    np.testing.assert_allclose(fast, slow, atol=1e-12)
    assert fast[0] > 0.1


def test_importance_spread_over_folds():
    from chiroflux.shap_analysis import _importance_spread

    fold_imp = np.array([[3.0, 2.0, 1.0], [3.0, 1.0, 2.0], [np.nan] * 3])
    sd, rmin, rmax = _importance_spread(fold_imp)
    np.testing.assert_allclose(sd, [0.0, np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_array_equal(rmin, [1, 2, 2])
    np.testing.assert_array_equal(rmax, [1, 3, 3])


# ── periodic angles ────────────────────────────────────────────────────────

def test_sincos_keeps_the_circle_and_the_sign():
    from chiroflux.cvs import _apply_cv_mirror, _apply_sincos

    arr = np.array([[[170.0], [1.0]], [[-170.0], [2.0]]])    # (2 paths, 2 CVs, 1)
    out, names = _apply_sincos(arr, ["dih", "x"], ["dih"])
    assert names == ["sin(dih)", "cos(dih)", "x"]
    np.testing.assert_allclose(out[:, 1, 0], np.cos(np.deg2rad(170.0)))   # neighbours
    assert out[0, 0, 0] == pytest.approx(-out[1, 0, 0])                   # sign kept
    np.testing.assert_array_equal(out[:, 2, 0], [1.0, 2.0])
    # the mirror (applied before, in degrees) flips sin and leaves cos
    mirrored, _ = _apply_sincos(*_apply_cv_mirror(arr, ["dih", "x"], ["dih"]), ["dih"])
    np.testing.assert_allclose(mirrored[:, 0], -out[:, 0])
    np.testing.assert_allclose(mirrored[:, 1], out[:, 1])
    with pytest.warns(UserWarning, match="no CV matches"):
        same, same_names = _apply_sincos(arr, ["dih", "x"], ["nothing"])
    assert same is arr and same_names == ["dih", "x"]


# ── the shap-ml command ────────────────────────────────────────────────────

INTERFACES = [0.0, 1.0, 2.0]


def _write_ml_sim(root, n_paths=240, n_frames=10, seed=0):
    """A run whose reactive paths carry a planted signal in 'sig' and its
    near-copy 'dup', beside a noise CV, a constant and a dihedral."""
    rng = np.random.default_rng(seed)
    (root / "ML").mkdir(parents=True)
    (root / "infretis.toml").write_text(f"[simulation]\ninterfaces = {INTERFACES}\n")
    rows = []
    for k in range(n_paths):
        pnr = 100 + k
        maxop = rng.uniform(1.1, 2.6)
        reactive = maxop > 2.0
        rows.append(f"{pnr} 10 {maxop:.3f} ---- 1.0 1.0 ---- "
                    f"{rng.uniform(0.5, 2.0):.3f} {rng.uniform(0.5, 2.0):.3f}")
        op = np.linspace(-0.2, maxop, n_frames)
        sig = rng.normal(size=n_frames) + (1.5 if reactive else 0.0)
        dup = sig + 0.05 * rng.normal(size=n_frames)
        bg = rng.normal(size=n_frames)
        dih = rng.uniform(-180, 180, size=n_frames)
        lines = ["# reactive" if reactive else "# non-reactive", "# plus ensemble",
                 "# info", "OP_Lamb sig dup bg const dih z_Memb"]
        lines += [f"{o:.4f} {a:.4f} {b:.4f} {c:.4f} 0.0 {d:.3f} 0.0"
                  for o, a, b, c, d in zip(op, sig, dup, bg, dih)]
        (root / "ML" / f"{pnr}.txt").write_text("\n".join(lines) + "\n")
    (root / "infretis_data.txt").write_text("\n".join(rows) + "\n")
    return root


def _table(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    cols = lines[0].split("\t")
    return [dict(zip(cols, ln.split("\t"))) for ln in lines[1:]]


def _ranking(path):
    """Rows of a ranking file, whose column header is the '# model' line."""
    lines = Path(path).read_text().splitlines()
    cols = next(ln[2:] for ln in lines if ln.startswith("# model")).split("\t")
    return [dict(zip(cols, ln.split("\t"))) for ln in lines if not ln.startswith("#")]


def _run_shap_ml(tmp_path, **kw):
    from chiroflux.shap_analysis import shap_ml

    root = _write_ml_sim(tmp_path / "sim")
    args = dict(
        toml=str(root / "infretis.toml"), data=str(root / "infretis_data.txt"),
        cv_dir=str(root / "ML"), nskip=0, n_splits=3, block=10, models="logreg,gam",
        sincos_cols="dih", n_jobs=1, shap_device="cpu", seed=0, n_boot=30,
        perm_repeats=2, out=str(tmp_path / "rank.txt"), plot_dir=str(tmp_path / "plots"),
    )
    args.update(kw)
    shap_ml(**args)
    return tmp_path


def test_shap_ml_writes_weighted_metrics_and_references(tmp_path):
    out = _run_shap_ml(tmp_path)
    for m in ("logreg", "gam"):
        auc = _table(out / f"rank_{m}_auc.txt")
        assert [r["status"] for r in auc][:2] == ["fitted", "fitted"]
        assert auc[2]["status"].startswith("skipped")       # nothing non-reactive at λ=2
        first = auc[0]
        assert float(first["auc"]) > 0.75 and first["fails_null"] == "no"
        assert float(first["lo"]) < float(first["auc"]) < float(first["hi"])
        assert np.isfinite(float(first["null_auc"])) and float(first["train_auc"]) > 0.5
        assert float(first["brier_skill"]) > 0

        rank = [r for r in _ranking(out / f"rank_{m}.txt") if r["interface"] == "0"]
        order = [r["CV"] for r in rank]
        assert set(order[:2]) == {"sig", "dup"}
        assert order.index("noise_gauss") > 1
        assert {"sin(dih)", "cos(dih)"} <= set(order) and "dih" not in order
        assert float(next(r for r in rank if r["CV"] == "const")["mean_abs_shap"]) == 0.0

        groups = _table(out / f"rank_{m}_groups.txt")
        pair = next(r for r in groups if r["interface"] == "0" and r["members"] == "sig,dup")
        assert float(pair["perm_dAUC"]) > 0.1

        plots = out / "plots" / m
        for name in ("interface_heatmap.png", "auc_vs_lambda.png",
                     "interface_000_pr.png", "interface_000_calibration.png",
                     "interface_000_shap_beeswarm.png", "interface_000_group_importance.png"):
            assert (plots / name).stat().st_size > 0, name
        assert not (plots / "interface_000_shap_dep_const.png").exists()


def test_shap_ml_skips_interfaces_below_the_effective_sample_size(tmp_path):
    out = _run_shap_ml(tmp_path, models="logreg", min_ess=1e6, null_perms=0)
    auc = _table(out / "rank_logreg_auc.txt")
    assert all("min-ess" in r["status"] or "fewer" in r["status"] for r in auc)
    assert _ranking(out / "rank_logreg.txt") == []
