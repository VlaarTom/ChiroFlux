"""SHAP feature-importance analysis of collective variables (CVs) for
TIS/RETIS path sampling.

For each TIS interface lambda_i (read from the infretis .toml file):
  1. Take every path's CV values at its first crossing of lambda_i.
  2. Label each path reactive / non-reactive (from its trajectory file header).
  3. For each model to compare (-models; logistic regression, a spline GAM and
     LightGBM by default), fit a WHAM-weighted classifier CV -> label in
     grouped k-fold cross-validation, the folds being blocks of -block
     consecutive path numbers, and explain each fold's model with SHAP on its
     own held-out paths. With -no-reweight every path gets weight 1 instead.
  4. Evaluate the out-of-fold predictions with the same weights: ROC and
     precision-recall curves, AUC with a block-bootstrap interval beside the
     training AUC and a permuted-label null, calibration with Brier skill.
  5. Rank CVs by weighted mean |SHAP| per model, beside two pure-noise
     features as a reference, the spread of that ranking over the folds, and
     the importance of groups of strongly correlated CVs. Plot a heatmap of
     the ranking across interfaces, greying out interfaces whose AUC does not
     clear the null.

Trajectory file layout (per path, e.g. ``ML/<path_nr>.txt``):
  line 1: "# reactive" / "# non-reactive"
  line 2: "# <ensemble info>"
  line 3: "# <duplicate/edit info>"
  line 4: column names (no leading "#")
  line 5+: data
"""

import datetime
import math
import warnings
from pathlib import Path
from typing import Annotated, Optional

import joblib
import matplotlib
import numpy as np
import shap
import tomli
import typer
from joblib import Parallel, delayed
from shap.utils._exceptions import ExplainerError

matplotlib.use("Agg")  # non-interactive backend; safe for CLI use
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    ParameterSampler,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import SVC

from . import panels
from .crossings import load_crossings, report_chiral_coverage
from .cvs import _apply_angle_transforms, _apply_sincos, _apply_z_corrections
from .pathdata import (
    _check_overwrite,
    _compute_path_weights,
    _extract_cv_crossings,
    _extract_path_metadata,
    _load_path_table,
)
from .plotting import _plot_importance_bar, _plot_interface_heatmap

_MODEL_LABELS = {
    "rf":     "RandomForest",
    "gbm":    "GradientBoosting",
    "lgbm":   "LightGBM",
    "logreg": "LogisticRegression",
    "gam":    "GAM (spline logistic)",
    "svm":    "SupportVectorMachine",
}
MODEL_CHOICES = tuple(_MODEL_LABELS.keys())

#: The default comparison: a linear model, an additive one and a regularised
#: boosted tree model. Together they say whether the CV-label relationship is
#: linear (logreg ~ gam ~ lgbm), non-linear per CV (gam > logreg) or needs
#: interactions (lgbm > gam). RF and GBM add little beside LightGBM, and the
#: RBF SVM cannot be explained with SHAP, costs O(n^2) and is not calibrated.
DEFAULT_MODELS = "logreg,gam,lgbm"

#: What one SHAP value measures, per model. TreeExplainer on a scikit-learn
#: random forest explains the averaged leaf probabilities; on boosted trees it
#: explains the raw margin, and the linear models are explained in the margin
#: too. Importances of models in different units cannot be compared directly.
_SHAP_UNITS = {
    "rf":     "probability",
    "gbm":    "log-odds",
    "lgbm":   "log-odds",
    "logreg": "log-odds",
    "gam":    "log-odds",
    "svm":    "ΔAUC",
}

#: Models whose log-odds is a sum of one term per CV: no interactions, and
#: a permuted group's score follows from its terms without predicting again.
_ADDITIVE_MODELS = ("logreg", "gam")

#: Feature scaling inside each fold (-scaler).
SCALER_CHOICES = ("auto", "standard", "quantile", "power", "none")

#: Pure-noise features added beside the CVs. Any CV ranked below them carries
#: nothing the model can use. noise_gauss (-noise, on by default) is new for
#: every row. noise_block (-block-noise, off by default) is constant over a
#: fold group, so it identifies blocks of the run the way a slowly drifting
#: CV would, without any physics in it - and for that very reason a flexible
#: model memorises the training groups through it, which costs held-out AUC:
#: with 6 groups per run it took a planted L/D AUC from 0.94 to 0.84. It is a
#: diagnostic, not a free reference.
NOISE_NAMES = ("noise_gauss", "noise_block")

# Per-model hyperparameter search spaces used by _optimize_hyperparams. Each
# reaches well into the regularising side (small trees, large leaves, strong
# L2, small C), because with a Kish effective sample size of a few hundred
# paths that is where the optimum usually lies. Regularisation strengths are
# spaced on a log scale.
_PARAM_GRIDS = {
    "rf": {
        "n_estimators":     [200, 500],
        "max_depth":        [None, 4, 8, 16],
        "min_samples_leaf": [1, 5, 20, 50, 200],
        "max_features":     ["sqrt", 0.3, 0.6],
    },
    "gbm": {
        "n_estimators":     [100, 200, 400],
        "max_depth":        [2, 3, 5],
        "learning_rate":    [0.01, 0.03, 0.1, 0.3],
        "min_samples_leaf": [5, 20, 50, 200],
        "subsample":        [0.6, 0.8, 1.0],
    },
    "lgbm": {
        "n_estimators":      [100, 200, 400, 800],
        "num_leaves":        [4, 8, 15, 31, 63],
        "learning_rate":     [0.01, 0.03, 0.1],
        "min_child_samples": [10, 20, 50, 100, 300],
        "reg_lambda":        [0.0, 1.0, 10.0, 100.0],
        "colsample_bytree":  [0.3, 0.6, 1.0],
    },
    "logreg": {
        "C":        [float(c) for c in np.logspace(-4, 2, 13)],
        "l1_ratio": [0.0, 0.5, 1.0],
    },
    "gam": {
        "C":       [float(c) for c in np.logspace(-4, 1, 11)],
        "n_knots": [4, 6, 10],
    },
    "svm": {
        "C":     [float(c) for c in np.logspace(-2, 2, 9)],
        "gamma": ["scale", 0.001, 0.01, 0.1, 1.0],
    },
}

#: The 1-D search logreg and gam run on every training fold without
#: -optimize (tune_c): only the penalty C, over the C values of the full grid.
#: The best C moves by decades between interfaces: the data term is
#: sum(w_i * loss_i), and as the weighted reactive share goes from ~1e-3 at
#: the first interface to ~0.5 further out, that sum - and with it the C
#: giving the same effective penalty - changes by as much. On the L entry
#: data the GAM optimum fell from C ~ 1 to ~ 0.003 across the interfaces.
_TUNE_C_GRIDS = {m: {"C": _PARAM_GRIDS[m]["C"]} for m in ("logreg", "gam")}

#: Inner folds of the nested hyperparameter search.
_INNER_SPLITS = 3

#: Rounds without improvement of the held-out weighted log-loss before
#: LightGBM stops adding trees.
_EARLY_STOP_ROUNDS = 50


# Maximum training samples for SVM per fold.  SVM scales O(n²)–O(n³), so
# large datasets prevent convergence and make permutation importance useless.
# Stratified subsampling keeps class ratios intact while capping the cost.
_MAX_SVM_TRAIN = 50000
_MAX_SVM_ITER = 1000000

#: The GAM's spline basis has (n_knots + 1) columns per CV; capping its
#: training rows bounds that design matrix to a few hundred MB.
_MAX_GAM_TRAIN = 50000

#: Test rows per fold scored by the grouped permutation test, which predicts
#: groups x repeats times: a random subset, its weights kept, beyond this.
_MAX_PERM_ROWS = 10000


def _single_threaded_workers():
    """Context manager: joblib workers get one native thread each.

    Guards against the second layer of over-subscription. Even with every
    estimator's own ``n_jobs`` pinned to 1, each loky worker would otherwise
    start a full-width OpenBLAS/MKL/OpenMP pool of its own, so N workers on an
    N-core machine ask for N x N threads.

    Setting ``OMP_NUM_THREADS`` in the parent does not cover this: it reaches
    only OpenMP, while scikit-learn's own parallelism is joblib, and
    LightGBM's ``num_threads`` overrides the variable anyway.

    The backend has to be named explicitly - joblib rejects
    ``inner_max_num_threads`` otherwise - so "loky" is stated, which is the
    default these call sites would pick regardless. Only wrap process-based
    call sites in this: forcing loky would turn a nested thread-preferring
    ``Parallel`` (as in RandomForest's own fit) into process fan-out.
    """
    return joblib.parallel_config(backend="loky", inner_max_num_threads=1)


SHAP_DEVICE_CHOICES = ("auto", "gpu", "cpu")

#: Rows per GPU batch. TreeSHAP allocates per row x tree x feature, so this
#: bounds VRAM rather than host RAM; 8 GB cards want a few thousand at most.
_GPU_SHAP_BATCH = 2000


SVM_DEVICE_CHOICES = ("auto", "gpu", "cpu")


def _make_svc(device, **kw):
    """Build an RBF SVC on the GPU (cuML) when usable, else scikit-learn.

    The SVM path is dominated by ``permutation_importance``, which is
    predict-bound: measured at 192s on 22 CPU cores against 2.4s with cuML, a
    ~78x difference, with importance rankings agreeing to Spearman 0.9998.

    cuML's SVC accepts every parameter used here except ``probability``, which
    is dropped: cuML 26.8 rejects it outright, and 26.2 accepts it but the SVM
    path never calls ``predict_proba`` anyway - probabilities come from
    ``_platt_calibrate_oof``. ``decision_function`` is the one scoring method
    both versions provide. cuML also wants float32, so callers must pass
    arrays through ``_as_svm_array``.

    Returns (estimator, on_gpu).
    """
    if device != "cpu":
        try:
            from cuml.svm import SVC as cuSVC

            return cuSVC(**{k: v for k, v in kw.items() if k != "probability"}), True
        except Exception as exc:
            if device == "gpu":
                raise RuntimeError(
                    f"-svm-device gpu was requested but cuML is unusable: {exc}"
                ) from exc
            warnings.warn(
                f"cuML unavailable ({type(exc).__name__}: {exc}); fitting the SVM "
                "on the CPU. Pass -svm-device cpu to silence this.",
                stacklevel=2,
            )
    return SVC(**kw), False


def _as_svm_array(a, on_gpu):
    """cuML requires float32; scikit-learn is happy either way."""
    return np.ascontiguousarray(a, dtype=np.float32) if on_gpu else a


# ── weights and weighted metrics ──────────────────────────────────────────


def _kish_ess(w):
    """Kish effective sample size (sum w)^2 / sum w^2 of the finite, positive
    weights: how many equally weighted rows the weighted set is worth.

    WHAM weights of the plus paths span 5-7 decades, so a stage of ~7000
    paths is typically worth a few hundred; a class with an ESS of a few
    paths is dominated by those few, whatever its row count.
    """
    w = np.asarray(w, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if not len(w):
        return 0.0
    return float(w.sum() ** 2 / np.sum(w ** 2))


def _class_ess(y, w, unit=None):
    """Kish ESS of each class (0, 1), counted over independent units.

    `unit` labels rows that share one path (crossings of several interfaces,
    frames of one path): their weights are summed first, so a path sampled
    many times still counts as one. None: every row is its own unit.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    out = []
    for c in (0.0, 1.0):
        m = (y == c) & np.isfinite(w)
        if unit is None:
            out.append(_kish_ess(w[m]))
            continue
        _, inv = np.unique(np.asarray(unit)[m], return_inverse=True)
        out.append(_kish_ess(np.bincount(inv.reshape(-1), weights=w[m])) if m.any() else 0.0)
    return tuple(out)


def _wauc(y, score, w=None):
    """Weighted ROC AUC over the finite rows; NaN if a class is missing."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ok = np.isfinite(y) & np.isfinite(score) & np.isfinite(w)
    if len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], score[ok], sample_weight=w[ok]))


def _wlogloss(y, p, w=None, eps=1e-15):
    """Weighted mean log-loss of probabilities p over the finite rows; NaN
    without rows or weight. p is clipped to [eps, 1 - eps]."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(w)
    if not ok.any() or w[ok].sum() <= 0:
        return float("nan")
    q = np.clip(p[ok], eps, 1 - eps)
    ll = y[ok] * np.log(q) + (1 - y[ok]) * np.log1p(-q)
    return float(-np.sum(w[ok] * ll) / w[ok].sum())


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


def _platt_calibrate_oof(scores, y, n_splits=5, random_state=0, sample_weight=None):
    """Map out-of-fold decision scores to probabilities via Platt scaling.

    SVC only yields probabilities with ``probability=True``, which fits an
    internal 5-fold Platt calibration inside *every* SVM fit - measured at 5.5x
    the cost of the plain fit - and which cuML's SVC does not offer at all.
    Since Platt scaling is just a 1-D logistic map from decision score to
    probability, the same thing can be fitted once afterwards on the scores the
    k-fold loop already produces, for microseconds.

    The map is fitted *nested*: each block's probabilities come from a sigmoid
    fitted on the other blocks' scores. Fitting on all the scores and then
    judging calibration on those same scores would report the calibration of
    the map itself, which is optimistic by construction. With `sample_weight`
    (the WHAM weights) the sigmoid is fitted to the weighted distribution, so
    the probabilities are calibrated against it rather than against the rows.

    Measured against SVC(probability=True) on the same folds: Brier 0.1472 vs
    0.1472, ECE 0.0114 vs 0.0125, AUC 0.8689 vs 0.8690.

    Returns an array of probabilities, NaN where a score was missing or a
    calibration block was single-class.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    out = np.full(len(scores), np.nan)
    w_all = (np.ones(len(scores)) if sample_weight is None
             else np.asarray(sample_weight, dtype=float))

    usable = np.isfinite(scores) & np.isfinite(y) & np.isfinite(w_all)
    s, yy, w = scores[usable], y[usable].astype(int), w_all[usable]
    idx = np.flatnonzero(usable)
    if len(s) < 2 * n_splits or len(np.unique(yy)) < 2:
        warnings.warn(
            "Too few out-of-fold scores (or only one class) to calibrate the "
            "SVM probabilities; the calibration plot will be skipped.",
            stacklevel=2,
        )
        return out

    splitter = StratifiedKFold(
        n_splits=min(n_splits, np.bincount(yy).min()),
        shuffle=True, random_state=random_state,
    )
    for train, test in splitter.split(s.reshape(-1, 1), yy):
        if len(np.unique(yy[train])) < 2:
            continue
        sigmoid = LogisticRegression().fit(
            s[train].reshape(-1, 1), yy[train], sample_weight=w[train]
        )
        out[idx[test]] = sigmoid.predict_proba(s[test].reshape(-1, 1))[:, 1]
    return out


def _calibration_metrics(y_true, proba, n_bins=10, sample_weight=None):
    """Brier score and expected calibration error, or NaN if not computable.

    A number per interface scales where a reliability diagram per interface
    does not: with ~20 interfaces x 5 models there are too many plots to read,
    but a Brier column can be sorted.

    Brier is the mean squared error of the probabilities (lower is better, and
    it rewards sharpness as well as calibration). ECE is the average gap
    between predicted probability and observed frequency across ten equal
    bins of probability, which isolates calibration alone. With
    `sample_weight` both are averages over the weighted distribution: with
    WHAM weights that is the unbiased path ensemble, where the reactive share
    is 1e-3 or less, not the ~10-40% of the rows.
    """
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    w = (np.ones(len(y_true)) if sample_weight is None
         else np.asarray(sample_weight, dtype=float))
    ok = np.isfinite(y_true) & np.isfinite(proba) & np.isfinite(w) & (w > 0)
    if ok.sum() < n_bins or len(np.unique(y_true[ok])) < 2:
        return float("nan"), float("nan")

    t, p, w = y_true[ok].astype(int), proba[ok], w[ok]
    brier = float(np.average((p - t) ** 2, weights=w))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bins (lo, hi], with p == 0 in the first one
    b = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, n_bins - 1)
    W = w.sum()
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            wk = w[m]
            ece += wk.sum() / W * abs(np.average(t[m], weights=wk) - np.average(p[m], weights=wk))
    return brier, float(ece)


def _brier_skill(y_true, proba, sample_weight=None):
    """Brier skill score against always predicting the (weighted) prevalence.

    Returns (skill, reference Brier, prevalence). Skill 0 is no better than
    the prior, negative is worse: a model can have a fine AUC and a Brier of
    0.02 while the prior alone scores 0.003, which a Brier on its own hides.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    y, p, w = y[ok], p[ok], w[ok]
    prev = float(np.average(y, weights=w))
    ref = prev * (1.0 - prev)
    brier = float(np.average((p - y) ** 2, weights=w))
    skill = 1.0 - brier / ref if ref > 0 else float("nan")
    return float(skill), float(ref), prev


# ── representation: scaling, the GAM, noise and correlated groups ─────────


def _resolve_scaler(kind, model_type):
    """The scaler a model gets under -scaler `kind`.

    'auto' picks a quantile map to a normal distribution for the models whose
    fit depends on feature scale (logreg, SVM): the contact and distance CVs
    are zero-inflated with skewness 2-10, and a z-score leaves their outliers
    dominating the penalty and the kernel. Trees are invariant to any
    monotone map, and the GAM brings its own quantile map, so they get none.
    """
    if kind not in SCALER_CHOICES:
        raise ValueError(f"scaler {kind!r} not in {SCALER_CHOICES}")
    if kind != "auto":
        return kind
    return "quantile" if model_type in ("logreg", "svm") else "none"


def _make_scaler(kind, n_rows, random_state=0):
    """An unfitted transformer for `kind` (see SCALER_CHOICES), or None.

    Always fitted on the training rows of one fold only."""
    if kind == "none":
        return None
    if kind == "standard":
        return StandardScaler()
    if kind == "quantile":
        return QuantileTransformer(
            output_distribution="normal",
            n_quantiles=int(max(2, min(1000, n_rows))),
            random_state=random_state,
        )
    if kind == "power":
        return PowerTransformer(method="yeo-johnson", standardize=True)
    raise ValueError(f"no scaler {kind!r}; choose from {SCALER_CHOICES}")


class _SplineGAM(ClassifierMixin, BaseEstimator):
    """Additive logistic model: logit p = b + sum_j f_j(x_j).

    Each f_j is a cubic B-spline in the quantile of x_j, fitted with an L2
    penalty (C, as in LogisticRegression). Built from scikit-learn parts:
    QuantileTransformer(uniform) -> SplineTransformer -> LogisticRegression.
    The quantile map puts the knots where the data is, which matters for the
    zero-inflated contact CVs, and makes the fit invariant to monotone
    rescaling of a CV.

    An additive model is its own explanation: the exact (interventional)
    SHAP value of CV j is f_j(x_j) minus its mean over the background data,
    and the dependence plot of a CV is its shape function f_j. It sits
    between logistic regression (linear in each CV) and boosted trees (any
    interaction): if it matches LightGBM, interactions are not needed.
    """

    def __init__(self, n_knots=6, degree=3, C=1.0, max_iter=2000, random_state=None):
        self.n_knots = n_knots
        self.degree = degree
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.quantile_ = QuantileTransformer(
            output_distribution="uniform",
            n_quantiles=int(max(2, min(1000, len(X)))),
            random_state=self.random_state,
        ).fit(X)
        U = self.quantile_.transform(X)
        self.spline_ = SplineTransformer(
            n_knots=self.n_knots, degree=self.degree, knots="uniform",
            extrapolation="constant", include_bias=False,
        ).fit(U)
        B = self.spline_.transform(U)
        self.n_basis_ = B.shape[1] // X.shape[1]
        self.logreg_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(
            B, y, sample_weight=sample_weight
        )
        self.classes_ = self.logreg_.classes_
        return self

    def _basis(self, X):
        return self.spline_.transform(self.quantile_.transform(np.asarray(X, dtype=float)))

    def _chunked(self, fn, X, chunk=20000):
        X = np.asarray(X, dtype=float)
        if len(X) <= chunk:
            return fn(X)
        return np.concatenate([fn(X[i:i + chunk]) for i in range(0, len(X), chunk)])

    def decision_function(self, X):
        return self._chunked(lambda A: self.logreg_.decision_function(self._basis(A)), X)

    def predict_proba(self, X):
        return self._chunked(lambda A: self.logreg_.predict_proba(self._basis(A)), X)

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def contributions(self, X):
        """(N, F) additive log-odds term f_j(x_j) of every CV."""
        coef = self.logreg_.coef_.ravel()

        def one(A):
            B = self._basis(A)
            return (B * coef).reshape(len(A), self.n_features_in_, self.n_basis_).sum(axis=2)

        return self._chunked(one, X)


def _add_noise_features(X, names, groups, seed=0, block=False):
    """X with noise_gauss appended (and noise_block if `block`), and the
    extended names.

    noise_gauss is standard normal per row. noise_block is standard normal per
    fold group (per row if `groups` is None), so it can be learnt only by
    recognising which block of the run a row came from - the out-of-fold
    SHAP of a model that leans on it measures memorised run structure.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(X)
    cols, new = [rng.standard_normal(n)], [NOISE_NAMES[0]]
    if block:
        if groups is None:
            cols.append(rng.standard_normal(n))
        else:
            _, inv = np.unique(np.asarray(groups), return_inverse=True)
            inv = inv.reshape(-1)
            cols.append(rng.standard_normal(int(inv.max()) + 1 if n else 0)[inv])
        new.append(NOISE_NAMES[1])
    return np.column_stack([X, *cols]), list(names) + new


def _correlated_groups(X, names, threshold=0.8, max_rows=20000, seed=0):
    """Groups of CVs whose pairwise |Spearman rho| is at least `threshold`.

    Complete-linkage clustering on 1 - |rho|, cut at 1 - threshold, so every
    pair inside a group meets the threshold. Correlated CVs share one
    importance between them in SHAP and in permutation tests alike (a model
    can use either), so a CV can rank low while its group matters; the group
    sums and the joint permutation in shap-ml put that back together. Noise
    features and constant columns end up on their own.

    Returns a list of index lists covering every column once, ordered by
    their first member. threshold <= 0 or >= 1 gives one group per column.
    """
    X = np.asarray(X, dtype=float)
    F = X.shape[1]
    if not 0 < threshold < 1 or F < 2:
        return [[j] for j in range(F)]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import rankdata

    ok = np.all(np.isfinite(X), axis=1)
    Xs = X[ok]
    if len(Xs) > max_rows:
        Xs = Xs[np.random.default_rng(seed).choice(len(Xs), max_rows, replace=False)]
    if len(Xs) < 3:
        return [[j] for j in range(F)]
    R = np.column_stack([rankdata(Xs[:, j]) for j in range(F)])
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(R, rowvar=False)
    D = 1.0 - np.abs(np.nan_to_num(rho, nan=0.0))
    noise = [j for j, n in enumerate(names) if n in NOISE_NAMES]
    D[noise, :] = 1.0
    D[:, noise] = 1.0
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2.0, 0.0, 1.0)
    labels = fcluster(
        linkage(squareform(D, checks=False), method="complete"),
        t=1.0 - threshold, criterion="distance",
    )
    groups = {}
    for j, lab in enumerate(labels):
        groups.setdefault(lab, []).append(j)
    return sorted(groups.values(), key=lambda g: g[0])


def _group_label(members, names):
    """'first_member' or 'first_member +k' for a group of column indices."""
    head = names[members[0]]
    return head if len(members) == 1 else f"{head} +{len(members) - 1}"


# ── SHAP ──────────────────────────────────────────────────────────────────


def _positive_class_shap(sv):
    """Normalise a SHAP result to a (N, N_features) positive-class array.

    Older shap returns a [class0, class1] list, newer shap one (N, F, 2) array.
    """
    if isinstance(sv, list):
        return sv[1]
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def _gpu_shap_values(model, X_test):
    """CUDA TreeSHAP over X_test, batched to bound VRAM.

    shap ships a GPU implementation of the same Tree SHAP algorithm, and it
    dominates the runtime of a fold: explaining is far more expensive than
    fitting, and the CPU explainer is single-threaded per row. Measured on a
    300-tree forest it returned attributions identical to the CPU explainer to
    ~1e-6 (float32 vs float64) while running ~4x faster.

    Raises if no usable CUDA device or shap GPU build is present; callers
    decide whether to fall back.
    """
    explainer = shap.explainers.GPUTree(model, data=None)
    out = []
    for start in range(0, len(X_test), _GPU_SHAP_BATCH):
        batch = X_test[start:start + _GPU_SHAP_BATCH]
        out.append(_positive_class_shap(
            explainer.shap_values(batch, check_additivity=False)
        ))
    return np.concatenate(out, axis=0) if len(out) > 1 else out[0]


def _chunk_shap_values(model, X_chunk):
    """SHAP values for one chunk of rows, normalised to the positive class.

    check_additivity=False: RandomForest is fit with WHAM sample_weight,
    whose dynamic range across paths can span many orders of magnitude;
    combined with the recursive Tree SHAP algorithm, this occasionally
    triggers float precision artefacts that fail shap's strict per-sample
    additivity check on an individual row even though the attributions are
    otherwise fine. shap's own warning recommends disabling the check
    rather than the much slower feature_perturbation='interventional' mode.
    """
    return _positive_class_shap(
        shap.TreeExplainer(model).shap_values(X_chunk, check_additivity=False)
    )


def _parallel_shap_values(model, X_test, n_jobs, device="auto"):
    """SHAP values for X_test, on the GPU if one is usable, else across cores.

    shap.TreeExplainer has no n_jobs/threading knob of its own (it calls
    straight into a single-threaded C extension for sklearn models), so for
    a non-trivial test set it is by far the slowest part of each fold - much
    slower than fitting the forest itself, which sklearn already
    parallelises via n_jobs. Splitting rows into independent chunks (SHAP
    values per row don't depend on other rows, given the fitted model) and
    explaining each chunk in its own process is the only way to use more
    than one core here.

    A CUDA device replaces that fan-out rather than adding to it: one GPU
    beats the multi-core CPU path, and running N worker processes against a
    single card would only make them contend for it and for its memory.

    `device` is "auto" (GPU when usable, otherwise CPU), "gpu" (fail if not)
    or "cpu".
    """
    # A DataFrame reaches here only from the LightGBM path, where shap's GPU
    # TreeSHAP warns that categorical features are unsupported and results may
    # be wrong. LightGBM explains in milliseconds anyway, so that case simply
    # stays on the CPU rather than being made to work.
    gpu_eligible = device != "cpu" and not isinstance(X_test, pd.DataFrame)
    if gpu_eligible:
        try:
            return _gpu_shap_values(model, X_test)
        except Exception as exc:
            if device == "gpu":
                raise RuntimeError(
                    f"-shap-device gpu was requested but GPU TreeSHAP failed: {exc}"
                ) from exc
            warnings.warn(
                f"GPU TreeSHAP unavailable ({type(exc).__name__}: {exc}); "
                "falling back to the CPU explainer. Pass -shap-device cpu to "
                "silence this.",
                stacklevel=2,
            )
    elif device == "gpu" and isinstance(X_test, pd.DataFrame):
        warnings.warn(
            "-shap-device gpu ignored for this model: shap's GPU TreeSHAP does "
            "not support the categorical/DataFrame input LightGBM is given.",
            stacklevel=2,
        )

    n_jobs_eff = joblib.effective_n_jobs(n_jobs)
    if n_jobs_eff <= 1 or len(X_test) < 2 * n_jobs_eff:
        return _chunk_shap_values(model, X_test)

    chunks = [c for c in np.array_split(X_test, n_jobs_eff) if len(c)]
    with _single_threaded_workers():
        results = Parallel(n_jobs=n_jobs_eff)(
            delayed(_chunk_shap_values)(model, c) for c in chunks
        )
    return np.concatenate(results, axis=0)


def _linear_shap_values(model, X_train, X_test, sample_weight=None):
    """Exact SHAP values of a linear model in the log-odds: coef_j (x_j - mu_j).

    mu is the (weighted) mean of the training rows, the background
    distribution. This is what shap.LinearExplainer with an Independent
    masker computes, without its default subsampling of the background to
    100 rows; with WHAM `sample_weight` the background is the unbiased path
    ensemble rather than the rows, so the values average to zero over it.
    """
    coef = np.asarray(model.coef_, dtype=float).reshape(-1)
    mu = np.average(np.asarray(X_train, dtype=float), axis=0, weights=sample_weight)
    return (np.asarray(X_test, dtype=float) - mu) * coef


def _gam_shap_values(model, X_train, X_test, sample_weight=None):
    """Exact SHAP values of a _SplineGAM: f_j(x_j) minus its (weighted) mean
    over the training rows."""
    ref = np.average(model.contributions(X_train), axis=0, weights=sample_weight)
    return model.contributions(X_test) - ref


# ── building and fitting one model ────────────────────────────────────────


def _lgbm_min_child(n_train):
    """LightGBM's default leaf size here: 20 rows, or 0.5% of the training
    rows if that is more. LightGBM's own default of 20 lets a 31-leaf tree
    isolate a handful of heavily weighted paths at ~10^5 rows."""
    return int(max(20, 0.005 * n_train)) if n_train else 20


def _build_model(model_type, *, n_estimators=300, n_jobs=-1, random_state=0,
                 svm_device="auto", params=None, n_train=None):
    """An unfitted model with this package's defaults, overridden by `params`.

    Returns (model, on_gpu); on_gpu is True only for a cuML SVM.

    LightGBM's defaults are regularised: 15 leaves, at least
    _lgbm_min_child(n_train) rows per leaf, row and column subsampling, L2 on
    the leaf values and a learning rate of 0.05. With the default early
    stopping, n_estimators is the most trees it may use.
    """
    params = dict(params or {})
    if model_type == "rf":
        kw = dict(n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)
        return RandomForestClassifier(**{**kw, **params}), False
    if model_type == "gbm":
        kw = dict(n_estimators=n_estimators, random_state=random_state)
        return GradientBoostingClassifier(**{**kw, **params}), False
    if model_type == "lgbm":
        kw = dict(
            n_estimators=n_estimators, learning_rate=0.05, num_leaves=15,
            min_child_samples=_lgbm_min_child(n_train), subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=random_state, n_jobs=n_jobs, verbose=-1,
        )
        return lgb.LGBMClassifier(**{**kw, **params}), False
    if model_type == "logreg":
        # LogisticRegression ignores n_jobs since scikit-learn 1.8 (and warns).
        kw = dict(C=1.0, l1_ratio=0.0, max_iter=2000, random_state=random_state)
        kw.update(params)
        if kw["l1_ratio"] > 0:
            kw["solver"] = "saga"   # the only solver with an L1 part
        return LogisticRegression(**kw), False
    if model_type == "gam":
        kw = dict(n_knots=6, C=1.0, random_state=random_state)
        return _SplineGAM(**{**kw, **params}), False
    if model_type == "svm":
        # probability=False: SVC's internal Platt calibration costs ~5.5x the
        # plain fit, and the same map is recovered afterwards from the
        # out-of-fold decision scores by _platt_calibrate_oof. No class
        # balancing: the WHAM weights already define the class balance, and
        # re-weighting the classes on top of them would move the decision
        # function away from the weighted distribution.
        kw = dict(kernel="rbf", C=1.0, gamma="scale", probability=False,
                  max_iter=_MAX_SVM_ITER, random_state=random_state)
        return _make_svc(svm_device, **{**kw, **params})
    raise ValueError(f"model_type {model_type!r} not in {MODEL_CHOICES}")


def _model_input(model_type, X, names, on_gpu=False):
    """X as the model takes it: a DataFrame for LightGBM (named features),
    float32 for a cuML SVM, the array itself otherwise."""
    if model_type == "lgbm":
        return pd.DataFrame(np.asarray(X), columns=list(names))
    if model_type == "svm":
        return _as_svm_array(X, on_gpu)
    return X


def _take(X, rows):
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


def _score(model, model_type, X):
    """Ranking score: decision function for the SVM, P(y = 1) otherwise."""
    if model_type == "svm":
        return np.asarray(model.decision_function(X), dtype=float).ravel()
    return np.asarray(model.predict_proba(X), dtype=float)[:, 1]


def _inner_holdout(y, groups, random_state, n_parts=5):
    """One grouped, stratified split of a training set into (train, valid),
    about 4:1, or None if a class has too few rows or groups for it."""
    y = np.asarray(y)
    dummy = np.zeros(len(y))
    if groups is not None:
        groups = np.asarray(groups)
        n_g = min(len(np.unique(groups[y == c])) for c in (0, 1))
        k = min(n_parts, n_g)
        if k < 2:
            return None
        tr, va = next(StratifiedGroupKFold(k, shuffle=True, random_state=random_state)
                      .split(dummy, y, groups))
    else:
        k = min(n_parts, int(min(np.sum(y == 0), np.sum(y == 1))))
        if k < 2:
            return None
        tr, va = next(StratifiedKFold(k, shuffle=True, random_state=random_state)
                      .split(dummy, y))
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
        return None
    return tr, va


def _fit_lgbm_early_stopped(model, X, y, w, groups, random_state):
    """Fit LightGBM with the number of trees chosen by early stopping.

    A grouped fifth of the training rows is held out; trees are added until
    the weighted log-loss there has not improved for _EARLY_STOP_ROUNDS
    rounds; then the model is refitted on all the training rows with the best
    number of trees. The test fold is never touched. Returns (model, trees).
    """
    split = _inner_holdout(y, groups, random_state)
    if split is None:
        return model.fit(X, y, sample_weight=w), None
    tr, va = split
    probe = clone(model).fit(
        _take(X, tr), y[tr], sample_weight=w[tr],
        eval_set=[(_take(X, va), y[va])], eval_sample_weight=[w[va]],
        callbacks=[lgb.early_stopping(_EARLY_STOP_ROUNDS, first_metric_only=True,
                                      verbose=False)],
    )
    best = int(probe.best_iteration_ or model.get_params()["n_estimators"])
    best = max(best, 1)
    final = clone(model).set_params(n_estimators=best)
    return final.fit(X, y, sample_weight=w), best


def _fit_model(model, model_type, X, y, w, *, groups=None, on_gpu=False,
               early_stopping=False, random_state=0):
    """Fit `model` on one training set.

    The SVM and the GAM are fitted on a stratified subsample of at most
    _MAX_SVM_TRAIN / _MAX_GAM_TRAIN rows. Uniform row sampling keeps the
    weighted distribution unbiased: each kept row keeps its weight.

    Returns (model, rows, n_trees): rows are the training rows used (None:
    all), n_trees the early-stopped LightGBM size (None otherwise).
    """
    rows = None
    cap = {"svm": _MAX_SVM_TRAIN, "gam": _MAX_GAM_TRAIN}.get(model_type)
    if cap is not None and len(y) > cap:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=cap, random_state=random_state)
        rows = np.sort(next(sss.split(np.zeros(len(y)), y))[0])
        X, y, w = _take(X, rows), y[rows], w[rows]
        groups = None if groups is None else np.asarray(groups)[rows]
    if model_type == "svm":
        model.fit(X, _as_svm_array(y, on_gpu), sample_weight=_as_svm_array(w, on_gpu))
        return model, rows, None
    if model_type == "lgbm" and early_stopping:
        model, best = _fit_lgbm_early_stopped(model, X, y, w, groups, random_state)
        return model, rows, best
    model.fit(X, y, sample_weight=w)
    return model, rows, None


def _fold_splitter(groups, n_splits, random_state):
    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _inner_split_possible(y, groups, k):
    """Whether each class has at least k rows (k fold groups, if grouped),
    so a k-fold inner search can see both classes in every fold."""
    y = np.asarray(y)
    if groups is None:
        return min(int(np.sum(y == 0)), int(np.sum(y == 1))) >= k
    groups = np.asarray(groups)
    return min(len(np.unique(groups[y == c])) for c in (0, 1)) >= k


# ── nested hyperparameter search ──────────────────────────────────────────


def _search_task(model_type, params, X, y, w, tr, va, scaler_kind, n_estimators,
                 random_state, svm_device, names):
    """One candidate on one inner fold: (validation AUC, training AUC,
    validation log-loss, training log-loss, validation scores), all
    weighted; the log-losses are NaN for the SVM, which has no
    probabilities, and the scores are kept so the search can pool the inner
    folds. The scaler is fitted on the inner training rows only, and the
    estimator is single-threaded: the search owns the parallelism."""
    try:
        Xtr, Xva = X[tr], X[va]
        tf = _make_scaler(scaler_kind, len(tr), random_state)
        if tf is not None:
            tf.fit(Xtr)
            Xtr, Xva = tf.transform(Xtr), tf.transform(Xva)
        model, on_gpu = _build_model(
            model_type, n_estimators=n_estimators, n_jobs=1,
            random_state=random_state, svm_device=svm_device, params=params,
            n_train=len(tr),
        )
        Xtr_in = _model_input(model_type, Xtr, names, on_gpu)
        Xva_in = _model_input(model_type, Xva, names, on_gpu)
        model, rows, _ = _fit_model(model, model_type, Xtr_in, y[tr], w[tr],
                                    on_gpu=on_gpu, random_state=random_state)
        sub = slice(None) if rows is None else rows
        s_va = _score(model, model_type, Xva_in)
        s_tr = _score(model, model_type, _take(Xtr_in, sub))
        y_tr, w_tr = y[tr][sub], w[tr][sub]
        loss_va = loss_tr = float("nan")
        if model_type != "svm":
            loss_va, loss_tr = _wlogloss(y[va], s_va, w[va]), _wlogloss(y_tr, s_tr, w_tr)
        return (_wauc(y[va], s_va, w[va]), _wauc(y_tr, s_tr, w_tr), loss_va, loss_tr,
                np.asarray(s_va, dtype=float))
    except Exception as exc:  # noqa: BLE001 - a failed candidate scores NaN
        warnings.warn(f"hyperparameter candidate {params} failed: {exc}", stacklevel=2)
        return (float("nan"),) * 4 + (np.full(len(va), np.nan),)


def _distance_from_default_c(params):
    """|log10 C| of a candidate (0 without a C): the tie-break of the search."""
    c = params.get("C")
    if not isinstance(c, (int, float)) or isinstance(c, bool) or c <= 0:
        return 0.0
    return abs(math.log10(c))


def _optimize_hyperparams(
    model_type, X_f, y_f, sw, groups_f,
    n_splits, n_jobs, random_state, n_iter, svm_device="auto",
    scaler="auto", n_estimators=300, feature_names=None, verbose=True, grid=None,
):
    """Random search over `grid` (default _PARAM_GRIDS[model_type]) on the
    rows given; with n_iter at least the grid size, every point is scored.

    _model_shap_kfold calls this on each outer training fold separately, so
    the reported AUC and SHAP values come from rows the search never saw
    (nested cross-validation). Within it, `n_splits` grouped inner folds
    score each candidate, with the scaler refitted inside every inner fold.

    The candidate chosen has the highest weighted AUC of the inner
    out-of-fold scores pooled over the inner folds - the metric the outer
    loop reports. The mean of per-fold AUCs cannot choose a penalty:
    shrinking every coefficient by one factor leaves the ranking inside a
    fold as it was, so it drifts to an extreme C whose predictions all sit
    near each fold's prevalence, and pooling the folds then ranks rows by
    which fold they came from (a planted test: pooled AUC 0.81 -> 0.69).
    Pooling sees that. Weighted log-loss does too, but at a weighted
    reactive share of 1e-3 it is barely below that of predicting the
    prevalence, set by a few heavy paths, and on the L entry data it chose
    C ~ 0.01 and cost 0.01-0.03 AUC; it is recorded, not used. Ties go to
    the candidate with C nearest 1.

    Returns (best_params, table): table holds one dict per candidate with its
    params; the pooled inner AUC (val_pooled, the criterion); the mean and
    SD of the per-fold validation AUC (val_mean, val_sd) and the mean
    training AUC (train_mean); and the mean validation and training
    log-loss (val_loss, train_loss), NaN for the SVM.
    """
    grid = _PARAM_GRIDS[model_type] if grid is None else grid
    n_combos = math.prod(len(v) for v in grid.values())
    candidates = list(ParameterSampler(grid, n_iter=min(n_iter, n_combos),
                                       random_state=random_state))
    X_f = np.asarray(X_f, dtype=float)
    y_f = np.asarray(y_f, dtype=float)
    names = list(feature_names) if feature_names is not None else [
        f"f{j}" for j in range(X_f.shape[1])]
    splitter = _fold_splitter(groups_f, n_splits, random_state)
    folds = list(splitter.split(X_f, y_f, groups_f) if groups_f is not None
                 else splitter.split(X_f, y_f))
    kind = _resolve_scaler(scaler, model_type)

    # The search runs n_jobs candidate fits at once, so each estimator inside
    # it is built with n_jobs=1. Passing n_jobs to both multiplies them:
    # 28 workers x RF(n_jobs=28) is 784 workers on a 28-core box, which
    # thrashes rather than scales. OMP_NUM_THREADS does not bound this -
    # scikit-learn's n_jobs is joblib, not OpenMP, and LightGBM's n_jobs maps
    # to num_threads, which overrides OMP_NUM_THREADS outright. The guard
    # below pins the native thread pools inside each worker as well.
    tasks = [
        delayed(_search_task)(model_type, params, X_f, y_f, sw, tr, va, kind,
                              n_estimators, random_state, svm_device, names)
        for params in candidates for tr, va in folds
    ]
    with _single_threaded_workers():
        scores = Parallel(n_jobs=n_jobs)(tasks)

    def _mean(a):
        return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan

    k = len(folds)
    va_all = np.concatenate([va for _, va in folds])
    sw_f = np.ones(len(y_f)) if sw is None else np.asarray(sw, dtype=float)
    table = []
    for c, params in enumerate(candidates):
        res = scores[c * k:(c + 1) * k]
        s = np.array([r[:4] for r in res], dtype=float).reshape(k, 4)
        pooled = np.concatenate([r[4] for r in res])
        table.append({
            "params": params,
            "val_pooled": _wauc(y_f[va_all], pooled, sw_f[va_all]),
            "val_mean": _mean(s[:, 0]),
            "val_sd": float(np.nanstd(s[:, 0])) if np.isfinite(s[:, 0]).any() else np.nan,
            "train_mean": _mean(s[:, 1]),
            "val_loss": _mean(s[:, 2]),
            "train_loss": _mean(s[:, 3]),
        })
    crit = np.array([t["val_pooled"] for t in table])
    best_i = 0
    if np.isfinite(crit).any():
        # A flat curve (one CV that separates perfectly, at every C) is a
        # tie; take the C nearest the default 1 then, not the first candidate.
        top = np.nanmax(crit)
        ties = [i for i, v in enumerate(crit) if np.isfinite(v) and v >= top - 1e-9]
        best_i = min(ties, key=lambda i: _distance_from_default_c(table[i]["params"]))
    best = table[best_i]
    if verbose:
        print(
            f"  search ({len(candidates)} candidates x {k} inner folds): best pooled inner AUC "
            f"{best['val_pooled']:.4f} (per fold {best['val_mean']:.4f}, train "
            f"{best['train_mean']:.4f})  params = {best['params']}"
        )
    return dict(best["params"]), table


def _grid_edge_hits(hpo):
    """(parameter, value, folds) where the value chosen is at the end of its
    full numeric search grid (three or more values): the optimum may lie
    beyond it, and the grid should be widened."""
    hits = {}
    for h in hpo:
        for key, value in h["best"].items():
            grid = [v for v in h.get("grid", {}).get(key, [])
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(grid) < 3 or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if value in (min(grid), max(grid)):
                hits.setdefault((key, value), []).append(h["fold"] + 1)
    return [(k, v, folds) for (k, v), folds in sorted(hits.items(), key=str)]


def _sort_key(v):
    if v is None:
        return (0, 0.0, "")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (1, float(v), "")
    return (2, 0.0, str(v))


# ── grouped permutation importance ────────────────────────────────────────


def _additive_terms(model, model_type, X):
    """(terms, log_odds) for a model whose log-odds is an intercept plus one
    term per column - logreg (coef_j x_j) and the GAM (f_j(x_j)) - with
    terms (N, F) and log_odds = intercept + terms.sum(1); None for others."""
    X = np.asarray(X, dtype=float)
    if model_type == "logreg":
        terms = X * model.coef_.ravel()
        b = float(np.ravel(model.intercept_)[0])
    elif model_type == "gam":
        terms = model.contributions(X)
        b = float(np.ravel(model.logreg_.intercept_)[0])
    else:
        return None
    return terms, terms.sum(axis=1) + b


def _grouped_permutation(model, model_type, X_test, y, w, col_groups, repeats,
                         rng, names, on_gpu=False):
    """Drop in weighted held-out AUC when a group's columns are permuted
    together (one row permutation for all of them), per group.

    Permuting a single CV of a correlated pair barely hurts - the model
    still has its partner - so single-CV importances understate both; the
    joint permutation measures what the group as a whole carries. At most
    _MAX_PERM_ROWS test rows are used, drawn at random.

    For the additive models (logreg, gam) the permuted log-odds is exact
    without predicting again: permuting a group's columns only moves its
    terms between rows, s_perm = s - T_g + T_g[perm]. AUC depends on the
    ranking alone, so log-odds and probability give the same numbers.
    """
    X_test = np.asarray(X_test)
    y, w = np.asarray(y), np.asarray(w)
    if len(X_test) > _MAX_PERM_ROWS:
        keep = np.sort(rng.choice(len(X_test), _MAX_PERM_ROWS, replace=False))
        X_test, y, w = X_test[keep], y[keep], w[keep]
    additive = _additive_terms(model, model_type, X_test)
    if additive is not None:
        terms, s0 = additive
        base = _wauc(y, s0, w)
    else:
        base = _wauc(y, _score(model, model_type, _model_input(model_type, X_test, names, on_gpu)), w)
    out = np.full(len(col_groups), np.nan)
    for g, cols in enumerate(col_groups):
        if not cols:
            out[g] = 0.0
            continue
        part = terms[:, cols].sum(axis=1) if additive is not None else None
        drops = []
        for _ in range(repeats):
            perm = rng.permutation(len(X_test))
            if additive is not None:
                s = s0 - part + part[perm]
            else:
                Xp = X_test.copy()
                Xp[:, cols] = X_test[perm][:, cols]
                s = _score(model, model_type, _model_input(model_type, Xp, names, on_gpu))
            drops.append(base - _wauc(y, s, w))
        out[g] = float(np.nanmean(drops)) if np.isfinite(drops).any() else np.nan
    return out


# ── the k-fold loop ───────────────────────────────────────────────────────


class KFoldResult(tuple):
    """What _model_shap_kfold returns: the 6-tuple

        (shap_values, mean_abs_shap, fold_auc, fold_roc, oof_true, oof_proba)

    so existing unpacking keeps working, with more as attributes:

    fold_train_auc  : (n_splits,) weighted AUC of each fold model on the rows
                      it was trained on (in-sample, so ~1 for a random forest).
    weights         : (N,) the weights used, rescaled to mean 1; NaN for
                      dropped rows.
    groups          : (N,) fold groups, or None.
    oof_score       : (N,) the out-of-fold ranking score (decision function
                      for the SVM, else equal to oof_proba).
    fold_importance : (n_splits, F) weighted mean |SHAP| (SVM: permutation
                      importance) of each fold's test rows; NaN if not explained.
    hpo             : one {"fold", "best", "table", "grid"} dict per fold that
                      ran an inner search (-optimize, or logreg/gam's C).
    feature_groups  : the column groups of the grouped permutation, or None.
    group_perm, group_perm_sd : (G,) mean and SD over the folds of the drop in
                      weighted AUC when a group is permuted; None if not run.
    units           : what the importances are measured in.
    constant        : names of the constant columns left out of the fit.
    n_trees         : early-stopped LightGBM sizes, one per fold.
    """

    def __new__(cls, values, **extra):
        obj = super().__new__(cls, values)
        obj.__dict__.update(extra)
        return obj


def _subsample_train(train_idx, y, groups, fraction, rng):
    """A random `fraction` of the training rows - whole fold groups when there
    are groups - keeping both classes (for the learning curve)."""
    if fraction >= 1.0:
        return train_idx
    if groups is not None:
        g = groups[train_idx]
        ug = np.unique(g)
        k = max(1, int(round(fraction * len(ug))))
        for _ in range(50):
            pick = rng.choice(ug, size=k, replace=False)
            sub = train_idx[np.isin(g, pick)]
            if len(np.unique(y[sub])) == 2:
                return sub
        return train_idx
    out = []
    for c in (0.0, 1.0):
        idx = train_idx[y[train_idx] == c]
        if len(idx):
            out.append(rng.choice(idx, size=max(1, int(round(fraction * len(idx)))),
                                  replace=False))
    return np.sort(np.concatenate(out))


def _model_shap_kfold(
    X,
    y,
    feature_names,
    model_type="rf",
    sample_weight=None,
    n_splits=5,
    n_estimators=300,
    n_jobs=-1,
    random_state=0,
    groups=None,
    optimize=False,
    n_search_iter=20,
    shap_device="auto",
    svm_device="auto",
    explain=True,
    scaler="auto",
    feature_groups=None,
    perm_repeats=0,
    early_stopping=True,
    train_fraction=1.0,
    verbose=True,
    tune_c=True,
):
    """Stratified (group) k-fold CV with SHAP explanation.

    For each fold: fit the scaler on the training rows only, fit the
    classifier with the (WHAM) weights, score the held-out rows and explain
    them. All folds are pooled back into arrays aligned with the input rows.

    model_type choices (MODEL_CHOICES):
      "logreg" — LogisticRegression (L2, or elastic net under -optimize);
                  exact linear SHAP in log-odds.
      "gam"    — _SplineGAM, an additive spline logistic model; exact SHAP
                  from its shape functions, in log-odds.
      "lgbm"   — LightGBM with regularised defaults and early stopping on a
                  grouped part of the training rows; TreeSHAP in log-odds.
      "rf"     — RandomForestClassifier; TreeSHAP in probability, parallelised
                  by splitting test rows across processes or on the GPU.
      "gbm"    — GradientBoostingClassifier; TreeSHAP in log-odds.
      "svm"    — RBF SVC; no SHAP, permutation importance (drop in weighted
                  AUC) instead, probabilities by out-of-fold Platt scaling.

    Parameters
    ----------
    X             : (N_samples, N_features) CV values.
    y             : (N_samples,) binary labels (1 = reactive, 0 = non-reactive).
    feature_names : length N_features CV names.
    model_type    : one of MODEL_CHOICES.
    sample_weight : optional (N_samples,) WHAM path weights, at any overall
                    scale; rescaled internally to mean 1 over the finite rows.
                    Used for fitting and for every metric and average.
    n_splits      : number of stratified CV folds.
    n_estimators  : trees for RF / GBM; for LightGBM the most it may use.
    n_jobs        : CPU cores for RF / LGBM / SHAP / the search; -1 = all.
    random_state  : seed for the fold splitter and the model.
    groups        : optional (N_samples,) fold groups (blocks of paths); rows
                    of one group always fall in the same fold.
    optimize      : nested random hyperparameter search inside each outer
                    training fold (see _optimize_hyperparams).
    n_search_iter : number of random configurations the search evaluates.
    tune_c        : without `optimize`, logreg and gam still choose their
                    penalty C on grouped inner folds of each training fold
                    (_TUNE_C_GRIDS); the other models keep their defaults.
                    Either search is skipped, with defaults, when a class
                    has fewer than _INNER_SPLITS groups in a training fold.
    explain       : False skips SHAP / permutation importance (the costly part)
                    and the ranking printout, for runs whose AUC alone is wanted;
                    shap_values is then None and mean_abs_shap all NaN.
    scaler        : see SCALER_CHOICES and _resolve_scaler.
    feature_groups: list of column-index lists for the grouped permutation
                    test, run on each test fold with `perm_repeats` repeats.
    early_stopping: LightGBM picks its number of trees on held-out training
                    rows (off under `optimize`, which searches it instead).
    train_fraction: train on this fraction of each training fold's groups
                    (learning curve); the test folds are unchanged.

    Returns
    -------
    A KFoldResult: the tuple
    shap_values   : (N_samples, N_features) OOF SHAP values (reactive class);
                    NaN for rows dropped as non-finite.
    mean_abs_shap : (N_features,) weighted mean |SHAP| over the OOF rows.
    fold_auc      : (n_splits,) weighted held-out ROC AUC per fold.
    fold_roc      : list of weighted (fpr, tpr, auc) for folds with both classes.
    oof_true      : (N_samples,) true binary labels, NaN for dropped rows.
    oof_proba     : (N_samples,) OOF predicted reactive probability, NaN for
                    dropped rows.
    with the attributes listed on KFoldResult.
    """
    if model_type not in MODEL_CHOICES:
        raise ValueError(f"model_type {model_type!r} not in {MODEL_CHOICES}")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    names = list(feature_names)
    F = X.shape[1]

    finite = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        finite &= np.isfinite(sample_weight)
    n_dropped = len(y) - int(np.sum(finite))
    if n_dropped:
        warnings.warn(
            f"Dropping {n_dropped}/{len(y)} rows with NaN CV/label/weight.",
            stacklevel=2,
        )

    X_f, y_f = X[finite], y[finite]
    sw = sample_weight[finite] if sample_weight is not None else np.ones(len(y_f))
    # Rescale to mean 1. Only the relative weights carry information (WHAM
    # weights sum to 1 over the whole path table, and to far less over the
    # paths reaching a late interface), but several models read the absolute
    # scale as an amount of data: LogisticRegression and SVC multiply their
    # data term by it (C * sum(w_i * loss_i)), and LightGBM's
    # min_child_weight=1e-3 is a sum of hessians. At weights ~1e-5 per path
    # that over-regularises logreg/SVM and leaves LightGBM unable to split at
    # all (a constant model, AUC 0.5). RF, GBM, AUC and permutation importance
    # are scale-invariant, so they are unaffected.
    if sw.mean() > 0:
        sw = sw / sw.mean()
    groups_f = np.asarray(groups)[finite] if groups is not None else None

    # A column with one value carries nothing and only costs a fit (and a
    # quantile map warns about it). It keeps importance 0.
    live = (np.ptp(X_f, axis=0) > 0) if len(X_f) else np.zeros(F, dtype=bool)
    live_idx = np.flatnonzero(live)
    live_names = [names[j] for j in live_idx]
    constant = [names[j] for j in np.flatnonzero(~live)]
    if constant and verbose:
        print(f"  {len(constant)} constant column(s) left out of the fit: "
              f"{', '.join(constant[:8])}{' …' if len(constant) > 8 else ''}")
    X_live = X_f[:, live_idx]
    kind = _resolve_scaler(scaler, model_type)

    col_groups = None
    if explain and feature_groups and perm_repeats > 0:
        pos = {int(j): k for k, j in enumerate(live_idx)}
        col_groups = [[pos[int(j)] for j in g if int(j) in pos] for g in feature_groups]

    shap_values_f = np.full((len(y_f), F), np.nan)
    oof_proba_f = np.full(len(y_f), np.nan)
    oof_score_f = np.full(len(y_f), np.nan)
    fold_auc = np.full(n_splits, np.nan)
    fold_train_auc = np.full(n_splits, np.nan)
    fold_imp = np.full((n_splits, F), np.nan)
    group_perm_fold = (np.full((n_splits, len(col_groups)), np.nan)
                       if col_groups is not None else None)
    fold_roc = []
    hpo = []
    n_trees = []
    rng = np.random.default_rng(random_state)

    splitter = _fold_splitter(groups_f, n_splits, random_state)
    folds = (list(splitter.split(X_f, y_f, groups_f)) if groups_f is not None
             else list(splitter.split(X_f, y_f)))
    if not len(live_idx):
        warnings.warn("Every column is constant; nothing to fit.", stacklevel=2)
        folds = []

    for fold, (train_idx, test_idx) in enumerate(folds):
        train_idx = _subsample_train(train_idx, y_f, groups_f, train_fraction, rng)
        g_train = groups_f[train_idx] if groups_f is not None else None
        params = {}
        grid, n_cand = None, 0
        if optimize:
            grid, n_cand = _PARAM_GRIDS[model_type], n_search_iter
        elif tune_c and model_type in _TUNE_C_GRIDS:
            grid = _TUNE_C_GRIDS[model_type]
            n_cand = len(grid["C"])
        if grid is not None and not _inner_split_possible(y_f[train_idx], g_train, _INNER_SPLITS):
            if verbose:
                print(f"  fold {fold + 1}: a class has fewer than {_INNER_SPLITS} fold "
                      "groups; no inner search, default parameters")
            grid = None
        if grid is not None:
            if verbose:
                what = (f"nested search ({n_search_iter} random candidates)" if optimize
                        else f"penalty C chosen on inner folds ({n_cand} values)")
                print(f"  fold {fold + 1}: {what}…")
            params, table = _optimize_hyperparams(
                model_type, X_live[train_idx], y_f[train_idx], sw[train_idx], g_train,
                n_splits=_INNER_SPLITS, n_jobs=n_jobs,
                random_state=random_state + 1 + fold, n_iter=n_cand,
                svm_device=svm_device, scaler=scaler, n_estimators=n_estimators,
                feature_names=live_names, verbose=verbose, grid=grid,
            )
            hpo.append({"fold": fold, "best": params, "table": table, "grid": grid})

        X_train, X_test = X_live[train_idx], X_live[test_idx]
        tf = _make_scaler(kind, len(train_idx), random_state)
        if tf is not None:
            tf.fit(X_train)
            X_train, X_test = tf.transform(X_train), tf.transform(X_test)

        model, on_gpu = _build_model(
            model_type, n_estimators=n_estimators, n_jobs=n_jobs,
            random_state=random_state, svm_device=svm_device, params=params,
            n_train=len(train_idx),
        )
        Xtr_in = _model_input(model_type, X_train, live_names, on_gpu)
        Xte_in = _model_input(model_type, X_test, live_names, on_gpu)
        y_tr, w_tr = y_f[train_idx], sw[train_idx]
        y_te, w_te = y_f[test_idx], sw[test_idx]
        model, rows, trees = _fit_model(
            model, model_type, Xtr_in, y_tr, w_tr, groups=g_train, on_gpu=on_gpu,
            early_stopping=early_stopping and not optimize,
            random_state=random_state + fold,
        )
        if trees is not None:
            n_trees.append(trees)

        # AUC and the ROC curve are rank-based, so an uncalibrated decision
        # score gives exactly the same numbers as a probability would. Only the
        # calibration needs real probabilities, and for SVM those are
        # recovered from these scores after the loop.
        score = _score(model, model_type, Xte_in)
        oof_score_f[test_idx] = score
        if model_type != "svm":
            oof_proba_f[test_idx] = score
        if len(np.unique(y_te)) > 1:
            fold_auc[fold] = roc_auc_score(y_te, score, sample_weight=w_te)
            fpr, tpr, _ = roc_curve(y_te, score, sample_weight=w_te)
            fold_roc.append((fpr, tpr, float(fold_auc[fold])))
        sub = slice(None) if rows is None else rows
        fold_train_auc[fold] = _wauc(
            y_tr[sub], _score(model, model_type, _take(Xtr_in, sub)), w_tr[sub]
        )

        if not explain:
            continue
        if model_type == "svm":
            try:
                with _single_threaded_workers():
                    pi = permutation_importance(
                        model, Xte_in, y_te,
                        scoring="roc_auc",
                        n_repeats=10,
                        random_state=random_state,
                        sample_weight=w_te,
                        n_jobs=n_jobs,
                    )
                fold_imp[fold] = 0.0
                fold_imp[fold, live_idx] = pi.importances_mean
            except Exception as exc:
                warnings.warn(
                    f"Fold {fold}: permutation importance failed: {exc}", stacklevel=2
                )
        else:
            try:
                if model_type == "logreg":
                    sv = _linear_shap_values(model, X_train, X_test, sample_weight=w_tr)
                elif model_type == "gam":
                    sv = _gam_shap_values(model, X_train, X_test, sample_weight=w_tr)
                else:
                    sv = _parallel_shap_values(model, Xte_in, n_jobs, device=shap_device)
            except ExplainerError as exc:
                warnings.warn(
                    f"Fold {fold}: SHAP explanation failed: {exc}", stacklevel=2
                )
                sv = None
            if sv is not None:
                full = np.zeros((len(test_idx), F))
                full[:, live_idx] = sv
                shap_values_f[test_idx] = full
                fold_imp[fold] = np.average(np.abs(full), axis=0, weights=w_te)
        if col_groups is not None:
            group_perm_fold[fold] = _grouped_permutation(
                model, model_type, X_test, y_te, w_te, col_groups, perm_repeats,
                rng, live_names, on_gpu,
            )

    units = _SHAP_UNITS[model_type]
    if not explain:
        mean_abs_shap = np.full(F, np.nan)
        shap_values = None
        score_label = ""
    elif model_type == "svm":
        have = np.all(np.isfinite(fold_imp), axis=1)
        mean_abs_shap = fold_imp[have].mean(axis=0) if have.any() else np.zeros(F)
        shap_values = None
        score_label = "mean permutation ΔAUC"
    else:
        ok = np.all(np.isfinite(shap_values_f), axis=1)
        mean_abs_shap = (np.average(np.abs(shap_values_f[ok]), axis=0, weights=sw[ok])
                         if ok.any() and sw[ok].sum() > 0 else np.full(F, np.nan))
        shap_values = np.full((len(finite), F), np.nan)
        shap_values[finite] = shap_values_f
        score_label = f"weighted mean |SHAP| ({units})"

    if verbose:
        gap = np.nanmean(fold_train_auc) - np.nanmean(fold_auc)
        print(
            f"{n_splits}-fold CV weighted ROC AUC: "
            f"{np.nanmean(fold_auc):.3f} +/- {np.nanstd(fold_auc):.3f}  "
            f"(train {np.nanmean(fold_train_auc):.3f}, gap {gap:+.3f})"
            + (f"  trees {int(np.median(n_trees))}" if n_trees else "")
        )
    if explain and verbose:
        order = np.argsort(np.nan_to_num(mean_abs_shap, nan=-np.inf))[::-1]
        print(f"{'rank':>4}  {'CV':<28}  {score_label:>30}")
        for rank, idx in enumerate(order[:30], 1):
            print(f"{rank:>4}  {names[idx]:<28}  {mean_abs_shap[idx]:30.4g}")
        if len(order) > 30:
            print(f"  … {len(order) - 30} more in the ranking file")

    if model_type == "svm":
        oof_proba_f = _platt_calibrate_oof(
            oof_score_f, y_f, n_splits=n_splits, random_state=random_state,
            sample_weight=sw,
        )

    def _full(a):
        out = np.full(len(finite), np.nan)
        out[finite] = a
        return out

    group_perm = group_perm_sd = None
    if group_perm_fold is not None:
        have = np.isfinite(group_perm_fold).any(axis=1)
        if have.any():
            group_perm = np.nanmean(group_perm_fold[have], axis=0)
            group_perm_sd = np.nanstd(group_perm_fold[have], axis=0)

    groups_full = None
    if groups is not None:
        groups_full = np.asarray(groups)

    return KFoldResult(
        (shap_values, mean_abs_shap, fold_auc, fold_roc, _full(y_f), _full(oof_proba_f)),
        fold_train_auc=fold_train_auc,
        weights=_full(sw),
        groups=groups_full,
        oof_score=_full(oof_score_f),
        fold_importance=fold_imp,
        hpo=hpo,
        feature_groups=feature_groups if col_groups is not None else None,
        group_perm=group_perm,
        group_perm_sd=group_perm_sd,
        units=units,
        constant=constant,
        n_trees=n_trees,
        model_type=model_type,
    )


def _learning_curve(X, y, names, sample_weight, groups, fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
                    **fit_kw):
    """Weighted validation and training AUC against the fraction of training
    groups used, each a mean and SD over the outer folds (no SHAP).

    A validation curve still rising at 1.0 says more paths would help; a
    large, constant train-validation gap says the model is too flexible.
    """
    fit_kw = {k: v for k, v in fit_kw.items() if k not in ("explain", "verbose")}
    out = {"fraction": [], "val_mean": [], "val_sd": [], "train_mean": [], "train_sd": []}
    for f in fractions:
        res = _model_shap_kfold(X, y, names, sample_weight=sample_weight, groups=groups,
                                explain=False, train_fraction=f, verbose=False, **fit_kw)
        out["fraction"].append(f)
        out["val_mean"].append(float(np.nanmean(res[2])))
        out["val_sd"].append(float(np.nanstd(res[2])))
        tr = getattr(res, "fold_train_auc", np.full(1, np.nan))
        out["train_mean"].append(float(np.nanmean(tr)))
        out["train_sd"].append(float(np.nanstd(tr)))
    return out


def _permuted_null_auc(X, y, names, sample_weight, groups, seed, **fit_kw):
    """Pooled out-of-fold AUC of the same pipeline with the (label, weight)
    pairs shuffled across rows: what it scores when there is nothing to find.

    Labels and weights move together so the class balance of the weighted
    problem is the one of the real fit."""
    y = np.asarray(y, dtype=float)
    w = (np.ones(len(y)) if sample_weight is None
         else np.asarray(sample_weight, dtype=float))
    fin = np.all(np.isfinite(np.asarray(X, dtype=float)), axis=1) & np.isfinite(y) & np.isfinite(w)
    idx = np.flatnonzero(fin)
    perm = np.random.default_rng(seed).permutation(idx)
    y_p, w_p = y.copy(), w.copy()
    y_p[idx], w_p[idx] = y[perm], w[perm]
    fit_kw = {k: v for k, v in fit_kw.items() if k not in ("explain", "verbose")}
    res = _model_shap_kfold(X, y_p, names, sample_weight=w_p, groups=groups,
                            explain=False, verbose=False, **fit_kw)
    g = groups if groups is not None else np.arange(len(y))
    return _auc_ci(res[4], getattr(res, "oof_score", res[5]),
                   getattr(res, "weights", w_p), g, n_boot=0)[0]


# ── summaries of an importance ranking ────────────────────────────────────


def _importance_spread(fold_importance):
    """(SD over folds, best rank, worst rank) per feature, from the per-fold
    importances; NaN where fewer than two folds were explained. Rank 1 is the
    most important. A feature whose rank ranges from 2 to 40 over the folds
    is not a stable finding, whatever its mean."""
    if fold_importance is None:
        return None, None, None
    A = np.asarray(fold_importance, dtype=float)
    A = A[np.all(np.isfinite(A), axis=1)]
    F = np.asarray(fold_importance).shape[1]
    if len(A) < 2:
        nan = np.full(F, np.nan)
        return nan, nan, nan
    ranks = np.argsort(np.argsort(-A, axis=1), axis=1) + 1
    return A.std(axis=0, ddof=1), ranks.min(axis=0).astype(float), ranks.max(axis=0).astype(float)


def _noise_reference(importance, names):
    """Highest importance of the NOISE_NAMES features, or None if absent."""
    vals = [importance[j] for j, n in enumerate(names)
            if n in NOISE_NAMES and np.isfinite(importance[j])]
    return float(max(vals)) if vals else None


def _grouped_shap(shap_values, weights, feature_groups):
    """Weighted mean |sum of SHAP over a group's CVs|, per group. SHAP values
    add up, so a group's summed value is its share of the prediction."""
    sv = np.asarray(shap_values, dtype=float)
    ok = np.all(np.isfinite(sv), axis=1)
    w = None if weights is None else np.asarray(weights, dtype=float)[ok]
    if w is not None and not np.isfinite(w).all():
        w = None
    return np.array([
        float(np.average(np.abs(sv[ok][:, g].sum(axis=1)), weights=w)) if ok.any() else np.nan
        for g in feature_groups
    ])


def _importance_label(model_type):
    if model_type == "svm":
        return "Mean permutation importance (drop in weighted AUC)"
    return f"Weighted mean |SHAP value| ({_SHAP_UNITS[model_type]})"


# ── plots ─────────────────────────────────────────────────────────────────


def _weighted_draw(n_rows, weights, max_rows, rng):
    """Row indices for a scatter: drawn with replacement in proportion to the
    weights when they differ (so the picture shows the weighted distribution,
    not the rows), else all rows or a uniform subsample of `max_rows`."""
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() > 0 and np.ptp(w[w > 0]) > 0:
            return np.sort(rng.choice(n_rows, size=min(n_rows, max_rows), replace=True,
                                      p=w / w.sum()))
    if n_rows <= max_rows:
        return np.arange(n_rows)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def _weighted_quantile_edges(x, w, n_bins):
    """Bin edges holding about equal weight each (duplicates merged)."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    cw = np.cumsum(w[order])
    cw = cw / cw[-1]
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    inner = xs[np.clip(np.searchsorted(cw, qs), 0, len(xs) - 1)]
    return np.unique(np.concatenate([[xs[0]], inner, [xs[-1]]]))


def _binned_mean(x, s, w, n_bins=20):
    """Weighted mean of s in equal-weight bins of x: (bin centres, means)."""
    ok = np.isfinite(x) & np.isfinite(s) & np.isfinite(w) & (w > 0)
    x, s, w = x[ok], s[ok], w[ok]
    if len(x) < 2:
        return np.array([]), np.array([])
    edges = _weighted_quantile_edges(x, w, n_bins)
    if len(edges) < 2:
        return np.array([np.average(x, weights=w)]), np.array([np.average(s, weights=w)])
    b = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, len(edges) - 2)
    cs, ms = [], []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any() and w[m].sum() > 0:
            cs.append(np.average(x[m], weights=w[m]))
            ms.append(np.average(s[m], weights=w[m]))
    return np.array(cs), np.array(ms)


def _plot_shap_summary(shap_values, X, feature_names, out_path, overw=False,
                       sample_weight=None, max_display=20, units=None,
                       max_rows=5000, seed=0):
    """Beeswarm of the out-of-fold SHAP values from _model_shap_kfold.

    With `sample_weight` the dots are rows drawn with replacement in
    proportion to their weight, so the swarm (and its feature order) shows
    the weighted path ensemble; the title gives the Kish effective sample
    size, which is how many independent rows the picture is really worth.
    """
    _check_overwrite(out_path, overw)
    sv = np.asarray(shap_values, dtype=float)
    Xa = np.asarray(X, dtype=float)
    finite = np.all(np.isfinite(sv), axis=1)
    w = None
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        finite &= np.isfinite(w)
        w = w[finite]
    sv, Xa = sv[finite], Xa[finite]
    if not len(sv):
        warnings.warn("No explained rows; skipping the beeswarm.", stacklevel=2)
        return
    idx = _weighted_draw(len(sv), w, max_rows, np.random.default_rng(seed))
    shap.summary_plot(
        sv[idx], Xa[idx], feature_names=feature_names, show=False,
        max_display=max_display,
    )
    ax = plt.gca()
    if units:
        ax.set_xlabel(f"SHAP value ({units})")
    if w is not None and np.ptp(w) > 0:
        ax.set_title(f"{len(idx)} rows drawn ∝ weight; Kish ESS {_kish_ess(w):.0f} "
                     f"of {len(sv)} rows", fontsize=9)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"SHAP summary plot saved to {out_path}")


def _plot_shap_dependence(shap_values, X, feature_names, out_dir, prefix="", top_n=3,
                          overw=False, sample_weight=None, units=None,
                          max_points=4000, seed=0, interactions=True):
    """SHAP value against CV value for the top_n most important CVs.

    Dots are rows (drawn in proportion to weight), coloured by the CV with
    the strongest interaction with this one (shap.utils.approximate_interactions):
    a vertical colour gradient at fixed x is an interaction. The black line is
    the weighted mean SHAP value in equal-weight bins of the CV - for the
    GAM its shape function - and the grey histogram below shows where the
    weighted data is, so a steep end of the curve over no data reads as such.
    Noise features and CVs without any attribution (constant columns) are
    not plotted.

    interactions=False (logreg, gam) leaves the dots one colour: an additive
    model has no interactions, so a "partner" would be chance, and the
    spread at fixed x is the shape function differing between the folds.
    """
    sv_all = np.asarray(shap_values, dtype=float)
    X_all = np.asarray(X, dtype=float)
    finite = np.all(np.isfinite(sv_all), axis=1) & np.all(np.isfinite(X_all), axis=1)
    w = None
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        finite &= np.isfinite(w)
    sv, X_f = sv_all[finite], X_all[finite]
    if not len(sv):
        return
    w = np.ones(len(sv)) if w is None else w[finite]
    imp = np.average(np.abs(sv), axis=0, weights=w) if w.sum() > 0 else np.mean(np.abs(sv), axis=0)
    order = [j for j in np.argsort(imp)[::-1]
             if feature_names[j] not in NOISE_NAMES and imp[j] > 0][:top_n]
    rng = np.random.default_rng(seed)
    probe = _weighted_draw(len(sv), w, 5000, rng)

    for rank, idx in enumerate(order):
        fname = feature_names[idx]
        safe_name = fname.replace("/", "_").replace(" ", "_")
        out_path = str(Path(out_dir) / f"{prefix}shap_dep_{safe_name}.png")
        _check_overwrite(out_path, overw)

        partner = None
        if interactions and X_f.shape[1] > 1:
            try:
                cand = [int(k) for k in shap.utils.approximate_interactions(
                    idx, sv[probe], X_f[probe]) if int(k) != idx]
                partner = cand[0] if cand else None
            except Exception:  # noqa: BLE001 - colouring is optional
                partner = None

        draw = _weighted_draw(len(sv), w, max_points, rng)
        fig, (ax, axh) = plt.subplots(
            2, 1, figsize=(5.6, 5.0), sharex=True,
            gridspec_kw={"height_ratios": [4, 1], "hspace": 0.06},
        )
        if partner is not None:
            c = X_f[draw, partner]
            lo, hi = np.nanpercentile(c, [2, 98])
            sc = ax.scatter(X_f[draw, idx], sv[draw, idx], c=np.clip(c, lo, hi),
                            cmap="coolwarm", s=7, alpha=0.5, lw=0, rasterized=True)
            fig.colorbar(sc, ax=[ax, axh], label=f"{feature_names[partner]} "
                         "(strongest interaction)")
        else:
            ax.scatter(X_f[draw, idx], sv[draw, idx], color="#257de0", s=7,
                       alpha=0.5, lw=0, rasterized=True)
        cx, cm = _binned_mean(X_f[:, idx], sv[:, idx], w)
        if len(cx):
            ax.plot(cx, cm, color="black", lw=1.6, label="weighted mean in bin")
            ax.legend(fontsize=7, frameon=False, loc="best")
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_ylabel(f"SHAP value of {fname}" + (f"\n({units})" if units else ""))
        ax.set_title(f"SHAP dependence: {fname} (rank {rank + 1})", fontsize=10)
        axh.hist(X_f[:, idx], bins=40, weights=w, color="#9c9c9c")
        axh.set_yticks([])
        axh.set_ylabel("weight" if np.ptp(w) > 0 else "rows", fontsize=8)
        axh.set_xlabel(fname)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"SHAP dependence plot saved to {out_path}")


def _plot_roc_curves(fold_roc, out_path, overw=False, fold_train_auc=None):
    """Per-fold weighted ROC curves; the title gives the mean ± SD held-out
    AUC and, with `fold_train_auc`, the mean training AUC beside it (a large
    gap means overfitting)."""
    _check_overwrite(out_path, overw)
    if not fold_roc:
        warnings.warn("No fold ROC data available — skipping ROC plot.", stacklevel=2)
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    aucs = []
    for i, (fpr, tpr, auc) in enumerate(fold_roc):
        ax.plot(fpr, tpr, alpha=0.6, lw=1.2, label=f"Fold {i + 1} (AUC={auc:.3f})")
        aucs.append(auc)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    mean_auc = float(np.nanmean(aucs))
    std_auc = float(np.nanstd(aucs))
    title = f"Weighted ROC — held-out AUC {mean_auc:.3f} ± {std_auc:.3f}"
    if fold_train_auc is not None and np.isfinite(fold_train_auc).any():
        title += f"\ntraining AUC {np.nanmean(fold_train_auc):.3f}"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"ROC curve saved to {out_path}")


def _plot_pr_curve(oof_true, oof_score, sample_weight, out_path, overw=False):
    """Weighted precision-recall curve of the pooled out-of-fold scores,
    beside the prevalence a no-skill model gets.

    At a weighted reactive share of 1e-3 a ROC curve looks fine long before
    the model finds the reactive paths with any precision; this shows how
    many of the paths it ranks highest really are reactive. Returns
    (average precision, prevalence), or None if not computable.
    """
    _check_overwrite(out_path, overw)
    y = np.asarray(oof_true, dtype=float)
    s = np.asarray(oof_score, dtype=float)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s) & np.isfinite(w)
    y, s, w = y[ok], s[ok], w[ok]
    if len(np.unique(y)) < 2:
        return None
    prec, rec, _ = precision_recall_curve(y, s, sample_weight=w)
    ap = float(average_precision_score(y, s, sample_weight=w))
    prev = float(np.average(y, weights=w))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.step(rec, prec, where="post", color="#257de0", lw=1.4, label=f"model (AP {ap:.3g})")
    ax.axhline(prev, color="#9c9c9c", ls="--", lw=1.0, label=f"no skill ({prev:.3g})")
    if prev < 0.05:
        ax.set_yscale("log")
        ax.set_ylim(max(prev / 10.0, 1e-12), 1.05)
    ax.set_xlabel("Recall (weighted)")
    ax.set_ylabel("Precision (weighted)")
    ax.set_title(f"Precision-recall, out of fold — AP {ap:.3g} vs {prev:.3g}", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Precision-recall curve saved to {out_path}")
    return ap, prev


def _plot_calibration(oof_true, oof_proba, out_path, n_bins=10, overw=False,
                      sample_weight=None):
    """Reliability diagram: does predicted P(reactive) match observed frequency?

    Top panel: observed (weighted) frequency against mean predicted
    probability in bins of equal weight, beside the diagonal and the
    prevalence; on log axes when the prevalence is below 5%, where all the
    action is below 0.05. Bottom panel: the distribution of predicted
    probabilities. The title gives the weighted Brier score, its skill
    against predicting the prevalence, and the ECE.
    """
    _check_overwrite(out_path, overw)
    t = np.asarray(oof_true, dtype=float)
    p = np.asarray(oof_proba, dtype=float)
    weighted = sample_weight is not None
    w = np.ones(len(t)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(w) & (w > 0)
    if int(np.sum(ok)) < n_bins * 2 or len(np.unique(t[ok])) < 2:
        warnings.warn("Too few OOF samples for calibration plot — skipping.", stacklevel=2)
        return
    t, p, w = t[ok], p[ok], w[ok]

    edges = _weighted_quantile_edges(p, w, n_bins)
    b = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, max(len(edges) - 2, 0))
    mean_pred, frac = [], []
    for k in range(max(len(edges) - 1, 1)):
        m = b == k
        if m.any():
            mean_pred.append(np.average(p[m], weights=w[m]))
            frac.append(np.average(t[m], weights=w[m]))
    mean_pred, frac = np.array(mean_pred), np.array(frac)

    brier, ece = _calibration_metrics(t, p, sample_weight=w)
    skill, _, prev = _brier_skill(t, p, w)
    log = prev < 0.05

    fig, axes = plt.subplots(2, 1, figsize=(5, 6), gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    if log:
        pos = np.concatenate([mean_pred[mean_pred > 0], frac[frac > 0], [prev]])
        floor = max(float(pos.min()) / 3.0, 1e-12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.plot([floor, 1], [floor, 1], "k--", lw=0.8, label="Perfect calibration")
        hit = frac > 0
        ax.plot(np.clip(mean_pred[hit], floor, 1), frac[hit], "o-", color="#d62728", label="Model")
        if (~hit).any():
            ax.plot(np.clip(mean_pred[~hit], floor, 1), np.full((~hit).sum(), floor), "o",
                    mfc="none", color="#d62728", label="bin without positives")
    else:
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
        ax.plot(mean_pred, frac, "o-", color="#d62728", label="Model")
    ax.axhline(prev, color="#9c9c9c", lw=0.8, ls=":", label=f"prevalence {prev:.3g}")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives" + (" (weighted)" if weighted else ""))
    ax.set_title(f"Calibration{' (weighted)' if weighted else ''}: Brier {brier:.3g}, "
                 f"skill {skill:+.2f}, ECE {ece:.3g}", fontsize=10)
    ax.legend(fontsize=7)

    if log:
        lo = max(float(p[p > 0].min()) if (p > 0).any() else 1e-12, 1e-12)
        bins = np.logspace(np.log10(lo), 0, 31)
        axes[1].hist(np.clip(p, lo, 1), bins=bins, weights=w, color="#1f77b4", alpha=0.7)
        axes[1].set_xscale("log")
    else:
        axes[1].hist(p, bins=30, weights=w, color="#1f77b4", alpha=0.7)
    axes[1].set_xlabel("Predicted probability")
    axes[1].set_ylabel("Weight" if weighted else "Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Calibration plot saved to {out_path}")


def _plot_validation_curves(hpo, out_path, overw=False):
    """Inner-CV validation and training scores against each hyperparameter:
    a row of weighted ROC AUC (validation: the inner folds pooled, the
    criterion the search chose by) and, below it, a row of weighted log-loss
    for reference (absent for the SVM).

    For every value of a parameter, the mean (± SD) over the random
    candidates that used it - one panel per parameter, log x for C-like
    ranges - with the value each outer fold chose marked. A chosen value at
    the end of its grid is flagged in the title: the optimum may lie beyond.
    """
    _check_overwrite(out_path, overw)
    if not hpo or not hpo[0]["table"]:
        return
    params = sorted({k for h in hpo for t in h["table"] for k in t["params"]})
    edge = {k for k, _, _ in _grid_edge_hits(hpo)}
    metrics = [("val_pooled", "train_mean", "Weighted ROC AUC, inner CV\n(validation: folds pooled)")]
    if any(np.isfinite(t.get("val_loss", np.nan)) for h in hpo for t in h["table"]):
        metrics.append(("val_loss", "train_loss", "Weighted log-loss, inner CV"))
    fig, axes = plt.subplots(len(metrics), len(params),
                             figsize=(3.6 * len(params), 3.2 * len(metrics)),
                             squeeze=False, sharey="row", sharex="col")
    for col, key in enumerate(params):
        values = sorted({repr(t["params"][key]): t["params"][key]
                         for h in hpo for t in h["table"] if key in t["params"]}.values(),
                        key=_sort_key)
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        xs = np.array(values, dtype=float) if numeric else np.arange(len(values), dtype=float)
        for row, (val_key, train_key, _) in enumerate(metrics):
            ax = axes[row][col]
            for field, style, label in ((val_key, "-", "validation"), (train_key, "--", "training")):
                mean, sd = [], []
                for v in values:
                    vals = [t[field] for h in hpo for t in h["table"]
                            if key in t["params"] and t["params"][key] == v
                            and np.isfinite(t.get(field, np.nan))]
                    mean.append(np.mean(vals) if vals else np.nan)
                    sd.append(np.std(vals) if vals else np.nan)
                mean, sd = np.array(mean), np.array(sd)
                color = "#257de0" if field == val_key else "#f47230"
                ax.plot(xs, mean, style, marker="o", ms=4, color=color, label=label)
                ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            for h in hpo:
                if key in h["best"]:
                    v = h["best"][key]
                    x = float(v) if numeric else float(values.index(v)) if v in values else np.nan
                    ax.axvline(x, color="#9c9c9c", lw=0.8, ls=":")
            pos = xs[xs > 0] if numeric else xs[:0]
            if numeric and len(xs) > 2 and len(pos) > 1 and pos.max() / pos.min() > 20:
                if xs.min() > 0:
                    ax.set_xscale("log")
                else:   # a grid holding 0 (e.g. reg_lambda): linear near 0, log beyond
                    ax.set_xscale("symlog", linthresh=float(pos.min()))
            if not numeric:
                ax.set_xticks(xs)
                ax.set_xticklabels([str(v) for v in values], rotation=30, fontsize=8)
            ax.grid(True, color="#e0e0e0", lw=0.5)
        axes[0][col].set_title(key + ("  (optimum at grid edge)" if key in edge else ""),
                               fontsize=9)
        axes[-1][col].set_xlabel(key)
    for row, (_, _, ylabel) in enumerate(metrics):
        axes[row][0].set_ylabel(ylabel)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Validation curves (dotted: value chosen per outer fold)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Validation curves saved to {out_path}")


def _plot_learning_curve(lc, out_path, overw=False):
    """Validation and training AUC against the fraction of training groups."""
    _check_overwrite(out_path, overw)
    x = np.asarray(lc["fraction"], dtype=float)
    fig, ax = plt.subplots(figsize=(5, 4))
    for key, color, style, label in (("val", "#257de0", "-", "validation"),
                                     ("train", "#f47230", "--", "training")):
        m = np.asarray(lc[f"{key}_mean"], dtype=float)
        s = np.asarray(lc[f"{key}_sd"], dtype=float)
        ax.plot(x, m, style, marker="o", color=color, label=label)
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    ax.axhline(0.5, color="#9c9c9c", lw=0.8, ls=":")
    ax.set_xlabel("Fraction of training fold groups used")
    ax.set_ylabel("Weighted ROC AUC (mean ± SD over folds)")
    ax.set_title("Learning curve", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, color="#e0e0e0", lw=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Learning curve saved to {out_path}")


def _plot_auc_vs_lambda(results, out_path, title, overw=False):
    """Held-out AUC per interface with its block-bootstrap interval, beside
    the mean training AUC and the permuted-label null."""
    _check_overwrite(out_path, overw)
    pts = [r for r in results if np.isfinite(r.get("auc", np.nan))]
    if not pts:
        return
    lam = np.array([r["lambda"] for r in pts])
    auc = np.array([r["auc"] for r in pts])
    lo = np.array([r.get("lo", np.nan) for r in pts])
    hi = np.array([r.get("hi", np.nan) for r in pts])
    err = np.vstack([np.where(np.isfinite(lo), auc - lo, 0.0),
                     np.where(np.isfinite(hi), hi - auc, 0.0)])
    fig, ax = plt.subplots(figsize=(max(6.0, 0.45 * len(pts) + 3.0), 4.2))
    ax.axhline(0.5, color="#9c9c9c", lw=1.0, ls="--", zorder=1)
    ax.errorbar(lam, auc, yerr=err, color="#257de0", marker="o", ms=5, lw=1.2,
                elinewidth=1.0, capsize=0, label="held out (95% block bootstrap)", zorder=3)
    train = np.array([r.get("train_auc", np.nan) for r in pts])
    if np.isfinite(train).any():
        ax.plot(lam, train, ls="none", marker="o", mfc="none", color="#f47230",
                label="training", zorder=3)
    null = np.array([r.get("null_auc", np.nan) for r in pts])
    if np.isfinite(null).any():
        ax.plot(lam, null, ls="none", marker="x", color="#5a5a5a",
                label="permuted labels", zorder=3)
    ax.set_xlabel("interface λ")
    ax.set_ylabel("Weighted ROC AUC")
    ax.set_title(title, fontsize=10)
    ax.grid(True, color="#e0e0e0", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"AUC-vs-interface plot saved to {out_path}")


def _write_hpo_table(path, hpo, overw=False):
    """Every candidate of every outer fold's search, one line each."""
    _check_overwrite(path, overw)
    keys = sorted({k for h in hpo for t in h["table"] for k in t["params"]})
    with open(path, "w") as f:
        f.write("# inner search of each outer fold, weighted: val_auc_pooled = AUC of the "
                "inner out-of-fold scores pooled (the criterion; chosen = highest); "
                "val_auc_mean/sd and the log-losses over the inner folds\n")
        f.write("\t".join(["fold", *keys, "val_auc_pooled", "val_auc_mean", "val_auc_sd",
                           "train_auc_mean", "val_logloss", "train_logloss", "chosen"]) + "\n")
        for h in hpo:
            for t in h["table"]:
                chosen = t["params"] == h["best"]
                f.write("\t".join([str(h["fold"]), *(str(t["params"].get(k, "")) for k in keys),
                                   f"{t.get('val_pooled', np.nan):.4f}",
                                   f"{t['val_mean']:.4f}", f"{t['val_sd']:.4f}",
                                   f"{t['train_mean']:.4f}",
                                   f"{t.get('val_loss', np.nan):.5g}",
                                   f"{t.get('train_loss', np.nan):.5g}",
                                   "yes" if chosen else ""]) + "\n")


def _plot_group_importance(res, names, out_path, overw=False, top_n=30, sample_weight=None):
    """Bar charts of the groups of correlated CVs: summed SHAP and the drop
    in AUC when the whole group is permuted. Returns the group table rows."""
    groups = getattr(res, "feature_groups", None)
    if not groups:
        return []
    labels = [_group_label(g, names) for g in groups]
    rows = []
    shap_sum = (_grouped_shap(res[0], sample_weight, groups) if res[0] is not None
                else np.full(len(groups), np.nan))
    perm = getattr(res, "group_perm", None)
    perm_sd = getattr(res, "group_perm_sd", None)
    for k, g in enumerate(groups):
        rows.append({
            "group": labels[k], "members": [names[j] for j in g],
            "shap": float(shap_sum[k]),
            "perm": float(perm[k]) if perm is not None else np.nan,
            "perm_sd": float(perm_sd[k]) if perm_sd is not None else np.nan,
        })
    if perm is not None and np.isfinite(perm).any():
        stem = str(out_path)
        _plot_importance_bar(
            np.asarray(perm), labels, stem, overw=overw,
            xlabel="Drop in weighted held-out AUC, group permuted",
            title="Grouped permutation importance (|ρ| groups)",
            message="Grouped permutation importance saved to",
            top_n=top_n, errors=perm_sd,
        )
    return rows


def shap_ml(
    # ── Input data ────────────────────────────────────────────────────────
    toml: Annotated[str, typer.Option("-toml", help="The .toml file", rich_help_panel=panels.INPUT)] = "infretis.toml",
    data: Annotated[str, typer.Option("-data", help="The infretis_data.txt file", rich_help_panel=panels.INPUT)] = "infretis_data.txt",
    cv_dir: Annotated[str, typer.Option("-cv-dir", help="Path data folder with CV values in .txt files", rich_help_panel=panels.INPUT)] = "ML",
    crossings: Annotated[Optional[str], typer.Option("-crossings", help="Crossing table written by prepare-crossings, read instead of -cv-dir: the same values, without parsing every CV file, plus any CX_ columns from the chiral-extract cache", rich_help_panel=panels.INPUT)] = None,
    op_col: Annotated[str, typer.Option("-op-col", help="Order-parameter column name", rich_help_panel=panels.INPUT)] = "OP_Lamb",

    # ── Dataset construction ──────────────────────────────────────────────
    nskip: Annotated[int, typer.Option("-nskip", help="Skip the first nskip rows of infretis_data.txt", rich_help_panel=panels.DATASET)] = 1000,
    reweight: Annotated[bool, typer.Option("-reweight/-no-reweight", help="Weight paths by their WHAM weight (training, every metric and the SHAP averages), unbiasing across the TIS ensembles; disable to give every path weight 1.", rich_help_panel=panels.DATASET)] = True,
    min_ess: Annotated[float, typer.Option("-min-ess", help="Skip an interface where either class has a Kish effective sample size, (Σw)²/Σw² over its paths, below this. WHAM weights span many decades, so a class of hundreds of paths can be worth a handful; a model of it is noise", rich_help_panel=panels.DATASET)] = 10.0,

    # ── CV selection ──────────────────────────────────────────────────────
    cv_cols: Annotated[Optional[str], typer.Option("-cv-cols", help="Comma-separated CV columns to use; default = all except -op-col", rich_help_panel=panels.SELECT)] = None,
    exclude: Annotated[Optional[str], typer.Option("-exclude", help="Comma-separated substrings; CVs whose name matches one are dropped (only applied when -cv-cols is unset)", rich_help_panel=panels.SELECT)] = None,

    # ── CV corrections (representation) ───────────────────────────────────
    angle_cols: Annotated[Optional[str], typer.Option("-angle-cols", help="Comma-separated CV columns in degrees to convert to cos(θ); use for asymmetric molecules where 0° and 180° are distinct orientations", rich_help_panel=panels.REPR)] = None,
    sym_angle_cols: Annotated[Optional[str], typer.Option("-sym-angle-cols", help="Comma-separated CV columns in degrees to convert to cos²(θ); use for head-tail symmetric molecules where θ and 180°−θ are equivalent, or any angle whose reference vector has an arbitrary sign", rich_help_panel=panels.REPR)] = None,
    sincos_cols: Annotated[Optional[str], typer.Option("-sincos-cols", help="Comma-separated substrings of PERIODIC CVs in degrees (dihedrals, phases on (-180,180]) to replace by two columns sin(φ) and cos(φ): -179° and 179° are then neighbours, and cos alone would merge φ with -φ", rich_help_panel=panels.REPR)] = None,
    drop_z_ref: Annotated[bool, typer.Option("-drop-z-ref", help="Remove the z-reference column (z_Memb) from the feature set after z-corrections are applied; the column is still used as the reference during correction", rich_help_panel=panels.REPR)] = False,
    scaler: Annotated[str, typer.Option("-scaler", help=f"Feature scaling, fitted on each training fold only; choices: {', '.join(SCALER_CHOICES)}. 'auto': a quantile map to a normal distribution for logreg and svm (the contact CVs are zero-inflated and heavy-tailed), none for the trees (invariant to it) and the GAM (has its own)", rich_help_panel=panels.REPR)] = "auto",
    noise: Annotated[bool, typer.Option("-noise/-no-noise", help="Add a pure-noise feature, noise_gauss (new for every row), as a reference: a CV ranked below it carries nothing usable", rich_help_panel=panels.REPR)] = True,
    block_noise: Annotated[bool, typer.Option("-block-noise", help="Also add noise_block, constant over each fold group: the importance a model gives to recognising blocks of the run. A diagnostic - a flexible model memorises the training groups through it, which lowers the held-out AUC", rich_help_panel=panels.REPR)] = False,

    # ── Model and training ────────────────────────────────────────────────
    models: Annotated[str, typer.Option("-models", help=f"Comma-separated models to run; choices: {', '.join(MODEL_CHOICES)}", rich_help_panel=panels.MODEL)] = DEFAULT_MODELS,
    n_splits: Annotated[int, typer.Option("-n-splits", help="Number of stratified group CV folds", rich_help_panel=panels.MODEL)] = 5,
    block: Annotated[int, typer.Option("-block", help="Fold groups are blocks of this many consecutive path numbers, so slowly drifting membrane variables cannot carry a stretch of the run from training into test; 1 = one path per group", rich_help_panel=panels.MODEL)] = 250,
    n_estimators: Annotated[int, typer.Option("-n-estimators", help="Trees per RandomForest / GradientBoosting; for LightGBM the most it may use, early stopping on held-out training rows picks the number", rich_help_panel=panels.MODEL)] = 300,
    optimize: Annotated[bool, typer.Option("-optimize", help="Nested random hyperparameter search: inside every outer training fold, -n-search-iter candidates are scored on grouped inner folds, and the best one is fitted and tested on the outer fold. Writes validation curves", rich_help_panel=panels.MODEL)] = False,
    n_search_iter: Annotated[int, typer.Option("-n-search-iter", help="Number of random hyperparameter configurations to evaluate when -optimize is set", rich_help_panel=panels.MODEL)] = 20,
    tune_c: Annotated[bool, typer.Option("-tune-c/-fixed-c", help="logreg and gam: choose the penalty C on grouped inner folds of every training fold, also without -optimize (a 1-D search; validation curves are written). The best C moves by decades between interfaces, because the weighted reactive share does; -fixed-c uses C = 1", rich_help_panel=panels.MODEL)] = True,
    n_boot: Annotated[int, typer.Option("-n-boot", help="Block-bootstrap replicates for the AUC interval per interface; 0 = none", rich_help_panel=panels.MODEL)] = 200,
    null_perms: Annotated[int, typer.Option("-null-perms", help="Refit the whole pipeline this many times with the labels shuffled, for the AUC a model reaches with nothing to find; interfaces whose AUC interval does not clear it are greyed out in the heatmap. 0 = compare with 0.5 instead", rich_help_panel=panels.MODEL)] = 1,
    group_corr: Annotated[float, typer.Option("-group-corr", help="Group CVs whose pairwise |Spearman ρ| is at least this, and report each group's summed SHAP and the drop in AUC when it is permuted as a whole; 0 = no groups", rich_help_panel=panels.MODEL)] = 0.8,
    perm_repeats: Annotated[int, typer.Option("-perm-repeats", help="Permutations per group and test fold for the grouped permutation importance (all models); 0 = skip it", rich_help_panel=panels.MODEL)] = 5,
    learning_curve: Annotated[bool, typer.Option("-learning-curve", help="Also refit on 20-100% of the training fold groups and plot validation and training AUC against that fraction", rich_help_panel=panels.MODEL)] = False,
    seed: Annotated[int, typer.Option("-seed", help="Random seed for fold splits, models, noise features and the bootstrap", rich_help_panel=panels.MODEL)] = 42,
    n_jobs: Annotated[int, typer.Option("-n-jobs", help="CPU cores for RF, LGBM, SHAP and the hyperparameter search; -1 = all (sklearn GBM is always single-threaded)", rich_help_panel=panels.MODEL)] = -1,
    shap_device: Annotated[str, typer.Option("-shap-device", help="Where to compute tree SHAP values: 'auto' uses shap's CUDA TreeSHAP when a usable GPU is present and falls back to the multi-core CPU explainer otherwise, 'gpu' fails instead of falling back, 'cpu' forces the CPU path. Explaining dominates a fold's runtime, so this is the main speed knob; attributions agree between the two to float rounding.", rich_help_panel=panels.MODEL)] = "auto",
    svm_device: Annotated[str, typer.Option("-svm-device", help="Where to fit the SVM: 'auto' uses cuML on the GPU when available and falls back to scikit-learn otherwise, 'gpu' fails instead of falling back, 'cpu' forces scikit-learn. Only affects -models svm. The SVM path is dominated by permutation importance, which is predict-bound: ~78x faster on the GPU, rankings agreeing to Spearman 0.9998.", rich_help_panel=panels.MODEL)] = "auto",

    # ── Output ────────────────────────────────────────────────────────────
    out: Annotated[str, typer.Option("-out", help="Base name for ranking files; '_<model>.txt' is appended, and '_<model>_auc.txt' / '_<model>_groups.txt' hold the per-interface metrics and the CV groups", rich_help_panel=panels.OUTPUT)] = "shap_ranking.txt",
    plot_dir: Annotated[str, typer.Option("-plot-dir", help="Root directory for plots; each model gets a subdirectory", rich_help_panel=panels.OUTPUT)] = "shap_ml_plots",
    top_n: Annotated[int, typer.Option("-top-n", help="Number of top CVs for SHAP dependence plots per interface", rich_help_panel=panels.OUTPUT)] = 3,
    top_n_bar: Annotated[int, typer.Option("-top-n-bar", help="CVs shown in the importance bar charts, the beeswarm and the heatmap; 0 = all", rich_help_panel=panels.OUTPUT)] = 30,
    overw: Annotated[bool, typer.Option("-O", help="Force overwriting of existing files", rich_help_panel=panels.OUTPUT)] = False,
):
    """Per-interface SHAP feature-importance analysis across one or more classifiers.

    Runs the models in -models (default: logreg, gam, lgbm):

      logreg — LogisticRegression on quantile-normalised CVs. Linear
               baseline; exact SHAP in log-odds.

      gam    — additive spline logistic model (one smooth curve per CV, no
               interactions); exact SHAP, and its dependence plots are the
               fitted curves. gam ≈ lgbm means interactions are not needed.
               logreg and gam choose their penalty C on inner folds
               (-tune-c, on by default).

      lgbm   — LightGBM, regularised (15 leaves, large leaves, subsampling,
               L2) with early stopping. Captures interactions; TreeSHAP.

      rf, gbm, svm — RandomForest (SHAP in probability units), sklearn
               GradientBoosting, and an RBF SVM (permutation importance
               only); available, not run by default.

    Folds are grouped blocks of -block path numbers. Every metric uses the
    WHAM weights: per-fold and pooled AUC (with a block-bootstrap interval),
    training AUC, a permuted-label null, ROC and precision-recall curves,
    calibration with Brier skill against the prevalence.

    For each model, results go to:
      <plot-dir>/<model>/interface_NNN_*.png  (beeswarm, bar, dependence, ROC,
                                              PR, calibration, groups,
                                              validation / learning curves)
      <plot-dir>/<model>/interface_heatmap.png, auc_vs_lambda.png
      shap_ranking_<model>.txt, shap_ranking_<model>_auc.txt,
      shap_ranking_<model>_groups.txt

    Interfaces with fewer than -n-splits fold groups or a Kish ESS below
    -min-ess in either class are skipped.
    """
    if svm_device not in SVM_DEVICE_CHOICES:
        raise typer.BadParameter(
            f"svm-device={svm_device!r} — choose from {SVM_DEVICE_CHOICES}."
        )
    if shap_device not in SHAP_DEVICE_CHOICES:
        raise typer.BadParameter(
            f"shap-device={shap_device!r} — choose from {SHAP_DEVICE_CHOICES}."
        )
    if scaler not in SCALER_CHOICES:
        raise typer.BadParameter(f"-scaler {scaler!r} — choose from {SCALER_CHOICES}.")
    if block < 1:
        raise typer.BadParameter("-block must be at least 1.")
    z_cols_list   = [
        "z_NTop", "z_NBot", "z_PTop", "z_PBot",
        "z_O2_T", "z_O2_B", "z_O3_T", "z_O3_B",
        "z_C2_T", "z_C2_B", "z_C3_T", "z_C3_B",
    ]
    model_list = [m.strip() for m in models.split(",")]
    unknown = [m for m in model_list if m not in MODEL_CHOICES]
    if unknown:
        raise typer.BadParameter(
            f"Unknown model(s): {unknown}. Available: {list(MODEL_CHOICES)}"
        )

    with open(toml, "rb") as f:
        cfg = tomli.load(f)
    interfaces = np.asarray(cfg["simulation"]["interfaces"], dtype=float)
    M = len(interfaces)

    pnr, maxop, path_f, path_w = _load_path_table(data, nskip, M)
    path_weights = _compute_path_weights(maxop, path_f, path_w, interfaces)
    if not reweight:
        path_weights = np.ones_like(path_weights)

    # Split once: both the column discovery and the z-correction need the
    # substrings as a list, not as the raw comma-separated string.
    exclude_list = exclude.split(",") if exclude else None
    if crossings:
        cv_array, cv_names, labels, is_plus, info = load_crossings(
            crossings, pnr, interfaces, op_col,
            cv_cols=cv_cols.split(",") if cv_cols else None,
            exclude=exclude_list,
        )
        report_chiral_coverage(info, path_weights, is_plus)
    else:
        cv_array, cv_names, _ = _extract_cv_crossings(
            cv_dir=cv_dir,
            pnr_expected=pnr,
            subgrid=interfaces,
            op_col=op_col,
            cv_cols=cv_cols.split(",") if cv_cols else None,
            exclude=exclude_list,
        )
        labels, is_plus = _extract_path_metadata(cv_dir, pnr)
    cv_array, cv_names = _apply_angle_transforms(
        cv_array, cv_names,
        cos_cols=angle_cols.split(",") if angle_cols else None,
        cos2_cols=sym_angle_cols.split(",") if sym_angle_cols else None,
    )
    cv_array, cv_names = _apply_z_corrections(
        cv_array, cv_names,
        z_cols=z_cols_list,
        exclude_list=exclude_list,
        z_ref="z_Memb",
        drop_ref=drop_z_ref,
    )
    cv_array, cv_names = _apply_sincos(
        cv_array, cv_names, [s.strip() for s in sincos_cols.split(",") if s.strip()]
        if sincos_cols else None,
    )

    cv_array, labels, path_weights = (
        cv_array[is_plus], labels[is_plus], path_weights[is_plus]
    )
    pnr_plus = np.asarray(pnr)[is_plus]
    groups = np.asarray(pnr_plus, dtype=np.int64) // block
    N_cvs = len(cv_names)
    print(
        f"{int(np.sum(is_plus))} plus-ensemble paths  |  {N_cvs} CVs  |  {M} interfaces  |  "
        f"{'WHAM-weighted' if reweight else 'unweighted (all paths weight 1)'}  |  "
        f"fold groups: blocks of {block} path number(s), {len(np.unique(groups))} in all."
    )

    noise_X, all_names = np.zeros((len(labels), 0)), list(cv_names)
    if noise or block_noise:
        noise_X, all_names = _add_noise_features(
            noise_X, cv_names, groups, seed, block=block_noise)
        if not noise:   # block noise only
            noise_X, all_names = noise_X[:, 1:], all_names[:-2] + all_names[-1:]

    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    out_stem = Path(out).stem
    out_suffix = Path(out).suffix
    fit_common = dict(
        n_splits=n_splits, n_estimators=n_estimators, n_jobs=n_jobs,
        shap_device=shap_device, svm_device=svm_device, random_state=seed,
        optimize=optimize, n_search_iter=n_search_iter, scaler=scaler, tune_c=tune_c,
    )

    for model_type in model_list:
        label = _MODEL_LABELS[model_type]
        units = _SHAP_UNITS[model_type]
        sep = "=" * 62
        print(f"\n{sep}\n  Model: {label}\n{sep}")

        model_plot_dir = Path(plot_dir) / model_type
        model_plot_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(out).parent / f"{out_stem}_{model_type}"
        model_out = f"{stem}{out_suffix}"
        auc_out = f"{stem}_auc.txt"
        groups_out = f"{stem}_groups.txt"
        for path in (model_out, auc_out, groups_out):
            _check_overwrite(path, overw)

        results, group_rows = [], []
        for i in range(M):
            start = datetime.datetime.now()
            X_i = cv_array[:, :, i]

            fin = np.all(np.isfinite(X_i), axis=1) & np.isfinite(labels) & np.isfinite(path_weights)
            pos, neg = fin & (labels == 1), fin & (labels == 0)
            n_pos, n_neg = int(pos.sum()), int(neg.sum())
            ess_pos, ess_neg = _kish_ess(path_weights[pos]), _kish_ess(path_weights[neg])
            g_pos, g_neg = len(np.unique(groups[pos])), len(np.unique(groups[neg]))
            print(
                f"\n[interface {i + 1:3d}/{M}] lambda = {interfaces[i]:.4f}  "
                f"({n_pos} reactive, {n_neg} non-reactive; Kish ESS {ess_pos:.1f} / "
                f"{ess_neg:.1f}; {g_pos} / {g_neg} fold groups)"
            )
            base = {"interface": i, "lambda": interfaces[i], "ranking": None,
                    "n_pos": n_pos, "n_neg": n_neg, "ess_pos": ess_pos, "ess_neg": ess_neg}

            reason = None
            if min(n_pos, n_neg) < 2:
                reason = "fewer than 2 paths in one class"
            elif min(g_pos, g_neg) < n_splits:
                reason = (f"fewer than -n-splits {n_splits} fold groups in one class; "
                          "lower -block")
            elif min(ess_pos, ess_neg) < min_ess:
                reason = f"Kish ESS below -min-ess {min_ess:g} in one class"
            if reason:
                print(f"  SKIP: {reason}.")
                results.append({**base, "status": f"skipped: {reason}"})
                continue

            X_fit = np.hstack([X_i, noise_X])
            feature_groups = (_correlated_groups(X_fit[fin], all_names, group_corr, seed=seed)
                              if group_corr > 0 else None)
            res = _model_shap_kfold(
                X_fit, labels, all_names,
                model_type=model_type,
                sample_weight=path_weights,
                groups=groups,
                feature_groups=feature_groups,
                perm_repeats=perm_repeats,
                **fit_common,
            )
            shap_values, mean_abs_shap, fold_auc, fold_roc, oof_true, oof_proba = res
            w_eval = getattr(res, "weights", path_weights)
            oof_score = getattr(res, "oof_score", oof_proba)
            fold_train = getattr(res, "fold_train_auc", None)
            auc, lo, hi = _auc_ci(oof_true, oof_score, w_eval, groups, n_boot=n_boot, seed=seed)
            nulls = [
                _permuted_null_auc(X_fit, labels, all_names, path_weights, groups,
                                   seed=seed + 1000 * (k + 1), model_type=model_type,
                                   **fit_common)
                for k in range(null_perms)
            ]
            null_auc = float(np.nanmean(nulls)) if nulls and np.isfinite(nulls).any() else np.nan
            ref = max(0.5, null_auc) if np.isfinite(null_auc) else 0.5
            fails_null = not (np.isfinite(lo) and lo > ref)
            train_auc = (float(np.nanmean(fold_train))
                         if fold_train is not None and np.isfinite(fold_train).any() else np.nan)
            print(f"  pooled OOF AUC {auc:.3f} [{lo:.3f}, {hi:.3f}]  training {train_auc:.3f}"
                  + (f"  permuted-label null {null_auc:.3f}" if nulls else "")
                  + ("  -> does NOT clear the null" if fails_null else ""))

            prefix = f"interface_{i:03d}_"
            if shap_values is not None:
                _plot_shap_summary(
                    shap_values, X_fit, all_names,
                    str(model_plot_dir / f"{prefix}shap_beeswarm.png"), overw=overw,
                    sample_weight=w_eval, max_display=top_n_bar or len(all_names),
                    units=units, seed=seed,
                )
            sd, rmin, rmax = _importance_spread(getattr(res, "fold_importance", None))
            _plot_importance_bar(
                mean_abs_shap, all_names,
                str(model_plot_dir / f"{prefix}shap_bar.png"), overw=overw,
                xlabel=_importance_label(model_type),
                title="Feature importance (permutation)" if model_type == "svm" else "SHAP feature importance",
                top_n=top_n_bar or None, errors=sd,
                reference=_noise_reference(mean_abs_shap, all_names),
            )
            if shap_values is not None:
                _plot_shap_dependence(
                    shap_values, X_fit, all_names, str(model_plot_dir),
                    prefix=prefix, top_n=top_n, overw=overw,
                    sample_weight=w_eval, units=units, seed=seed,
                    interactions=model_type not in _ADDITIVE_MODELS,
                )
            _plot_roc_curves(
                fold_roc, str(model_plot_dir / f"{prefix}roc.png"), overw=overw,
                fold_train_auc=fold_train,
            )
            pr = _plot_pr_curve(oof_true, oof_score, w_eval,
                                str(model_plot_dir / f"{prefix}pr.png"), overw=overw)
            _plot_calibration(
                oof_true, oof_proba,
                str(model_plot_dir / f"{prefix}calibration.png"), overw=overw,
                sample_weight=w_eval,
            )
            hpo = getattr(res, "hpo", None)
            if hpo:
                _plot_validation_curves(
                    hpo, str(model_plot_dir / f"{prefix}validation_curves.png"), overw=overw)
                _write_hpo_table(str(model_plot_dir / f"{prefix}hpo.txt"), hpo, overw=overw)
                for key, value, folds in _grid_edge_hits(hpo):
                    print(f"  NOTE: the inner search chose {key}={value:g} (fold {', '.join(map(str, folds))}), "
                          "at the end of its search grid; the optimum may lie beyond it.")
            if learning_curve:
                lc = _learning_curve(X_fit, labels, all_names, path_weights, groups,
                                     model_type=model_type, **fit_common)
                _plot_learning_curve(lc, str(model_plot_dir / f"{prefix}learning_curve.png"),
                                     overw=overw)
            for row in _plot_group_importance(
                res, all_names, str(model_plot_dir / f"{prefix}group_importance.png"),
                overw=overw, top_n=top_n_bar or None, sample_weight=w_eval,
            ):
                group_rows.append({"interface": i, "lambda": interfaces[i], **row})

            brier, ece = _calibration_metrics(oof_true, oof_proba, sample_weight=w_eval)
            skill, _, prev = _brier_skill(oof_true, oof_proba, w_eval)
            print(f"  calibration (weighted): Brier = {brier:.4g}  skill vs prevalence "
                  f"{prev:.3g} = {skill:+.3f}  ECE = {ece:.4g}"
                  + (f"  AP = {pr[0]:.3g}" if pr else ""))

            order = np.argsort(np.nan_to_num(mean_abs_shap, nan=-np.inf))[::-1]
            results.append({
                **base,
                "status": "fitted",
                "ranking": [(all_names[idx], float(mean_abs_shap[idx])) for idx in order],
                "order": order, "sd": sd, "rmin": rmin, "rmax": rmax,
                "mean_fold_auc": float(np.nanmean(fold_auc)),
                "fold_auc_sd": float(np.nanstd(fold_auc)),
                "auc": auc, "lo": lo, "hi": hi, "train_auc": train_auc,
                "null_auc": null_auc, "fails_null": fails_null,
                "brier": brier, "brier_skill": skill, "ece": ece, "prevalence": prev,
                "ap": pr[0] if pr else np.nan,
            })
            end = datetime.datetime.now()
            print(f"Interface {i + 1}/{M} done in {end - start}.")

        _write_ml_ranking(model_out, results, model_type, units)
        print(f"\nRanking saved to {model_out}.")
        _write_ml_auc_table(auc_out, results, model_type, reweight, block, null_perms, n_boot)
        print(f"AUC table saved to {auc_out}.")
        if group_rows:
            _write_group_table(groups_out, group_rows, units)
            print(f"CV groups saved to {groups_out}.")

        _plot_interface_heatmap(
            results, all_names,
            str(model_plot_dir / "interface_heatmap.png"), overw=overw,
            value_label=f"importance ÷ row maximum ({units})",
            title=f"{label}: importance per interface\n(n.s.: AUC does not clear the null)",
            top_n=top_n_bar or None, normalise_rows=True, grey_key="fails_null",
        )
        _plot_auc_vs_lambda(
            results, str(model_plot_dir / "auc_vs_lambda.png"),
            title=f"{label}: reactive vs non-reactive, out of fold", overw=overw,
        )


def _fmt_num(v, spec):
    return "" if v is None or not np.isfinite(v) else format(float(v), spec)


def _write_ml_ranking(path, results, model_type, units):
    """The ranking per interface. The first seven columns are those of
    earlier versions; the fold spread and the AUC interval follow."""
    with open(path, "w") as f:
        f.write(f"# importance: {_importance_label(model_type)}; sd_folds / rank_min / "
                f"rank_max: spread over the folds; auc_lo/auc_hi: 95% block bootstrap\n")
        for r in results:
            if r["ranking"] is not None and r.get("fails_null"):
                f.write(f"# interface {r['interface']} (lambda {r['lambda']:.4f}): AUC "
                        f"{r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] does not clear the "
                        f"null; its ranking is not evidence of anything\n")
        f.write("# model\tinterface\tlambda\trank\tCV\tmean_abs_shap\tmean_fold_AUC\t"
                "sd_folds\trank_min\trank_max\tauc\tauc_lo\tauc_hi\ttrain_auc\tnull_auc\n")
        for r in results:
            if r["ranking"] is None:
                continue
            for rank, ((cv_name, val), idx) in enumerate(zip(r["ranking"], r["order"]), 1):
                sd = r["sd"][idx] if r["sd"] is not None else np.nan
                rmin = r["rmin"][idx] if r["rmin"] is not None else np.nan
                rmax = r["rmax"][idx] if r["rmax"] is not None else np.nan
                f.write(
                    f"{model_type}\t{r['interface']}\t{r['lambda']:.6f}\t{rank}\t"
                    f"{cv_name}\t{val:.6g}\t{r['mean_fold_auc']:.4f}\t"
                    f"{_fmt_num(sd, '.4g')}\t{_fmt_num(rmin, '.0f')}\t{_fmt_num(rmax, '.0f')}\t"
                    f"{_fmt_num(r['auc'], '.4f')}\t{_fmt_num(r['lo'], '.4f')}\t"
                    f"{_fmt_num(r['hi'], '.4f')}\t{_fmt_num(r['train_auc'], '.4f')}\t"
                    f"{_fmt_num(r['null_auc'], '.4f')}\n"
                )


_ML_AUC_COLS = (
    "interface", "lambda", "status", "n_pos", "n_neg", "ess_pos", "ess_neg",
    "prevalence", "auc", "lo", "hi", "mean_fold_auc", "fold_auc_sd", "train_auc",
    "null_auc", "fails_null", "brier", "brier_skill", "ece", "ap",
)


def _write_ml_auc_table(path, results, model_type, reweight, block, null_perms, n_boot):
    with open(path, "w") as f:
        f.write(f"# shap-ml, model {model_type}, {'WHAM-weighted' if reweight else 'unweighted'}, "
                f"fold groups of {block} path numbers\n")
        f.write(f"# auc: weighted pooled out-of-fold ROC AUC, lo/hi: 95% block bootstrap "
                f"({n_boot} replicates); null_auc: mean of {null_perms} permuted-label refits; "
                f"fails_null: lo is not above max(0.5, null_auc)\n")
        f.write("# prevalence: weighted reactive share; brier_skill: 1 - Brier / Brier of "
                "predicting the prevalence; ap: weighted average precision\n")
        f.write("\t".join(_ML_AUC_COLS) + "\n")
        for r in results:
            cells = []
            for c in _ML_AUC_COLS:
                v = r.get(c)
                if isinstance(v, (bool, np.bool_)):
                    cells.append("yes" if v else "no")
                elif isinstance(v, (int, np.integer)):
                    cells.append(str(int(v)))
                elif isinstance(v, (float, np.floating)):
                    cells.append(_fmt_num(v, ".6g") if c in ("lambda", "prevalence", "brier", "ece", "ap")
                                 else _fmt_num(v, ".4f"))
                else:
                    cells.append("" if v is None else str(v))
            f.write("\t".join(cells) + "\n")


def _write_group_table(path, rows, units, unit_key="interface"):
    """One line per group of correlated CVs: summed SHAP, joint permutation."""
    with open(path, "w") as f:
        f.write(f"# groups of CVs with pairwise |Spearman rho| >= the -group-corr threshold; "
                f"grouped_shap: weighted mean |summed SHAP| ({units}); perm_dAUC: drop in "
                "weighted held-out AUC when the group is permuted together\n")
        head = [unit_key, "lambda"] if unit_key == "interface" else [unit_key]
        f.write("\t".join([*head, "group", "n_members", "grouped_shap", "perm_dAUC",
                           "perm_sd", "members"]) + "\n")
        for r in rows:
            cells = ([str(r["interface"]), f"{r['lambda']:.6f}"] if unit_key == "interface"
                     else [str(r[unit_key])])
            f.write("\t".join([
                *cells, r["group"], str(len(r["members"])), _fmt_num(r["shap"], ".6g"),
                _fmt_num(r["perm"], ".5f"), _fmt_num(r["perm_sd"], ".5f"),
                ",".join(r["members"]),
            ]) + "\n")
