"""Guards against CPU over-subscription in the SHAP analyses.

The failure mode these pin down: passing the same -n-jobs to an outer
parallel loop and to the estimator inside it multiplies rather than adds, so
-n-jobs 28 asks the machine for ~784 workers. OMP_NUM_THREADS does not bound
it, because scikit-learn's n_jobs is joblib, not OpenMP.
"""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "chiroflux"


def test_hpo_pins_the_inner_estimator_to_one_job(monkeypatch):
    """The search's Parallel owns the parallelism; the estimators it fits
    must not also claim n_jobs, or the two multiply."""
    from chiroflux import shap_analysis as sa

    fanout, built = {}, []
    real_build = sa._build_model

    def spy_build(model_type, **kw):
        built.append(kw["n_jobs"])
        return real_build(model_type, **kw)

    class SerialParallel:
        """Runs the tasks in this process, so the spy sees every build."""

        def __init__(self, n_jobs=None, **kw):
            fanout["n_jobs"] = n_jobs

        def __call__(self, tasks):
            return [f(*a, **k) for f, a, k in tasks]

    monkeypatch.setattr(sa, "_build_model", spy_build)
    monkeypatch.setattr(sa, "Parallel", SerialParallel)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] + rng.normal(size=40) > 0).astype(int)

    for model_type in ("rf", "lgbm", "logreg", "gam"):
        built.clear()
        best, table = sa._optimize_hyperparams(
            model_type, X, y, np.ones(40), None,
            n_splits=2, n_jobs=28, random_state=0, n_iter=2,
        )
        assert fanout["n_jobs"] == 28, model_type
        assert built and set(built) == {1}, (
            f"{model_type}: inner estimators built with n_jobs={set(built)}; "
            "28 x 28 workers"
        )
        assert len(table) == 2 and best in [t["params"] for t in table]


def test_single_threaded_workers_is_a_usable_context_manager():
    from chiroflux.shap_analysis import _single_threaded_workers

    with _single_threaded_workers() as cfg:
        assert cfg is not None


@pytest.mark.parametrize("module", ["shap_analysis", "shap_analysis_ld"])
def test_import_does_not_mutate_thread_env_vars(module):
    """Setting OMP_NUM_THREADS at import time is a side effect on every
    importer, and silently does nothing if NumPy was already imported - so it
    must not come back. Thread limits belong at the call site."""
    code = (
        "import os; "
        "before = {k: os.environ.get(k) for k in "
        "('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}; "
        f"import chiroflux.{module}; "
        "after = {k: os.environ.get(k) for k in before}; "
        "print('CHANGED' if before != after else 'OK')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "OK", f"{module} mutated thread env vars at import"


def test_every_process_parallel_call_limits_inner_threads():
    """Each joblib fan-out point must sit inside _single_threaded_workers(),
    or its workers each open a full-width BLAS/OpenMP pool."""
    tree = ast.parse((SRC / "shap_analysis.py").read_text())

    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            names = {
                n.func.id
                for item in node.items
                for n in [item.context_expr]
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            if "_single_threaded_workers" in names:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                        guarded.add(inner.func.id)
                    elif isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                        guarded.add(inner.func.attr)

    # The hyperparameter search is a Parallel over (candidate, fold) fits.
    for fanout in ("Parallel", "permutation_importance"):
        assert fanout in guarded, f"{fanout}() is not inside _single_threaded_workers()"
