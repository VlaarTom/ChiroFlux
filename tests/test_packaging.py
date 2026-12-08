"""Checks that the package is wired together correctly.

These do not touch simulation data - they cover the packaging itself: the
public API, the CLI's lazy command loading, and the optional DeepTDA extra.
"""

import inspect
import re
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from chiroflux import cli, panels

runner = CliRunner()


def test_version_is_exposed():
    import chiroflux

    assert chiroflux.__version__ != ""


def test_documented_entry_points_are_importable():
    """The import paths promised in the package docstring and README must work."""
    from importlib import import_module

    for module_name, function_name in [
        ("cv_generation", "generate_cvs"),
        ("leaflet_index", "leaflet_index"),
        ("permeant_index", "permeant_index"),
        ("cv_histograms", "histograms"),
        ("membrane_spatial", "membrane_spatial"),
        ("membrane_compare", "membrane_compare"),
        ("neighbours", "neighbours"),
        ("sasa", "sasa"),
        ("sasa_compare", "sasa_compare"),
        ("preference_compare", "preference_compare"),
        ("permeation_process", "permeation_process"),
        ("crossings", "prepare_crossings"),
        ("shap_analysis", "shap_ml"),
        ("shap_analysis_ld", "shap_enantiomer"),
        ("statistical_analysis", "statistics"),
        ("dynamics", "dynamics"),
        ("principal_component_analysis", "PCA"),
        ("prepare_deeptda_data", "prepare_deeptda_data"),
        ("prepare_deeptda_data", "prepare_deeptda_data_ld"),
        ("train_deeptda", "train_deeptda"),
        ("chiral_interface_analysis", "chiral_extract"),
        ("chiral_interface_analysis", "chiral_merge_cache"),
        ("chiral_interface_analysis", "chiral_compare"),
        ("chiral_plot", "chiral_plot"),
        ("cv_compare", "cv_compare"),
        ("cv_plot", "cv_plot"),
    ]:
        module = import_module(f"chiroflux.{module_name}")
        assert callable(getattr(module, function_name)), function_name


def test_cli_registry_covers_every_entry_point():
    """Every analysis function must be reachable as a CLI subcommand."""
    registered = {(spec.module, spec.function) for spec in cli._COMMANDS.values()}
    assert registered == {
        ("cv_generation", "generate_cvs"),
        ("leaflet_index", "leaflet_index"),
        ("permeant_index", "permeant_index"),
        ("cv_histograms", "histograms"),
        ("membrane_spatial", "membrane_spatial"),
        ("membrane_compare", "membrane_compare"),
        ("neighbours", "neighbours"),
        ("sasa", "sasa"),
        ("sasa_compare", "sasa_compare"),
        ("preference_compare", "preference_compare"),
        ("permeation_process", "permeation_process"),
        ("crossings", "prepare_crossings"),
        ("shap_analysis", "shap_ml"),
        ("shap_analysis_ld", "shap_enantiomer"),
        ("statistical_analysis", "statistics"),
        ("dynamics", "dynamics"),
        ("principal_component_analysis", "PCA"),
        ("prepare_deeptda_data", "prepare_deeptda_data"),
        ("prepare_deeptda_data", "prepare_deeptda_data_ld"),
        ("train_deeptda", "train_deeptda"),
        ("chiral_interface_analysis", "chiral_extract"),
        ("chiral_interface_analysis", "chiral_merge_cache"),
        ("chiral_interface_analysis", "chiral_compare"),
        ("chiral_plot", "chiral_plot"),
        ("cv_compare", "cv_compare"),
        ("cv_plot", "cv_plot"),
    }


def test_importing_the_package_stays_light():
    """`import chiroflux` must not drag in the heavy scientific stack.

    Runs in a subprocess so the check is not defeated by modules another
    test already imported into this interpreter.
    """
    code = (
        "import sys; import chiroflux; "
        "heavy = [m for m in ('shap', 'sklearn', 'lightgbm', 'torch') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "", f"eagerly imported: {out.stdout.strip()}"


def test_every_registered_command_can_be_built():
    """Each entry in the CLI registry must point at a real, wrappable function."""
    for name in cli._COMMANDS:
        command = cli._build_command(name)
        assert command.name == name
        assert command.params, f"{name} exposes no options"


def test_help_listing_does_not_build_real_commands(monkeypatch):
    """The command listing must come from the static table, not from imports.

    This is what keeps `chiroflux --help` from importing shap, scikit-learn
    and lightgbm just to print seven one-line descriptions.
    """
    monkeypatch.setattr(
        cli,
        "_build_command",
        lambda name: pytest.fail(f"--help built the real command {name!r}"),
    )
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for name in cli._COMMANDS:
        assert name in result.output


@pytest.mark.parametrize("name", list(cli._COMMANDS))
def test_subcommand_help_runs(name):
    """Dispatch must swap the stub for the real command, options and all."""
    result = runner.invoke(cli.app, [name, "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    # every command takes at least one real option, whatever it is called
    assert re.search(r"\s-[a-z][a-z-]*\s", result.output), result.output


def test_missing_deeptda_extra_gives_an_actionable_error(monkeypatch):
    """Without torch/lightning/mlcolvar the error must name the extra to install."""
    import builtins

    from chiroflux.train_deeptda import _import_deeptda_backend

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "lightning", "mlcolvar"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"chiroflux\[deeptda\]"):
        _import_deeptda_backend()


ML_STACK = ("shap", "sklearn", "lightgbm", "pandas", "torch")

# Modules that must stay clear of the machine-learning stack. shap_analysis and
# shap_analysis_ld are deliberately absent: SHAP is what they are for.
ML_FREE_MODULES = [
    "chiroflux.panels",
    "chiroflux.pathdata",
    "chiroflux.cvs",
    "chiroflux.crossings",
    "chiroflux.plotting",
    "chiroflux.statistical_analysis",
    "chiroflux.dynamics",
    "chiroflux.principal_component_analysis",
    "chiroflux.prepare_deeptda_data",
    "chiroflux.train_deeptda",
]


@pytest.mark.parametrize("module", ML_FREE_MODULES)
def test_module_does_not_import_the_ml_stack(module):
    """These analyses fit no model, so importing one must not cost the caller
    shap + scikit-learn + lightgbm (~1.5s and several hundred MB of RAM).

    Run in a subprocess: an in-process check would pass simply because another
    test had already imported shap_analysis.
    """
    code = (
        "import sys, importlib; importlib.import_module(%r); "
        "print(','.join(m for m in %r if m in sys.modules))" % (module, ML_STACK)
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "", f"{module} pulled in: {out.stdout.strip()}"


def test_support_module_layering_holds():
    """pathdata is the bottom of the stack and must import nothing internal;
    cvs and plotting sit directly on it and may import only pathdata.

    If a support module grows an import of an analysis module, the layering -
    and the ML-free guarantee above - is gone.
    """
    import ast
    from pathlib import Path

    allowed = {
        "panels": set(),
        "pathdata": set(),
        "cvs": {"pathdata"},
        "plotting": {"pathdata"},
    }
    src_dir = Path(__file__).resolve().parents[1] / "src" / "chiroflux"
    for name, permitted in allowed.items():
        tree = ast.parse((src_dir / f"{name}.py").read_text())
        relative = {
            n.module
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.level > 0
        }
        assert relative <= permitted, (
            f"{name}.py imports {sorted(relative - permitted)}; "
            f"only {sorted(permitted) or 'nothing'} is allowed"
        )


CANONICAL_PANEL_ORDER = [
    panels.INPUT, panels.DATASET, panels.SELECT,
    panels.REPR, panels.SYMMETRY, panels.MODEL, panels.OUTPUT,
]


def _option_panels(function):
    """[(param name, panel title)] in declaration order, for typer Options."""
    out = []
    for name, param in inspect.signature(function).parameters.items():
        for meta in getattr(param.annotation, "__metadata__", ()):
            panel = getattr(meta, "rich_help_panel", None)
            out.append((name, panel))
    return out


# Every command with typer options must group them into --help panels. A command
# missing from this list is not exempt - it is untested, which is how four
# commands drifted into having no panels at all.
PANELLED_COMMANDS = [
    ("cv_generation", "generate_cvs"),
    ("leaflet_index", "leaflet_index"),
    ("permeant_index", "permeant_index"),
    ("cv_histograms", "histograms"),
    ("membrane_spatial", "membrane_spatial"),
    ("membrane_compare", "membrane_compare"),
    ("neighbours", "neighbours"),
    ("sasa", "sasa"),
    ("sasa_compare", "sasa_compare"),
    ("preference_compare", "preference_compare"),
    ("permeation_process", "permeation_process"),
    ("crossings", "prepare_crossings"),
    ("shap_analysis", "shap_ml"),
    ("shap_analysis_ld", "shap_enantiomer"),
    ("statistical_analysis", "statistics"),
    ("dynamics", "dynamics"),
    ("principal_component_analysis", "PCA"),
    ("prepare_deeptda_data", "prepare_deeptda_data"),
    ("prepare_deeptda_data", "prepare_deeptda_data_ld"),
    ("train_deeptda", "train_deeptda"),
    ("chiral_interface_analysis", "chiral_extract"),
    ("chiral_interface_analysis", "chiral_merge_cache"),
    ("chiral_interface_analysis", "chiral_compare"),
    ("chiral_plot", "chiral_plot"),
]


@pytest.mark.parametrize("module_name, function_name", PANELLED_COMMANDS)
def test_every_option_is_assigned_to_a_panel(module_name, function_name):
    """An unpanelled option falls into the generic 'Options' box, away from
    the group it belongs to - easy to miss when adding a flag."""
    from importlib import import_module

    fn = getattr(import_module(f"chiroflux.{module_name}"), function_name)
    orphans = [name for name, panel in _option_panels(fn) if not panel]
    assert orphans == [], f"{function_name}: no --help panel for {orphans}"


@pytest.mark.parametrize("module_name, function_name", PANELLED_COMMANDS)
def test_panels_are_declared_in_the_canonical_order(module_name, function_name):
    """Panels render in first-appearance order, so the signature order is what
    the user sees. Commands must not disagree about it."""
    from importlib import import_module

    fn = getattr(import_module(f"chiroflux.{module_name}"), function_name)
    seen = []
    for _, panel in _option_panels(fn):
        if panel and (not seen or seen[-1] != panel):
            assert panel not in seen, f"{function_name}: panel {panel!r} is split"
            seen.append(panel)
    assert seen == [p for p in CANONICAL_PANEL_ORDER if p in seen], (
        f"{function_name}: panels out of order\n  got      {seen}\n"
        f"  expected {[p for p in CANONICAL_PANEL_ORDER if p in seen]}"
    )


def test_single_simulation_command_has_no_symmetry_panel():
    """Symmetry corrections reconcile TWO simulations; offering them on the
    single-simulation command would be meaningless."""
    from chiroflux.shap_analysis import shap_ml

    assert panels.SYMMETRY not in {p for _, p in _option_panels(shap_ml)}


def test_cv_generation_imports_without_mdanalysis_or_simulation_files():
    """The generator originally resolved its .ndx/.tpr atom groups at IMPORT
    time, so it could only be imported from inside a simulation directory, and
    it imported MDAnalysis unconditionally. Both are deferred now - otherwise
    `chiroflux generate-cvs --help` would need a topology file to run."""
    code = (
        "import sys, os, tempfile; os.chdir(tempfile.mkdtemp()); "
        "import chiroflux.cv_generation; "
        "print('MDAnalysis' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert out.returncode == 0, f"import failed outside a sim directory:\n{out.stderr}"
    assert out.stdout.strip() == "False", "MDAnalysis was imported eagerly"


def test_missing_generate_extra_gives_an_actionable_error(monkeypatch):
    """Without MDAnalysis the error must name the extra to install."""
    import builtins

    import chiroflux.cv_generation as gen

    monkeypatch.setattr(gen, "mda", None)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] == "MDAnalysis":
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"pip install -e"):
        gen._require_mdanalysis()


def test_histograms_exposes_the_settings_that_differed_between_copies():
    """This script was configured by editing module constants, which is why
    four divergent copies existed in the tree. The settings that actually
    differed between them must be reachable as options."""
    from chiroflux.cv_histograms import histograms

    names = set(inspect.signature(histograms).parameters)
    # "ranges" covers what -op-range used to patch: the whole binning table is
    # now an input file, so no histogram range needs a code edit.
    for setting in ("out_dir", "ranges", "other_dir",
                    "other_weights", "correction_apply_to"):
        assert setting in names, f"{setting} is not settable from the CLI"


@pytest.mark.parametrize(
    "module_name, command_globals",
    [
        ("neighbours", ["slab_range"]),
        ("membrane_spatial",
         # water_z_range is deliberately absent: unlike the others it is never
         # assigned by the command and never read as a global by any helper —
         # it reaches everything that needs it as a parameter. Declaring it
         # global was a no-op, so there is nothing here for it to protect.
         ["N_WORKERS", "leaflets", "near_n", "slab_range"]),
    ],
)
def test_converted_scripts_still_publish_their_module_globals(
    module_name, command_globals
):
    """These commands came from `if __name__ == "__main__"` blocks whose
    assignments were module-level, and helper functions read them as globals.
    Moving the block into a function turns those into locals - a NameError at
    runtime, only on the code paths that use them. The command must declare
    them global."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "chiroflux" / f"{module_name}.py"
    tree = ast.parse(src.read_text())
    cmd = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == module_name
    )
    declared = {
        name for s in ast.walk(cmd) if isinstance(s, ast.Global) for name in s.names
    }
    missing = sorted(set(command_globals) - declared)
    assert not missing, f"{module_name}: not declared global -> {missing}"
