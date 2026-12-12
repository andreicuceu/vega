#!/usr/bin/env python
"""Generate the regression fixtures of ``tests/test_regression_models.py``.

This script is never run by pytest. Run it only to create the fixtures, or to update them after
a deliberate change of the model (and say so in the commit message):

    OMP_NUM_THREADS=1 python tests/generate_regression_fixtures.py [--cases CASE ...]

Vega is imported from the checkout that contains this script.

For each case of ``regression_cases.CASES`` it

1. writes the configs with ``vega.BuildConfig`` and stores them, with placeholders for the
   run-dependent paths, in ``data/regression/configs/<case>/``;
2. writes these stored configs back with the paths of this run and initializes ``VegaInterface``
   from them, so that the fixtures are computed from exactly the configs the test reads;
3. evaluates the model correlations, chi2 and log-likelihood at the fiducial and shifted
   parameters (``regression_cases.evaluate_regression_outputs``) and saves them, in float64,
   to ``data/regression/<case>.npz``.

The provenance (Vega commit, package versions, generation command, case descriptions and
parameters) is written to ``data/regression/provenance.json``. The test reads the shifted
parameters from there.
"""

import argparse
import gc
import json
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

# Import Vega from the checkout containing this script, not from another installation (e.g. an
# editable install of a different checkout): the fixtures must describe this source tree
SOURCE_DIR = Path(__file__).resolve().parents[1]
if (SOURCE_DIR / "vega" / "__init__.py").is_file():
    sys.path.insert(0, str(SOURCE_DIR))

import regression_cases  # noqa: E402
from regression_cases import CASES, REGRESSION_DIR, TESTS_DIR  # noqa: E402

import vega  # noqa: E402

PROVENANCE_PATH = REGRESSION_DIR / "provenance.json"

# Packages whose versions can change the numbers
PACKAGES = ["vega", "numpy", "scipy", "mcfit", "numba", "astropy", "picca", "iminuit"]


def get_vega_commit():
    """Commit and state of the Vega checkout the fixtures are generated with.

    Returns
    -------
    dict
        ``commit`` (full hash, or None outside a git checkout) and ``dirty`` (whether tracked
        files other than the fixtures differ from the commit).
    """
    source_dir = TESTS_DIR.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "vega"],
            cwd=source_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "vega_package_modified": None}

    return {"commit": commit, "vega_package_modified": bool(status)}


def get_package_versions():
    """Versions of the packages that enter the model calculation.

    Returns
    -------
    dict
        Package name -> version string (None if not installed).
    """
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    return versions


def generate_case(case_name, work_dir):
    """Write the config templates and the fixture of one case.

    Parameters
    ----------
    case_name : str
        Key of ``regression_cases.CASES``.
    work_dir : pathlib.Path
        Scratch directory for the inputs and configs.

    Returns
    -------
    dict
        Provenance entry of the case: description, parameters, shifted parameters, keys and
        size of the fixture, and the time taken to initialize and evaluate the model.
    """
    from vega import VegaInterface

    case = CASES[case_name]
    inputs_dir = regression_cases.write_regression_inputs(work_dir / "inputs")

    build_dir = work_dir / "build" / case_name
    regression_cases.build_case_configs(case_name, inputs_dir, build_dir)
    regression_cases.store_config_templates(case_name, build_dir, inputs_dir)
    main_path = regression_cases.materialize_case_configs(
        case_name, inputs_dir, work_dir / "run" / case_name
    )

    start_time = time.perf_counter()
    vega_interface = VegaInterface(str(main_path))
    init_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    outputs = regression_cases.evaluate_regression_outputs(
        vega_interface, case["shifted_parameters"]
    )
    evaluation_time = time.perf_counter() - start_time

    fixture_path = REGRESSION_DIR / f"{case_name}.npz"
    np.savez_compressed(fixture_path, **outputs)

    summary = {
        "description": case["description"],
        "fixture": fixture_path.name,
        "fixture_bytes": fixture_path.stat().st_size,
        "keys": sorted(outputs),
        "chi2": {
            point: float(outputs[point + regression_cases.KEY_SEPARATOR + "chi2"])
            for point in ["fiducial", "shifted", "repeat"]
        },
        "parameters": case["parameters"],
        "shifted_parameters": case["shifted_parameters"],
        "init_seconds": round(init_time, 2),
        "evaluation_seconds": round(evaluation_time, 2),
    }

    del vega_interface
    gc.collect()

    return summary


def main():
    """Parse the arguments, generate the fixtures and write the provenance record."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=sorted(CASES),
        default=sorted(CASES),
        help="Cases to generate (default: all). The provenance of the others is kept.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch directory for inputs and configs (default: a temporary directory).",
    )
    args = parser.parse_args()

    vega_path = Path(vega.__file__).resolve()
    print(f"Using Vega from {vega_path.parent}")
    if (SOURCE_DIR / "vega").is_dir() and SOURCE_DIR not in vega_path.parents:
        raise RuntimeError(f"Vega imported from {vega_path}, not from the checkout {SOURCE_DIR}.")

    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)

    provenance = {"cases": {}}
    if PROVENANCE_PATH.exists():
        provenance = json.loads(PROVENANCE_PATH.read_text())

    with tempfile.TemporaryDirectory() as temporary_dir:
        work_dir = args.work_dir if args.work_dir is not None else Path(temporary_dir)
        for case_name in args.cases:
            print(f"Generating the regression fixture of {case_name}")
            provenance["cases"][case_name] = generate_case(case_name, work_dir.resolve())

    provenance.update(
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "generation_command": "OMP_NUM_THREADS=1 python tests/generate_regression_fixtures.py "
            + " ".join(sys.argv[1:]),
            "vega_source": get_vega_commit(),
            "package_versions": get_package_versions(),
            "platform": platform.platform(),
            "data": (
                "tests/data correlations cf_lya-exp, cf_lyb-exp, xcf_lya-exp, xcf_lyb-exp "
                "(identity covariance and distortion matrices) with the cosmology "
                f"{regression_cases.DATA_FILE_COSMOLOGY} added to the header; synthetic "
                "stacked forest weights and tests/data/qsoauto_zcat.fits for the new-metal "
                "matrices (see tests/regression_cases.py)"
            ),
            "fiducial_template": regression_cases.FIDUCIAL_TEMPLATE,
        }
    )
    provenance["cases"] = dict(sorted(provenance["cases"].items()))
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {PROVENANCE_PATH}")


if __name__ == "__main__":
    main()
