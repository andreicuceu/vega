"""Regression tests of the BAO and Arinyo full-shape models against stored fixtures.

The fixtures in ``tests/data/regression`` hold the model correlations, chi2 and log-likelihood
of the joint fit of the four Lya correlations of ``tests/data`` for four model configurations
(``regression_cases.CASES``), computed with Vega 1.8.1 at commit a4e8b97 by
``tests/generate_regression_fixtures.py``; ``tests/data/regression/provenance.json`` records how.
Refactors of the model code must reproduce them to the tolerances below. If a change of the
model is intended, regenerate the fixtures with the generator and say so in the commit.

Tolerances
----------
- Model correlations: ``rtol = 1e-12`` with ``atol = 1e-15``. The models peak at
  max|xi| ~ 0.015 (autos) and 0.15 (crosses) at r ~ 10 Mpc/h, and have typical values
  |xi| ~ 1e-5 - 1e-3 at r > 30 Mpc/h. The Hankel transforms (FFTLog) sum terms of the order of
  max|xi|, so a mere reordering of floating-point operations changes every bin by up to
  ~ 1e-16 * max|xi| ~ 1e-17. ``atol = 1e-15`` (100 times more) keeps the bins near the zero
  crossings of xi from failing on such round-off, while it is still 1e-12 of a typical
  |xi| ~ 1e-3: any change of the model larger than one part in 1e12 of its typical amplitude
  fails.
- chi2: ``rtol = 1e-10``. The test data have identity covariance matrices, so the chi2 values
  are small (~ 0.1) sums of squared residuals, and 1e-10 of them is far below any physical
  change of the model.
- log-likelihood: ``rtol = 1e-12``. It is dominated by the normalization of the identity
  covariance (-N/2 log 2 pi ~ -1e4), so the chi2 comparison is the sensitive one.
- Marginalized coefficients: ``rtol = 1e-10`` with ``atol = 1e-12 * max|coefficient|``, as they
  are solutions of linear systems with a condition number well above 1.
"""

import contextlib
import io
import json

import numpy as np
import pytest

from vega import VegaInterface

from . import regression_cases
from .regression_cases import CASES, KEY_SEPARATOR, REGRESSION_DIR

XI_RTOL = 1e-12
XI_ATOL = 1e-15
CHI2_RTOL = 1e-10
LOG_LIK_RTOL = 1e-12
COEFFICIENT_RTOL = 1e-10
COEFFICIENT_RELATIVE_ATOL = 1e-12

PROVENANCE = json.loads((REGRESSION_DIR / "provenance.json").read_text())


@pytest.fixture(scope="module")
def inputs_dir(tmp_path_factory):
    """Inputs derived from ``tests/data``, written once for all cases.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory of temporary directories.

    Returns
    -------
    pathlib.Path
        Directory written by ``regression_cases.write_regression_inputs``.
    """
    return regression_cases.write_regression_inputs(tmp_path_factory.mktemp("regression_inputs"))


def get_tolerances(key, reference):
    """Relative and absolute tolerance of a fixture array.

    Parameters
    ----------
    key : str
        Fixture key, ``<point>__<correlation>__<quantity>`` or ``<point>__<quantity>``.
    reference : numpy.ndarray
        Reference values.

    Returns
    -------
    tuple of float
        ``(rtol, atol)``.
    """
    quantity = key.split(KEY_SEPARATOR)[-1]
    if quantity.startswith("xi_"):
        return XI_RTOL, XI_ATOL
    if quantity == "chi2":
        return CHI2_RTOL, 0.0
    if quantity == "log_lik":
        return LOG_LIK_RTOL, 0.0
    if quantity == "marg_coeff":
        return COEFFICIENT_RTOL, COEFFICIENT_RELATIVE_ATOL * np.max(np.abs(reference))

    raise ValueError(f"Unknown fixture quantity {quantity}")


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_model_matches_regression_fixture(case_name, inputs_dir, tmp_path):
    """The model correlations, chi2 and log-likelihood of a case match its fixture.

    The configs of the case are the stored templates of ``tests/data/regression/configs``
    (independent of ``BuildConfig``), written with the paths of this run. The model is
    evaluated at the fiducial, shifted and again fiducial parameters, in the order of the
    generator, and every array of the fixture is compared with the tolerances of the module
    docstring. All mismatches are reported together.

    Parameters
    ----------
    case_name : str
        Key of ``regression_cases.CASES``.
    inputs_dir : pathlib.Path
        Inputs derived from ``tests/data``.
    tmp_path : pathlib.Path
        Directory of the configs of this run.
    """
    main_path = regression_cases.materialize_case_configs(case_name, inputs_dir, tmp_path)
    shifted_parameters = PROVENANCE["cases"][case_name]["shifted_parameters"]

    with contextlib.redirect_stdout(io.StringIO()):
        vega_interface = VegaInterface(str(main_path))
        outputs = regression_cases.evaluate_regression_outputs(vega_interface, shifted_parameters)
    del vega_interface

    with np.load(REGRESSION_DIR / f"{case_name}.npz") as fixture:
        references = {key: fixture[key] for key in fixture.files}

    assert sorted(outputs) == sorted(references), "The computed quantities differ from the fixture"

    # Compare everything before failing, to report the extent of a regression at once
    mismatches = []
    for key, reference in sorted(references.items()):
        computed = outputs[key]
        if computed.shape != reference.shape:
            mismatches.append(f"{key}: shape {computed.shape} != {reference.shape}")
            continue

        rtol, atol = get_tolerances(key, reference)
        within_tolerance = np.isclose(computed, reference, rtol=rtol, atol=atol)
        if not np.all(within_tolerance):
            difference = np.abs(computed - reference)
            relative_difference = difference / np.maximum(np.abs(reference), np.finfo(float).tiny)
            mismatches.append(
                f"{key}: {np.sum(~within_tolerance)}/{reference.size} values out of tolerance "
                f"(rtol={rtol:.0e}, atol={atol:.0e}); max abs diff {difference.max():.3e}, "
                f"max rel diff {relative_difference.max():.3e}"
            )

    assert not mismatches, f"{case_name} differs from its regression fixture:\n" + "\n".join(
        mismatches
    )


def test_repeat_point_matches_fiducial_point():
    """The stored repeat evaluation equals the fiducial one bit for bit in every fixture.

    This checks the fixtures themselves: with the code that generated them, evaluating the
    model at other parameters and back left no trace in the result.
    """
    for case_name in sorted(CASES):
        with np.load(REGRESSION_DIR / f"{case_name}.npz") as fixture:
            repeat_keys = [key for key in fixture.files if key.startswith("repeat" + KEY_SEPARATOR)]
            assert repeat_keys
            for key in repeat_keys:
                fiducial_key = "fiducial" + key.removeprefix("repeat")
                np.testing.assert_array_equal(fixture[key], fixture[fiducial_key], err_msg=key)
