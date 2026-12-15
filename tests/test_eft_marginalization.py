"""Analytic marginalization of the linear EFT coefficients (development plan items 3.1-3.3).

Covered, on the synthetic DR2-like geometry of ``tests/eft_cases.py`` (Lya x Lya and
Lya x QSO with distortion matrices onto a model grid twice as fine):

- the default linear set (7 coefficients for the auto, 12 for joint-A, one parameter per
  coefficient spanning both correlations) and the refused configurations: coefficients
  entering the loops non-linearly, the excluded bGamma3_LYA, flat priors on the exactly
  degenerate counterterms of the cross alone;
- reconstruction model(c) = model(0) + sum_i c_i T_i in the distorted, masked data space,
  for full scaling and separate peak/smooth scale parameters (with bao_amp != 1 and
  multiplicative broadbands);
- the chi2 of the marginalization against a direct linear least-squares solve with
  templates from finite differences of the complete model, log det F, N_eff and -2 ln L;
- the marginal likelihood against a brute-force numerical integration over two
  coefficients;
- a subset of the linear coefficients sampled instead of marginalized (3.2), with the
  same Gaussian priors, against the full marginalization (profile chi2 and iminuit fit);
- the profile (``marginalization-log-det = False``) and marginal objectives, and the
  statistics written to the fit output;
- the Monte Carlo (Gaussian realization) path with marginalized EFT coefficients;
- the MIGRAD + HESSE restarts of the minimizer.
"""

import numpy as np
import pytest
from scipy.linalg import block_diag

from vega import VegaInterface
from vega.broadband_poly import BroadbandPolynomials
from vega.minimizer import Minimizer, needs_restart, read_minimizer_options
from vega.postprocess.fit_results import FitResults

from . import eft_cases

pytest.importorskip("eftkernels")

# Default linear EFT coefficients (development plan step 3.0), in template-stack order
LYA_LINEAR_SET = (
    "bPi3Par_LYA", "bdeltaPi2Par_LYA", "bKPi2Par_LYA", "bEtaPi2Par_LYA",
    "cs_LYA", "cs2_LYA", "cs4_LYA",
)  # fmt: skip
QSO_LINEAR_SET = ("bGamma3_QSO", "cs_QSO", "cs2_QSO", "cs4_QSO", "cx")
JOINT_LINEAR_SET = LYA_LINEAR_SET + QSO_LINEAR_SET
COUNTERTERMS = ("cs_LYA", "cs2_LYA", "cs4_LYA", "cs_QSO", "cs2_QSO", "cs4_QSO")

# Values of the linear coefficients for the reconstruction (order unity, alternating signs,
# so that the template contribution is a sizeable part of the model)
COEFFICIENT_VALUES = {
    name: 0.4 * (index % 3 + 1) * (-1) ** index for index, name in enumerate(JOINT_LINEAR_SET)
}

# Provisional default priors (mean, sigma) of the linear EFT coefficients (plan 3.0b report,
# accepted by the user as the provisional table; priors stay in the configs). bGamma3_QSO has
# a non-zero mean. Two coefficients are given flat priors here, so that the mixed case is
# covered as well.
GAUSSIAN_PRIORS = {
    "bPi3Par_LYA": (0.0, 2.0),
    "bdeltaPi2Par_LYA": (0.0, 2.0),
    "bKPi2Par_LYA": (0.0, 2.0),
    "bEtaPi2Par_LYA": (0.0, 2.0),
    "cs4_LYA": (0.0, 1.0),
    "bGamma3_QSO": (1.3, 1.0),
    "cs_QSO": (0.0, 10.0),
    "cs2_QSO": (0.0, 10.0),
    "cs4_QSO": (0.0, 10.0),
    "cx": (0.0, 100.0),
}

# Tolerance of the comparisons of chi2 values, set by the round-off of the linear algebra
# (the templates span model amplitudes ~1e4 times the data noise)
CHI2_RTOL = 1e-9


@pytest.fixture(scope="module")
def data_paths(tmp_path_factory):
    """Synthetic data and distortion-matrix files of both correlations."""
    return eft_cases.write_synthetic_correlations(tmp_path_factory.mktemp("eft_marg_data"))


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory):
    """Directory of the configs written by the tests."""
    return tmp_path_factory.mktemp("eft_marg_configs")


def build_interface(
    config_dir,
    data_paths,
    tag,
    linear_names=(),
    priors=None,
    sample=None,
    control=None,
    extra_sections=None,
    **options,
):
    """Build a VegaInterface of an EFT test configuration with marginalized coefficients.

    Parameters
    ----------
    config_dir : pathlib.Path
        Directory of the configs.
    data_paths : dict
        Synthetic data files (``data_paths`` fixture).
    tag : str
        Prefix of the config files.
    linear_names : tuple of str, optional
        Coefficients listed in ``[analytic marginalization]``.
    priors : dict, optional
        Gaussian priors ``{name: (mean, sigma)}`` written to ``[priors]``.
    sample : dict, optional
        ``[sample]`` section.
    control : dict, optional
        ``[control]`` section.
    extra_sections : dict, optional
        Other sections of the main config.
    **options
        Keyword arguments of ``eft_cases.write_eft_configs``.

    Returns
    -------
    VegaInterface
        The interface.
    """
    main_sections = {"control": dict(control or {}), "sample": dict(sample or {})}
    if linear_names:
        main_sections["analytic marginalization"] = dict.fromkeys(linear_names, "True")
    if priors:
        main_sections["priors"] = {
            name: f"gaussian {mean} {sigma}" for name, (mean, sigma) in priors.items()
        }
    main_sections |= extra_sections or {}

    main_path = eft_cases.write_eft_configs(
        config_dir, data_paths, main_sections=main_sections, tag=tag, **options
    )
    return VegaInterface(main_path)


def masked_vector(vega, model_cf):
    """Model of all correlations within the fitted bins, concatenated in data order."""
    return np.concatenate([model_cf[name][vega.data[name].model_mask] for name in vega.corr_items])


def masked_data(vega):
    """Data of all correlations within the fitted bins."""
    return np.concatenate([vega.data[name].masked_data_vec for name in vega.corr_items])


def block_precision(vega):
    """Precision of the fitted bins (block covariances, no global covariance)."""
    return block_diag(*[vega.data[name].inv_masked_cov for name in vega.corr_items])


def finite_difference_templates(reference, params, names):
    """Base model and unit-coefficient templates of the complete model, in the data space.

    The complete model is linear in these coefficients, so the differences
    model(e_i) - model(0) are the templates up to round-off.

    Parameters
    ----------
    reference : VegaInterface
        Interface without analytic marginalization (complete EFT model).
    params : dict
        Parameters of the other coefficients.
    names : tuple of str
        Linear coefficients.

    Returns
    -------
    base_model : 1D Array
        Model with the coefficients set to zero, within the fitted bins.
    templates : 2D Array
        Templates, shape (data_size, len(names)).
    """
    zero_coefficients = params | dict.fromkeys(names, 0.0)
    base_model = masked_vector(
        reference, reference.compute_model(zero_coefficients, run_init=False)
    )

    columns = []
    for name in names:
        unit_model = reference.compute_model(zero_coefficients | {name: 1.0}, run_init=False)
        columns.append(masked_vector(reference, unit_model) - base_model)

    return base_model, np.column_stack(columns)


def explicit_marginalization(residual, templates, precision, names, priors):
    """Direct solution of the linear least-squares problem with Gaussian/flat priors.

    Parameters
    ----------
    residual : 1D Array
        Data minus base model within the fitted bins.
    templates : 2D Array
        Templates, shape (data_size, num_coefficients).
    precision : 2D Array
        Precision matrix of the fitted bins.
    names : tuple of str
        Coefficients, in the column order of ``templates``.
    priors : dict
        Gaussian priors ``{name: (mean, sigma)}``; absent coefficients have flat priors.

    Returns
    -------
    dict
        ``coefficients``, ``chi2_data``, ``chi2_prior``, ``log_det_fisher``,
        ``num_effective`` and ``prior_sigmas``.
    """
    prior_means = np.array([priors.get(name, (0.0, np.inf))[0] for name in names])
    prior_sigmas = np.array([priors.get(name, (0.0, np.inf))[1] for name in names])
    prior_precision = 1 / prior_sigmas**2

    fisher = templates.T @ precision @ templates + np.diag(prior_precision)
    projection = templates.T @ precision @ residual + prior_precision * prior_means
    coefficients = np.linalg.solve(fisher, projection)

    fitted_residual = residual - templates @ coefficients
    chi2_data = fitted_residual @ precision @ fitted_residual
    gaussian = np.isfinite(prior_sigmas)
    chi2_prior = np.sum(((coefficients - prior_means)[gaussian] / prior_sigmas[gaussian]) ** 2)
    inverse_fisher = np.linalg.inv(fisher)

    return {
        "coefficients": coefficients,
        "chi2_data": chi2_data,
        "chi2_prior": chi2_prior,
        "log_det_fisher": np.linalg.slogdet(fisher)[1],
        "num_effective": len(names) - np.sum(prior_precision * np.diag(inverse_fisher)),
        "prior_sigmas": prior_sigmas,
    }


def relative_difference(model, reference):
    """max |model - reference| / max |reference|."""
    return np.max(np.abs(model - reference)) / np.max(np.abs(reference))


@pytest.fixture(scope="module")
def reference_interfaces(config_dir, data_paths):
    """Complete EFT models (no marginalization) with both scalings."""
    return {
        scaling: build_interface(config_dir, data_paths, f"reference_{scaling}", scaling=scaling)
        for scaling in ("separate", "full")
    }


@pytest.fixture(scope="module")
def joint_interfaces(config_dir, data_paths):
    """Joint-A with the 12 default linear coefficients marginalized, both scalings."""
    return {
        scaling: build_interface(
            config_dir,
            data_paths,
            f"joint_{scaling}",
            linear_names=JOINT_LINEAR_SET,
            priors=GAUSSIAN_PRIORS,
            scaling=scaling,
        )
        for scaling in ("separate", "full")
    }


# ----------------------------------------------------------------------------------------------
# Linear set and refused configurations
# ----------------------------------------------------------------------------------------------


def test_linear_set_spans_correlations(joint_interfaces):
    """One parameter per coefficient; the Lya coefficients enter the auto and the cross."""
    linear = joint_interfaces["full"].marginalization.linear
    assert linear.names == JOINT_LINEAR_SET
    assert not np.any(linear.is_fixed)
    assert linear.component_parameters["lyaxlya"] == list(LYA_LINEAR_SET)
    assert linear.component_parameters["lyaxqso"] == list(JOINT_LINEAR_SET)

    prior_sigmas = dict(zip(linear.names, linear.prior_sigmas))
    prior_means = dict(zip(linear.names, linear.prior_means))
    assert prior_sigmas["cx"] == 100.0 and np.isinf(prior_sigmas["cs_LYA"])
    assert prior_means["bGamma3_QSO"] == 1.3

    # The marginalized priors do not enter the prior chi2 of the sampled parameters
    assert not set(joint_interfaces["full"].priors) & set(JOINT_LINEAR_SET)


@pytest.mark.parametrize(
    "linear_names, message",
    [
        (("cs_LYA", "b2_LYA"), "b2_LYA: enters the EFT model"),
        (("bias_eta_LYA",), "bias_eta_LYA: enters the EFT model"),
        (("bGamma3_LYA",), "bGamma3_LYA: fixed to zero"),
        (("Pshot_QSO",), "Pshot_QSO: enters the EFT model"),
    ],
)
def test_refused_coefficients(config_dir, data_paths, linear_names, message):
    """Coefficients without an additive template cannot be marginalized."""
    with pytest.raises(ValueError, match=message):
        build_interface(
            config_dir, data_paths, "refused", linear_names=linear_names, scaling="full"
        )


def test_excluded_bgamma3_cannot_be_sampled(config_dir, data_paths):
    """bGamma3_LYA is fixed to zero by default and kept with eft-lya-bgamma3 = True."""
    parameters = eft_cases.eft_parameters() | {"bGamma3_LYA": 0.0}
    with pytest.raises(ValueError, match="eft-lya-bgamma3"):
        build_interface(
            config_dir,
            data_paths,
            "bgamma3_sampled",
            sample={"bGamma3_LYA": "-5 5 0 0.1"},
            parameters=parameters,
            correlations=("lyaxlya",),
        )

    vega = build_interface(
        config_dir,
        data_paths,
        "bgamma3_kept",
        linear_names=("bGamma3_LYA",),
        priors={"bGamma3_LYA": (0.0, 1.0)},
        model_options={"eft-lya-bgamma3": "True"},
        parameters=parameters,
        correlations=("lyaxlya",),
    )
    assert vega.marginalization.linear.names == ("bGamma3_LYA",)


def test_degenerate_flat_counterterms_refused_in_cross(config_dir, data_paths):
    """In the cross alone, two combinations of the six counterterms are exactly degenerate.

    They span k^2 P_lin x {1, mu^2, mu^4, mu^6}: flat priors are refused, Gaussian ones (which
    fix the degenerate directions) are accepted.
    """
    with pytest.raises(ValueError, match="degenerate|linearly dependent"):
        build_interface(
            config_dir,
            data_paths,
            "cross_flat",
            linear_names=COUNTERTERMS,
            correlations=("lyaxqso",),
            scaling="full",
        )

    vega = build_interface(
        config_dir,
        data_paths,
        "cross_gaussian",
        linear_names=COUNTERTERMS,
        priors=dict.fromkeys(COUNTERTERMS, (0.0, 2.0)),
        correlations=("lyaxqso",),
        scaling="full",
    )
    vega.chi2()

    # The data constrain at most four combinations: N_eff = tr[(F - Lambda) inv(F)] <= 4
    num_effective = vega.marginalization.linear.last_solution.num_effective
    assert 2 < num_effective < 4 + 1e-6


# ----------------------------------------------------------------------------------------------
# Reconstruction in the data space
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scaling", ["separate", "full"])
def test_reconstruction_in_data_space(scaling, joint_interfaces, reference_interfaces):
    """model(c) = model(0) + sum_i c_i T_i in the distorted, masked data space.

    The reference is the complete model (no templates) at the coefficients c; the
    marginalization evaluates the model at c = 0 and adds its distorted templates.
    """
    vega = joint_interfaces[scaling]
    reference = reference_interfaces[scaling]
    params = dict(COEFFICIENT_VALUES)
    if scaling == "separate":
        params["bao_amp"] = 0.93

    expected = masked_vector(reference, reference.compute_model(params, run_init=False))

    base_params = vega.marginalization.get_base_model_params(params)
    model_cf = vega.compute_model(base_params, run_init=False)
    coefficients = np.array([COEFFICIENT_VALUES[name] for name in JOINT_LINEAR_SET])
    vega.marginalization.linear.add_templates(model_cf, coefficients)
    reconstructed = masked_vector(vega, model_cf)

    # The template part is a sizeable fraction of the model
    base = masked_vector(vega, vega.compute_model(base_params, run_init=False))
    assert relative_difference(base, expected) > 1e-2
    assert relative_difference(reconstructed, expected) < 1e-10

    # The coefficients given in the parameters enter the model directly as well
    direct = masked_vector(vega, vega.compute_model(params, run_init=False))
    assert relative_difference(direct, expected) < 1e-10


def test_reconstruction_with_multiplicative_broadbands(config_dir, data_paths):
    """The templates go through the pre- and post-distortion multiplicative broadbands."""
    broadband = {"bb1": "mul pre r,mu 0:2:1 0:2:2", "bb2": "mul post rp,rt 0:1:1 0:1:1"}

    # Non-zero values for every coefficient of both polynomials
    bb_values = {}
    for index, setup in enumerate(broadband.values()):
        kind, position, coordinates, first_powers, second_powers = setup.split()
        term = {
            "name": f"BB-lyaxlya-{index} {kind} {position} {coordinates}",
            "r1_config": tuple(int(value) for value in first_powers.split(":")),
            "r2_config": tuple(int(value) for value in second_powers.split(":")),
        }
        for number, name in enumerate(BroadbandPolynomials.get_coefficient_names(term)):
            bb_values[name] = 0.02 * (-1) ** number / (number + 1)
    options = {
        "correlations": ("lyaxlya",),
        "correlation_sections": {"broadband": broadband},
        "parameters": eft_cases.eft_parameters() | bb_values,
    }
    reference = build_interface(config_dir, data_paths, "bb_reference", **options)
    vega = build_interface(
        config_dir, data_paths, "bb_marg", linear_names=LYA_LINEAR_SET, **options
    )
    assert set(bb_values) <= set(vega.params)

    params = {name: COEFFICIENT_VALUES[name] for name in LYA_LINEAR_SET} | {"bao_amp": 0.9}
    expected = masked_vector(reference, reference.compute_model(params, run_init=False))

    model_cf = vega.compute_model(vega.marginalization.get_base_model_params(params), False)
    coefficients = np.array([params[name] for name in LYA_LINEAR_SET])
    vega.marginalization.linear.add_templates(model_cf, coefficients)
    assert relative_difference(masked_vector(vega, model_cf), expected) < 1e-10


# ----------------------------------------------------------------------------------------------
# Marginal chi2, log det F and likelihood
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scaling", ["separate", "full"])
def test_chi2_matches_explicit_linear_solve(scaling, joint_interfaces, reference_interfaces):
    """Profile chi2, coefficients, log det F, N_eff and -2 ln L against a direct solve."""
    vega = joint_interfaces[scaling]
    reference = reference_interfaces[scaling]
    params = {"bias_LYA": -0.121, "growth_rate": 0.95}

    base_model, templates = finite_difference_templates(reference, params, JOINT_LINEAR_SET)
    precision = block_precision(vega)
    expected = explicit_marginalization(
        masked_data(vega) - base_model, templates, precision, JOINT_LINEAR_SET, GAUSSIAN_PRIORS
    )

    chi2 = vega.chi2(params)
    solution = vega.marginalization.linear.last_solution
    assert chi2 == pytest.approx(expected["chi2_data"] + expected["chi2_prior"], rel=CHI2_RTOL)
    assert solution.data_chi2 == pytest.approx(expected["chi2_data"], rel=CHI2_RTOL)
    assert solution.prior_chi2 == pytest.approx(expected["chi2_prior"], rel=1e-7)
    assert solution.log_det_normal_matrix == pytest.approx(expected["log_det_fisher"], abs=1e-7)
    assert solution.num_effective == pytest.approx(expected["num_effective"], abs=1e-9)
    assert 0 < solution.num_effective < len(JOINT_LINEAR_SET)

    errors = solution.coefficient_errors
    assert np.all(np.abs(solution.coefficients - expected["coefficients"]) < 1e-6 * errors)

    # Marginal objective and likelihood: log det F + sum(log sigma^2) - num_flat log(2 pi)
    assert vega.fit_objective(params) == pytest.approx(
        chi2 + expected["log_det_fisher"], rel=CHI2_RTOL
    )
    sigmas = expected["prior_sigmas"]
    gaussian = np.isfinite(sigmas)
    log_normalization = (
        expected["log_det_fisher"]
        + np.sum(np.log(sigmas[gaussian] ** 2))
        - np.sum(~gaussian) * np.log(2 * np.pi)
    )
    data_size = templates.shape[0]
    log_det_covariance = -np.linalg.slogdet(precision)[1]
    minus_two_log_lik = (
        chi2 + data_size * np.log(2 * np.pi) + log_det_covariance + log_normalization
    )
    assert -2 * vega.log_lik(params) == pytest.approx(minus_two_log_lik, rel=CHI2_RTOL)


def test_marginal_likelihood_brute_force_integration(config_dir, data_paths):
    """-2 ln L of the marginalization equals a numerical integral over two coefficients.

    The likelihood of the complete model, exp(-chi2_data(c) / 2) / sqrt(det 2 pi C), times the
    normalized Gaussian prior of (cs_LYA, cs2_LYA), is integrated on a grid of +-10 posterior
    standard deviations with 241 nodes per dimension (trapezoidal rule, exponentially
    convergent for a Gaussian integrand).
    """
    names = ("cs_LYA", "cs2_LYA")
    priors = {"cs_LYA": (0.1, 0.5), "cs2_LYA": (-0.2, 0.8)}
    options = {"correlations": ("lyaxlya",), "scaling": "full"}
    reference = build_interface(config_dir, data_paths, "brute_reference", **options)
    vega = build_interface(
        config_dir, data_paths, "brute_marg", linear_names=names, priors=priors, **options
    )

    base_model, templates = finite_difference_templates(reference, {}, names)
    residual = masked_data(vega) - base_model
    precision = block_precision(vega)
    data_size = residual.size
    log_det_covariance = -np.linalg.slogdet(precision)[1]

    # Grid centred on the posterior mean, in units of the posterior standard deviations
    solution = explicit_marginalization(residual, templates, precision, names, priors)
    centre, posterior_sigmas = solution["coefficients"], None
    fisher = templates.T @ precision @ templates + np.diag(
        [1 / priors[name][1] ** 2 for name in names]
    )
    posterior_sigmas = np.sqrt(np.diag(np.linalg.inv(fisher)))
    offsets = np.linspace(-10, 10, 241)
    grid_1 = centre[0] + posterior_sigmas[0] * offsets
    grid_2 = centre[1] + posterior_sigmas[1] * offsets
    coefficient_grid = np.stack(np.meshgrid(grid_1, grid_2, indexing="ij"), axis=-1)

    # chi2 of the data at every grid point, written out from the residuals
    fitted_residuals = residual - coefficient_grid @ templates.T
    chi2_data = np.einsum("...i,ij,...j->...", fitted_residuals, precision, fitted_residuals)

    log_prior = np.zeros(coefficient_grid.shape[:2])
    for index, name in enumerate(names):
        mean, sigma = priors[name]
        log_prior += -0.5 * ((coefficient_grid[..., index] - mean) / sigma) ** 2
        log_prior += -0.5 * np.log(2 * np.pi * sigma**2)

    log_integrand = (
        -0.5 * chi2_data
        - 0.5 * data_size * np.log(2 * np.pi)
        - 0.5 * log_det_covariance
        + log_prior
    )
    offset = log_integrand.max()
    integral = np.trapezoid(np.trapezoid(np.exp(log_integrand - offset), grid_2, axis=1), grid_1)
    log_evidence = offset + np.log(integral)

    assert vega.log_lik() == pytest.approx(log_evidence, abs=1e-8)

    # The profile option drops the integration: -2 ln L = chi2_min + n ln 2 pi + ln det C
    profile = build_interface(
        config_dir,
        data_paths,
        "brute_profile",
        linear_names=names,
        priors=priors,
        control={"marginalization-log-det": "False"},
        **options,
    )
    chi2_min = solution["chi2_data"] + solution["chi2_prior"]
    assert profile.fit_objective() == pytest.approx(chi2_min, rel=CHI2_RTOL)
    assert -2 * profile.log_lik() == pytest.approx(
        chi2_min + data_size * np.log(2 * np.pi) + log_det_covariance, rel=CHI2_RTOL
    )


# ----------------------------------------------------------------------------------------------
# Sampled subset (3.2), profile and marginal objectives, outputs
# ----------------------------------------------------------------------------------------------


def test_sampled_subset_matches_marginalization(config_dir, data_paths, joint_interfaces):
    """Sampling cs_LYA and cx (same Gaussian priors) instead of marginalizing them.

    At fixed non-linear parameters the profile chi2 with the subset at its conditional best
    fit equals the full marginalization, and an iminuit fit of the subset (profile
    objective) recovers the best-fit coefficients and the chi2. With the marginal objective
    the fit is the same: log det F of the remaining coefficients does not depend on them.
    """
    sampled = ("cs_LYA", "cx")
    marginalized = tuple(name for name in JOINT_LINEAR_SET if name not in sampled)
    full = joint_interfaces["full"]
    chi2_full = full.chi2()
    solution = full.marginalization.linear.last_solution
    best_fit = {name: solution.coefficients[JOINT_LINEAR_SET.index(name)] for name in sampled}

    for log_det in ("False", "True"):
        subset = build_interface(
            config_dir,
            data_paths,
            f"subset_{log_det}",
            linear_names=marginalized,
            priors=GAUSSIAN_PRIORS,
            sample={name: f"-1e3 1e3 {0.1 * (i + 1)} 0.05" for i, name in enumerate(sampled)},
            control={"marginalization-log-det": log_det},
            scaling="full",
        )
        assert set(subset.priors) == {"cx"}
        assert subset.chi2(best_fit) == pytest.approx(chi2_full, rel=CHI2_RTOL)

        subset.minimize()
        values = subset.bestfit.values
        errors = subset.bestfit.errors
        # MIGRAD stops at EDM < 2e-4: offsets ~ sqrt(2 EDM) sigma, chi2 excess ~ EDM
        for name in sampled:
            assert abs(values[name] - best_fit[name]) < 0.05 * errors[name]
        assert subset.fit_statistics["chi2"] == pytest.approx(chi2_full, abs=1e-3)
        assert subset.fit_statistics["chi2_prior_nonlinear"] > 0


def test_profile_and_marginal_objectives(config_dir, data_paths, joint_interfaces):
    """The option only changes the log det F term of the objective and of ln L."""
    marginal = joint_interfaces["full"]
    profile = build_interface(
        config_dir,
        data_paths,
        "profile_full",
        linear_names=JOINT_LINEAR_SET,
        priors=GAUSSIAN_PRIORS,
        control={"marginalization-log-det": "False"},
        scaling="full",
    )
    params = {"growth_rate": 0.93}

    chi2 = marginal.chi2(params)
    log_det = marginal.marginalization.linear.last_solution.log_det_normal_matrix
    log_normalization = marginal.marginalization.linear.last_solution.log_normalization
    assert profile.chi2(params) == pytest.approx(chi2, rel=1e-12)
    assert profile.fit_objective(params) == pytest.approx(chi2, rel=1e-12)
    assert marginal.fit_objective(params) == pytest.approx(chi2 + log_det, rel=1e-12)
    assert profile.log_lik(params) - marginal.log_lik(params) == pytest.approx(
        0.5 * log_normalization, rel=1e-9
    )


def test_fit_outputs(config_dir, data_paths, tmp_path):
    """The fit statistics are reported and written; existing output fields are kept."""
    vega = build_interface(
        config_dir,
        data_paths,
        "outputs",
        linear_names=LYA_LINEAR_SET,
        priors={name: GAUSSIAN_PRIORS[name] for name in LYA_LINEAR_SET if name in GAUSSIAN_PRIORS}
        | {"growth_rate": (0.97, 0.2)},
        sample={"growth_rate": "0.5 1.5 0.95 0.05"},
        control={"use_template_growth_rate": "False"},
        parameters=eft_cases.eft_parameters() | {"growth_rate": 0.96},
        correlations=("lyaxlya",),
        scaling="full",
    )
    vega.output.outfile = str(tmp_path / "fit.fits")
    vega.minimize()

    statistics = vega.fit_statistics
    total = (
        statistics["chi2_data"]
        + statistics["chi2_prior_linear"]
        + statistics["chi2_prior_nonlinear"]
    )
    assert statistics["chi2"] == pytest.approx(total, rel=1e-12)
    assert statistics["objective"] == pytest.approx(
        statistics["chi2"] + statistics["log_det_fisher"], rel=1e-12
    )
    assert statistics["objective"] == pytest.approx(vega.bestfit.fmin.fval, rel=1e-10)
    assert statistics["chi2_prior_nonlinear"] > 0 and statistics["chi2_prior_linear"] > 0
    assert 0 < statistics["num_effective_linear"] <= len(LYA_LINEAR_SET)
    assert vega.chisq == statistics["chi2"]

    vega.output.write_results(
        vega.bestfit_model, vega.params, vega.minimizer, vega.bestfit_corr_stats
    )
    results = FitResults(tmp_path / "fit.fits", no_chain=True)
    assert results.chisq == pytest.approx(statistics["chi2"])
    for key in ("chi2_data", "chi2_prior_linear", "chi2_prior_nonlinear", "log_det_fisher"):
        assert results.fit_statistics[key] == pytest.approx(statistics[key])
    assert results.fit_statistics["objective"] == pytest.approx(statistics["objective"])
    assert results.fit_statistics["marginalization_log_det"]
    assert set(results.marginalized_params) == set(LYA_LINEAR_SET)

    table = vega.minimizer.linear_coefficient_table
    assert list(table["names"]) == list(LYA_LINEAR_SET)
    assert np.all(np.asarray(table["errors"]) > 0)


# ----------------------------------------------------------------------------------------------
# Monte Carlo path
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scaling", ["separate", "full"])
def test_monte_carlo_forecast_recovers_coefficients(config_dir, data_paths, scaling):
    """A noiseless mock of the complete model is fitted exactly by the marginalization.

    The mock input is the model at the [parameters] values of the marginalized coefficients
    (flat priors), so the recovered coefficients are those values and the chi2 vanishes.
    """
    parameters = eft_cases.eft_parameters() | COEFFICIENT_VALUES
    vega = build_interface(
        config_dir,
        data_paths,
        f"mc_{scaling}",
        linear_names=JOINT_LINEAR_SET,
        control={"forecast": "True"},
        extra_sections={"monte carlo": {}, "mc parameters": {}},
        parameters=parameters,
        scaling=scaling,
    )
    vega.initialize_monte_carlo()
    assert vega.monte_carlo

    chi2, marg_coeff = vega.chi2(return_marg_coeff=True)
    assert chi2 == pytest.approx(0, abs=1e-8)
    expected = [COEFFICIENT_VALUES[name] for name in JOINT_LINEAR_SET]
    np.testing.assert_allclose(marg_coeff["linear"], expected, rtol=1e-7, atol=1e-9)


def test_monte_carlo_fits_with_noise(config_dir, data_paths):
    """Gaussian realizations of the joint-A model are fitted with marginalized coefficients."""
    vega = build_interface(
        config_dir,
        data_paths,
        "mc_noise",
        linear_names=JOINT_LINEAR_SET,
        priors=GAUSSIAN_PRIORS,
        extra_sections={
            "monte carlo": {"growth_rate": "0.5 1.5 0.95 0.05"},
            "mc parameters": {},
        },
        control={"mc_seed": "3"},
        scaling="full",
    )
    vega.initialize_monte_carlo()
    vega.analysis.run_monte_carlo(vega.get_fiducial_for_monte_carlo(), num_mocks=2, seed=5)

    growth_rate = vega.analysis.mc_bestfits["growth_rate"]
    assert growth_rate.shape == (2, 2)
    assert all(vega.analysis.mc_valid_minima)
    assert np.all(np.abs(growth_rate[:, 0] - vega.params["growth_rate"]) < 5 * growth_rate[:, 1])


# ----------------------------------------------------------------------------------------------
# MIGRAD restarts
# ----------------------------------------------------------------------------------------------


def rosenbrock_chi2(params):
    """Rosenbrock valley as a chi2: minimum 0 at (1, 1), slow for MIGRAD from (-1.2, 1)."""
    x_value, y_value = params["x_value"], params["y_value"]
    return (1 - x_value) ** 2 + 100 * (y_value - x_value**2) ** 2


ROSENBROCK_SAMPLE = {
    "limits": {"x_value": (None, None), "y_value": (None, None)},
    "values": {"x_value": -1.2, "y_value": 1.0},
    "errors": {"x_value": 0.1, "y_value": 0.1},
    "fix": {"x_value": False, "y_value": False},
}


def test_migrad_restarts():
    """MIGRAD stopped early by its call limit is restarted (with HESSE) until valid."""
    without_restarts = Minimizer(rosenbrock_chi2, ROSENBROCK_SAMPLE, max_restarts=0, max_calls=40)
    without_restarts.minimize()
    assert not without_restarts.fmin.is_valid
    assert without_restarts.num_restarts == 0

    with_restarts = Minimizer(rosenbrock_chi2, ROSENBROCK_SAMPLE, max_restarts=20, max_calls=40)
    with_restarts.minimize()
    assert with_restarts.num_restarts > 0
    assert with_restarts.fmin.is_valid and not needs_restart(with_restarts.fmin)
    x_error = with_restarts.errors["x_value"]
    assert abs(with_restarts.values["x_value"] - 1.0) < 0.1 * x_error

    # The restarts stop at the maximum number even if the minimum is still invalid
    limited = Minimizer(rosenbrock_chi2, ROSENBROCK_SAMPLE, max_restarts=1, max_calls=10)
    limited.minimize()
    assert limited.num_restarts == 1 and needs_restart(limited.fmin)

    # A valid first minimum needs one HESSE call and no restart
    converged = Minimizer(rosenbrock_chi2, ROSENBROCK_SAMPLE, max_restarts=3)
    converged.minimize()
    assert converged.num_restarts == 0 and converged.fmin.is_valid


def test_minimizer_options():
    """migrad-max-restarts is read from [control]; negative values are refused.

    The default is 2 restarts with EFT correlations and 0 (a single MIGRAD run, as in
    earlier versions) without them.
    """
    import configparser

    config = configparser.ConfigParser()
    config["control"] = {}
    assert read_minimizer_options(config["control"], uses_eft=True) == {"max_restarts": 2}
    assert read_minimizer_options(None, uses_eft=True) == {"max_restarts": 2}
    assert read_minimizer_options(config["control"]) == {"max_restarts": 0}
    assert read_minimizer_options(None) == {"max_restarts": 0}
    config["control"]["migrad-max-restarts"] = "0"
    assert read_minimizer_options(config["control"]) == {"max_restarts": 0}
    config["control"]["migrad-max-restarts"] = "-1"
    with pytest.raises(ValueError, match="migrad-max-restarts"):
        read_minimizer_options(config["control"])
