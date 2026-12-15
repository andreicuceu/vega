"""Tests of the one-loop EFT model wired into ``Model`` and ``VegaInterface`` (plan 2.4-2.5).

Covered, on the synthetic DR2-like geometry of ``tests/eft_cases.py`` (Lya x Lya and
Lya x QSO, distortion matrices onto a model grid twice as fine, z_eff = 2.40 != z_fid):

- the full chain (``VegaInterface.compute_model`` and ``chi2``) against an independent
  assembly from a freshly prepared backend, the stacked transform, hand-made AP
  rescaling, bias evolution and growth scaling, and the distortion matrix, for separate
  peak/smooth scale parameters and for full scaling;
- the full component with full scaling equals the wiggle + smooth components with equal
  scale parameters and bao_amp = 1;
- ``set_linear_cosmology`` rebuilds the EFT model (reinstalling restores xi bit for bit;
  P_lin -> 2 P_lin equals sigma8_ratio = sqrt(2));
- the fiducial growth rate at z_eff and the growth normalization at z_eff;
- the template stack: reconstruction of the complete model and the one-product distortion;
- broadbands on the EFT path; the EFT parameters in [sample] (defaults, minimization);
- the configuration errors of the EFT path;
- the Kaiser limit (``eft-kaiser-only``) against Vega's standard Kaiser model.
"""

import configparser
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from vega import VegaInterface
from vega.broadband_poly import BroadbandPolynomials
from vega.eft_power_spectrum import EFTPowerSpectrum
from vega.model import Model, uses_full_eft_scaling
from vega.pktoxi import PktoXi
from vega.scale_parameters import ScaleParameters
from vega.utils import find_file

from . import eft_cases
from .eft_cases import Z_EFF

pytest.importorskip("eftkernels")

# Default linear EFT coefficients of each correlation (development plan step 3.0), in the
# order of the template stack: 7 for the auto, 12 for the cross
LYA_LINEAR_SET = (
    "bPi3Par_LYA", "bdeltaPi2Par_LYA", "bKPi2Par_LYA", "bEtaPi2Par_LYA",
    "cs_LYA", "cs2_LYA", "cs4_LYA",
)  # fmt: skip
EXPECTED_LINEAR_SETS = {
    "lyaxlya": LYA_LINEAR_SET,
    "lyaxqso": LYA_LINEAR_SET + ("bGamma3_QSO", "cs_QSO", "cs2_QSO", "cs4_QSO", "cx"),
}


@pytest.fixture(scope="module")
def data_paths(tmp_path_factory):
    """Synthetic data and distortion-matrix files of both correlations."""
    return eft_cases.write_synthetic_correlations(tmp_path_factory.mktemp("eft_data"))


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory):
    """Directory of the configs written by the tests."""
    return tmp_path_factory.mktemp("eft_configs")


def build_interface(config_dir, data_paths, tag, **options):
    """Build a VegaInterface of an EFT test configuration (see ``write_eft_configs``)."""
    return VegaInterface(eft_cases.write_eft_configs(config_dir, data_paths, tag=tag, **options))


@pytest.fixture(scope="module")
def separate_interface(config_dir, data_paths):
    """EFT run with separate peak/smooth scale parameters."""
    return build_interface(config_dir, data_paths, "separate", scaling="separate")


@pytest.fixture(scope="module")
def full_interface(config_dir, data_paths):
    """EFT run with full scaling (full-shape, full-shape-alpha)."""
    return build_interface(config_dir, data_paths, "full", scaling="full")


# ----------------------------------------------------------------------------------------------
# Independent assembly of the model
# ----------------------------------------------------------------------------------------------


def phi_alpha_scale_parameters(params, phi_name, alpha_name):
    """(alpha_par, alpha_perp) of the phi_alpha parametrization."""
    phi, alpha = params[phi_name], params[alpha_name]
    return alpha / np.sqrt(phi), alpha * np.sqrt(phi)


def independent_eft_model(vega, name, params, scaling):
    """Distorted EFT correlation function assembled independently of ``Model``.

    The linear inputs at z_eff are computed here from the template (growth-factor ratio of
    the installed cosmology, f_fid(z_eff) = F_ZREF f_V(z_eff) / f_V(z_fid)) and installed in
    a new backend. The AP rescaling, bias evolution ((1 + z) / (1 + z_eff))^(alpha_1 +
    alpha_2) and growth scaling D^2(z) / D^2(z_eff) are written out, and the distortion
    matrix is applied as a matrix-vector product.

    Parameters
    ----------
    vega : VegaInterface
        Interface of the run (configuration, data, installed cosmology).
    name : str
        Correlation name.
    params : dict
        Computation parameters (complete, e.g. ``vega._get_lcl_prms()``).
    scaling : {'separate', 'full'}
        Separate peak/smooth scale parameters or full scaling.

    Returns
    -------
    1D Array
        Distorted model on the data grid.
    """
    corr_item = vega.corr_items[name]
    model_config = corr_item.config["model"]
    cosmology = vega.linear_cosmology

    # Linear inputs at z_eff
    growth_ratio = cosmology.growth_factor_ratio(Z_EFF)
    growth_rate_fid = (
        cosmology.growth_rate
        * cosmology.growth_rate_at(Z_EFF)
        / cosmology.growth_rate_at(cosmology.z_fid)
    )
    backend = EFTPowerSpectrum(
        model_config, corr_item.tracer1, corr_item.tracer2, cosmology.k, dataset_name=name
    )
    backend.prepare_linear_cosmology(
        cosmology.k,
        cosmology.pk_linear * growth_ratio**2,
        cosmology.pk_no_wiggle * growth_ratio**2,
        growth_rate_fid,
        cosmology.rd_mpc_h,
    )
    transform = PktoXi(
        cosmology.k,
        backend.muk_grid,
        model_config,
        mu_weights=backend.mu_weights,
        ell_max=backend.ell_max,
    )

    coordinates = corr_item.model_coordinates
    r_par = coordinates.r_grid * coordinates.mu_grid
    r_perp = coordinates.r_grid * np.sqrt(1 - coordinates.mu_grid**2)
    if corr_item.tracer2["type"] == "discrete":
        r_par = r_par + params["drp_QSO"]

    def component_xi(component, scale_parameters):
        """xi of one EFT component at the rescaled coordinates."""
        ap, at = scale_parameters
        rescaled_r = np.hypot(ap * r_par, at * r_perp)
        rescaled_mu = ap * r_par / rescaled_r
        pk = backend.compute(params, component).copy()
        return transform.compute_stack(rescaled_r, rescaled_mu, pk)[0]

    if scaling == "full":
        xi = component_xi("full", phi_alpha_scale_parameters(params, "phi_full", "alpha_full"))
    else:
        xi_wiggle = component_xi("wiggle", phi_alpha_scale_parameters(params, "phi", "alpha"))
        xi_smooth = component_xi(
            "smooth", phi_alpha_scale_parameters(params, "phi_smooth", "alpha_smooth")
        )
        xi = params["bao_amp"] * xi_wiggle + xi_smooth

    # Bias evolution (mean redshift of the pairs) and growth normalized at z_eff
    z_grid = coordinates.z_grid
    alpha_sum = params[f"alpha_{corr_item.tracer1['name']}"]
    alpha_sum += params[f"alpha_{corr_item.tracer2['name']}"]
    bias_evolution = ((1 + z_grid) / (1 + Z_EFF)) ** alpha_sum
    growth = cosmology.growth_factor_ratio(z_grid, z_ref=Z_EFF) ** 2
    xi = xi * bias_evolution * growth

    return vega.data[name].distortion_mat.dot(xi)


def relative_difference(model, reference):
    """max |model - reference| / max |reference|."""
    return np.max(np.abs(model - reference)) / np.max(np.abs(reference))


# ----------------------------------------------------------------------------------------------
# Full chain
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scaling", ["separate", "full"])
def test_eft_model_matches_independent_assembly(scaling, separate_interface, full_interface):
    """compute_model and chi2 equal the independent assembly (backend, transform, dmat)."""
    vega = separate_interface if scaling == "separate" else full_interface
    params = vega._get_lcl_prms()
    if scaling == "separate":
        params["bao_amp"] = 0.93

    model_cf = vega.compute_model(params, run_init=False)

    chi2_expected = 0.0
    for name in ("lyaxlya", "lyaxqso"):
        expected = independent_eft_model(vega, name, dict(params), scaling)
        assert model_cf[name].shape == (vega.data[name].full_data_size,)
        assert relative_difference(model_cf[name], expected) < 1e-12

        data = vega.data[name]
        residual = data.masked_data_vec - expected[data.model_mask]
        chi2_expected += residual @ np.linalg.solve(
            data.cov_mat[np.ix_(data.data_mask, data.data_mask)], residual
        )

    assert vega.chi2(params) == pytest.approx(chi2_expected, rel=1e-10)


def test_full_scaling_logic():
    """Full scaling only when get_ap_at gives the same (ap, at) for peak and smooth."""
    cases = {
        ("phi_alpha", True, True, False): True,
        ("ap_at", True, True, False): True,
        ("aiso_epsilon", True, True, False): True,
        ("phi_alpha", True, False, False): False,
        ("phi_alpha", False, False, True): False,
        ("phi_alpha", False, False, False): False,
        ("ap_at", False, False, False): False,
    }
    params = {
        "phi": 1.1, "alpha": 0.9, "phi_smooth": 1.05, "alpha_smooth": 0.97, "phi_full": 1.02,
        "alpha_full": 0.99, "ap": 1.03, "at": 0.98, "ap_full": 1.01, "at_full": 0.96,
        "aiso": 1.02, "epsilon": 0.01, "aiso_full": 0.99, "epsilon_full": -0.02,
        "alpha_smooth_x": 1.0,
    }  # fmt: skip
    for (function, full_shape, full_shape_alpha, smooth_scaling), full in cases.items():
        config = configparser.ConfigParser()
        config["cosmo-fit type"] = {
            "cosmo fit func": function,
            "full-shape": str(full_shape),
            "full-shape-alpha": str(full_shape_alpha),
            "smooth-scaling": str(smooth_scaling),
        }
        scale_params = ScaleParameters(config["cosmo-fit type"])
        assert uses_full_eft_scaling(scale_params) is full

        peak = scale_params.get_ap_at(params | {"peak": True})
        smooth = scale_params.get_ap_at(params | {"peak": False})
        assert (peak == smooth) is full


def test_full_equals_wiggle_plus_smooth(full_interface, separate_interface):
    """The full-scaling model equals wiggle + smooth at equal scale parameters, bao_amp 1."""
    params = full_interface._get_lcl_prms()
    params |= {"phi": params["phi_full"], "alpha": params["alpha_full"]}
    params |= {"phi_smooth": params["phi_full"], "alpha_smooth": params["alpha_full"]}
    params["bao_amp"] = 1.0

    model_full = full_interface.compute_model(dict(params), run_init=False)
    model_split = separate_interface.compute_model(dict(params), run_init=False)
    for name in ("lyaxlya", "lyaxqso"):
        assert relative_difference(model_split[name], model_full[name]) < 1e-12


def test_bao_amp_requires_separate_scale_parameters(full_interface):
    """bao_amp != 1 cannot be applied to the full EFT component."""
    params = full_interface._get_lcl_prms() | {"bao_amp": 1.1}
    with pytest.raises(ValueError, match="bao_amp"):
        full_interface.compute_model(params, run_init=False)


# ----------------------------------------------------------------------------------------------
# Linear cosmology and parameters
# ----------------------------------------------------------------------------------------------


def test_fiducial_growth_rate_and_normalization(separate_interface):
    """growth_rate = f_fid(z_eff) anchored to F_ZREF; growth normalized at z_eff."""
    vega = separate_interface
    cosmology = vega.linear_cosmology
    expected_growth_rate = cosmology.template_growth_rate_at(Z_EFF)

    assert vega.params["growth_rate"] == expected_growth_rate
    assert expected_growth_rate != cosmology.growth_rate
    assert vega.params["sigma8_ratio"] == 1.0
    for model in vega.models.values():
        assert model.Pk_core.fiducial_growth_rate == expected_growth_rate
        assert model.Xi_core.growth_normalization_redshift == Z_EFF
        expected_growth = cosmology.growth_factor_ratio(
            model._corr_item.model_coordinates.z_grid, z_ref=Z_EFF
        )
        np.testing.assert_allclose(model.Xi_core.xi_growth, expected_growth**2, rtol=1e-14)


def test_default_no_wiggle_column_is_pknw(separate_interface):
    """Without no-wiggle-column, EFT runs take the PKNW column of the template."""
    with fits.open(find_file(eft_cases.EFT_TEMPLATE)) as hdul:
        pk_no_wiggle = np.array(hdul[1].data[eft_cases.NO_WIGGLE_COLUMN])

    assert eft_cases.NO_WIGGLE_COLUMN == "PKNW"
    np.testing.assert_array_equal(separate_interface.linear_cosmology.pk_no_wiggle, pk_no_wiggle)


def test_set_linear_cosmology_rebuilds_eft_model(config_dir, data_paths):
    """A changed P_lin changes xi consistently; reinstalling restores it bit for bit."""
    vega = build_interface(config_dir, data_paths, "cosmology", scaling="separate")
    params = vega._get_lcl_prms()
    reference = vega.compute_model(dict(params), run_init=False)
    original = vega.linear_cosmology

    # P_lin -> 2 P_lin is the amplitude rescaling A = 2, i.e. sigma8_ratio = sqrt(2)
    doubled = dataclasses.replace(
        original, pk_linear=2 * original.pk_linear, pk_no_wiggle=2 * original.pk_no_wiggle
    )
    vega.set_linear_cosmology(doubled)
    model_doubled = vega.compute_model(dict(params), run_init=False)

    vega.set_linear_cosmology(original)
    restored = vega.compute_model(dict(params), run_init=False)
    model_amplitude = vega.compute_model(params | {"sigma8_ratio": np.sqrt(2)}, run_init=False)

    for name in ("lyaxlya", "lyaxqso"):
        assert relative_difference(model_doubled[name], reference[name]) > 0.1
        assert relative_difference(model_doubled[name], model_amplitude[name]) < 1e-8
        np.testing.assert_array_equal(restored[name], reference[name])


def test_eft_requires_template_growth_rate_and_sound_horizon(config_dir, data_paths):
    """Without F_ZREF or RDRAG (and no [fiducial] override), the EFT run is refused."""
    with fits.open(find_file(eft_cases.EFT_TEMPLATE)) as template:
        for keyword in ("F_ZREF", "RDRAG"):
            stripped = template.copy()
            stripped[1] = template[1].copy()
            del stripped[1].header[keyword]
            path = config_dir / f"template_without_{keyword}.fits"
            stripped.writeto(path, overwrite=True)

            main = eft_cases.write_eft_configs(
                config_dir,
                data_paths,
                correlations=("lyaxlya",),
                main_sections={"fiducial": {"filename": str(path)}},
                tag=f"no_{keyword}",
            )
            with pytest.raises(ValueError, match="eft1loop"):
                VegaInterface(main)

    # The [fiducial] overrides supply them
    main = eft_cases.write_eft_configs(
        config_dir,
        data_paths,
        correlations=("lyaxlya",),
        main_sections={
            "fiducial": {"filename": str(path), "rd-mpc-h": "99.08", "growth-rate": "0.97"}
        },
        tag="override",
    )
    vega = VegaInterface(main)
    assert vega.linear_cosmology.rd_mpc_h == 99.08


def test_eft_parameters_are_samplable(config_dir, data_paths):
    """sigma8_ratio and EFT coefficients in [sample] (default limits) are recovered by iminuit."""
    vega = build_interface(
        config_dir,
        data_paths,
        "sample",
        correlations=("lyaxlya",),
        main_sections={"sample": {"sigma8_ratio": "True", "cs2_LYA": "True"}},
    )
    assert vega.sample_params["limits"]["sigma8_ratio"] == (0.5, 1.5)
    assert vega.sample_params["limits"]["cs2_LYA"] == (-100.0, 100.0)

    # Noiseless data at a known point, fitted from the [parameters] start
    truth = {"sigma8_ratio": 1.04, "cs2_LYA": 0.6}
    data = vega.data["lyaxlya"]
    data._data_vec = vega.compute_model(vega._get_lcl_prms(truth), run_init=False)["lyaxlya"]
    data._masked_data_vec = None

    chi2_start = vega.chi2()
    vega.minimize()

    # The minimum is located to within the convergence tolerance of migrad (EDM), i.e. a
    # small fraction of the statistical error
    for name, value in truth.items():
        assert abs(vega.bestfit.values[name] - value) < 0.2 * vega.bestfit.errors[name]
    assert vega.bestfit.fmin.fval < 1e-2 < chi2_start


# ----------------------------------------------------------------------------------------------
# Stack and distortion
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scaling", ["separate", "full"])
def test_template_stack_reconstruction_and_distortion(scaling, separate_interface, full_interface):
    """Core + sum_i c_i T_i is the complete stack; one product distorts every member."""
    vega = separate_interface if scaling == "separate" else full_interface
    params = vega._get_lcl_prms()
    params["bao_amp"] = 0.93 if scaling == "separate" else 1.0

    for name, model in vega.models.items():
        complete, complete_names = model.compute_eft_xi_stack(dict(params), templates=False)
        stack, names = model.compute_eft_xi_stack(dict(params), templates=True)
        assert complete_names == ("core",)
        assert names[0] == "core" and len(names) == stack.shape[0]
        # Default linear set (stochastic terms off, bGamma3_LYA fixed to zero)
        assert names[1:] == EXPECTED_LINEAR_SETS[name]

        # The wiggle templates (no stochastic terms) are added to the smooth ones by name
        coefficients = np.array([1.0] + [params.get(key, 0.0) for key in names[1:]])
        reconstruction = coefficients @ stack
        assert relative_difference(reconstruction, complete[0]) < 1e-11

        # Templates are captured on the full model grid; one sparse x dense product
        distortion = vega.data[name].distortion_mat
        assert stack.shape[1] == distortion.shape[1] > distortion.shape[0]
        distorted = model.distort_stack(stack)
        expected = np.array([distortion.dot(member) for member in stack])
        assert distorted.shape == (len(names), distortion.shape[0])
        assert relative_difference(distorted, expected) < 1e-14


def test_broadbands_on_eft_path(config_dir, data_paths, separate_interface):
    """Broadbands act on the total EFT xi: pre ones before, post ones after the distortion."""
    broadband = {
        "bb1": "mul pre r,mu 0:2:1 0:2:2",
        "bb2": "add post rp,rt 0:2:1 0:1:1",
    }

    # Non-zero values for every coefficient of both polynomials
    bb_parameters = {}
    for index, setup in enumerate(broadband.values()):
        kind, position, coordinates, first_powers, second_powers = setup.split()
        term = {
            "name": f"BB-lyaxlya-{index} {kind} {position} {coordinates}",
            "r1_config": tuple(int(value) for value in first_powers.split(":")),
            "r2_config": tuple(int(value) for value in second_powers.split(":")),
        }
        amplitude = 0.02 if kind == "mul" else 1e-4
        for number, name in enumerate(BroadbandPolynomials.get_coefficient_names(term)):
            bb_parameters[name] = amplitude * (-1) ** number / (number + 1)

    vega = build_interface(
        config_dir,
        data_paths,
        "broadband",
        correlations=("lyaxlya",),
        correlation_sections={"broadband": broadband},
        parameters=eft_cases.eft_parameters() | bb_parameters,
    )
    params = vega._get_lcl_prms()
    model_with_bb = vega.compute_model(dict(params), run_init=False)["lyaxlya"]

    # Reference: the run without broadbands, with the polynomials applied by hand
    model = vega.models["lyaxlya"]
    xi_stack, _ = separate_interface.models["lyaxlya"].compute_eft_xi_stack(dict(params))
    pre_factor = model.broadband.compute(params, "pre-mul")
    post_term = model.broadband.compute(params, "post-add")
    expected = vega.data["lyaxlya"].distortion_mat.dot(pre_factor * xi_stack[0]) + post_term

    assert np.ndim(pre_factor) == 1 and np.ndim(post_term) == 1
    assert relative_difference(model_with_bb, expected) < 1e-12


# ----------------------------------------------------------------------------------------------
# Configuration errors
# ----------------------------------------------------------------------------------------------


def test_unsupported_configurations(config_dir, data_paths, full_interface):
    """model_pk, a direct P(k) and the instrumental systematics are refused."""
    model = full_interface.models["lyaxlya"]
    with pytest.raises(NotImplementedError, match="direct_pk"):
        model.compute_direct({}, None)
    with pytest.raises(NotImplementedError, match="compute_from_input_pk_model"):
        model.compute_from_input_pk_model({}, None, None, None)

    with pytest.raises(NotImplementedError, match="model_pk"):
        build_interface(
            config_dir,
            data_paths,
            "model_pk",
            correlations=("lyaxlya",),
            main_sections={"control": {"model_pk": "True"}},
        )

    with pytest.raises(NotImplementedError, match="desi-instrumental-systematics"):
        build_interface(
            config_dir,
            data_paths,
            "inst_sys",
            correlations=("lyaxlya",),
            model_options={"desi-instrumental-systematics": "True"},
        )


def test_fftlog_settings_option(config_dir, data_paths, full_interface):
    """eft-fftlog selects the eftkernels FFTLog settings; legacy stays close to default."""
    from eftkernels import DEFAULT_FFTLOG, LEGACY_FFTLOG

    for model in full_interface.models.values():
        assert model.Pk_core.eft_model.fftlog == DEFAULT_FFTLOG

    legacy = build_interface(
        config_dir,
        data_paths,
        "legacy_fftlog",
        scaling="full",
        model_options={"eft-fftlog": "legacy"},
    )
    for model in legacy.models.values():
        assert model.Pk_core.eft_model.fftlog == LEGACY_FFTLOG

    # The two settings differ in the loop contact constants and at k >~ 1 h/Mpc, which the
    # regulator suppresses: small, non-zero changes of the correlation function
    params = full_interface._get_lcl_prms()
    model_default = full_interface.compute_model(dict(params), run_init=False)
    model_legacy = legacy.compute_model(dict(params), run_init=False)
    for name in ("lyaxlya", "lyaxqso"):
        difference = relative_difference(model_legacy[name], model_default[name])
        assert 0 < difference < 1e-2

    with pytest.raises(ValueError, match="eft-fftlog"):
        build_interface(
            config_dir,
            data_paths,
            "bad_fftlog",
            correlations=("lyaxlya",),
            model_options={"eft-fftlog": "fast"},
        )


def test_correlation_level_errors():
    """Metals, multipoles, (r, mu) binning and model_pk are refused by Model (Phase 2).

    The check is called on a stand-in object, since real metal or multipole inputs do not
    exist for the synthetic geometry; the data-level inputs of these cases are not needed
    to reach it.
    """
    corr_item = SimpleNamespace(name="lyaxlya", has_metals=True)
    stand_in = SimpleNamespace(
        _corr_item=corr_item, _is_multipoles=True, _rmu_binning=True, _model_pk=True
    )
    with pytest.raises(NotImplementedError) as error:
        Model._check_eft_configuration(stand_in)
    for problem in ("metals", "multipole", "(r, mu)", "model_pk"):
        assert problem in str(error.value)

    stand_in = SimpleNamespace(
        _corr_item=SimpleNamespace(name="lyaxlya", has_metals=False),
        _is_multipoles=False,
        _rmu_binning=False,
        _model_pk=False,
    )
    Model._check_eft_configuration(stand_in)


# ----------------------------------------------------------------------------------------------
# Kaiser limit against Vega's standard model
# ----------------------------------------------------------------------------------------------


def kaiser_interfaces(config_dir, data_paths, eft_options=None, standard_options=None):
    """EFT (kaiser only) and standard Kaiser runs with the same geometry and parameters.

    The standard model has no small-scale non-linearities, no peak damping (sigmaNL = 0)
    and no smoothing, and both use the same template, no-wiggle column, G(k), regulator
    and separate peak/smooth scale parameters.
    """
    parameters = eft_cases.eft_parameters() | {"sigmaNL_par": 0.0, "sigmaNL_per": 0.0}
    eft = build_interface(
        config_dir,
        data_paths,
        "kaiser_eft",
        model_options={"eft-kaiser-only": "True"} | (eft_options or {}),
        parameters=parameters,
    )
    standard = build_interface(
        config_dir,
        data_paths,
        "kaiser_standard",
        model_options={
            "power-spectrum": "standard",
            "pk-damping-scale": eft_cases.DAMPING_SCALE,
            "pk-damping-power": eft_cases.DAMPING_POWER,
        }
        | (standard_options or {}),
        # Same no-wiggle spectrum as the EFT run (PKNW is the default only with eft1loop)
        main_sections={"fiducial": {"no-wiggle-column": eft_cases.NO_WIGGLE_COLUMN}},
        parameters=parameters,
    )
    return eft, standard


def test_objective_and_restart_defaults(config_dir, data_paths):
    """Marginal objective and minimizer restarts are the defaults only with EFT correlations.

    Runs without EFT correlations keep the behaviour of earlier versions: the fits
    minimize the chi2 (no log det F), the samplers' likelihood includes log det F, and
    MIGRAD runs once. An explicit marginalization-log-det applies to both.
    """
    eft, standard = kaiser_interfaces(config_dir, data_paths)
    assert eft.marginalization_log_det and eft._likelihood_log_det
    assert eft.minimizer_options == {"max_restarts": 2}
    assert not standard.marginalization_log_det and standard._likelihood_log_det
    assert standard.minimizer_options == {"max_restarts": 0}

    profile = build_interface(
        config_dir,
        data_paths,
        "profile_objective",
        correlations=("lyaxlya",),
        main_sections={"control": {"marginalization-log-det": "False"}},
    )
    assert not profile.marginalization_log_det and not profile._likelihood_log_det


def test_kaiser_limit_matches_standard_model(config_dir, data_paths):
    """eft-kaiser-only through the whole chain equals Vega's standard Kaiser model.

    The standard model is evaluated with 4000 midpoint mu bins and ell_max = 10, the EFT
    model with 16 Gauss-Legendre nodes, ell_max = 10 and N = 512 FFTLog points, so that the
    agreement is limited neither by the angular truncation of the binning window G(k) nor by
    the interpolation of P_lin onto the FFTLog grid in eftkernels: the measured difference
    is 3.9e-7 (Lya x Lya) and 2.7e-7 (Lya x QSO) of max |xi|. With the defaults of both
    models (GL-12, ell_max 8, N = 256 vs 1000 midpoints, ell_max 6) it is 9e-4 of max |xi|,
    in the r < 20 Mpc/h model bins (7e-5 and 2e-5 in the fitted bins).
    """
    eft, standard = kaiser_interfaces(
        config_dir,
        data_paths,
        eft_options={"eft-num-mu": 16, "ell_max": 10, "eft-nmax": 512},
        standard_options={"num_bins_muk": 4000, "ell_max": 10},
    )
    params = eft._get_lcl_prms() | {"bao_amp": 0.93}
    model_eft = eft.compute_model(dict(params), run_init=False)
    model_standard = standard.compute_model(dict(params), run_init=False)

    for name in ("lyaxlya", "lyaxqso"):
        assert relative_difference(model_eft[name], model_standard[name]) < 2e-6
