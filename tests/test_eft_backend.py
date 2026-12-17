"""Tests of the one-loop EFT backend (eft_power_spectrum) and the stacked transform."""

import configparser

import numpy as np
import pytest

from vega.coordinates import RtRpCoordinates
from vega.correlation_func import CorrelationFunction
from vega.pktoxi import PktoXi
from vega.scale_parameters import ScaleParameters
from vega.utils import VegaBoundsError

eftkernels = pytest.importorskip("eftkernels")

from vega.eft_power_spectrum import (  # noqa: E402
    EFTPowerSpectrum,
    check_eft_model_options,
    gauss_legendre_mu_nodes,
    half_power_regulator,
    uses_eft_power_spectrum,
)

LYA = {"name": "LYA", "type": "continuous"}
QSO = {"name": "QSO", "type": "discrete"}

# Regulator (half-power wavenumber in h/Mpc, equivalent to s = 0.5 Mpc/h with n = 2 in the
# standard model's parametrization) and bin size (Mpc/h) of the test configurations
REGULATOR_POWER = 2
REGULATOR_K_HALF = np.sqrt(2 * np.log(2)) / 0.5
BIN_SIZE = 4.0

# Sampled (f, sigma8 ratio) away from the fiducial values, and EFT coefficients
GROWTH_RATE = 0.9
SIGMA8_RATIO = 1.1
EFT_PARAMETERS = {
    "growth_rate": GROWTH_RATE,
    "sigma8_ratio": SIGMA8_RATIO,
    "bias_LYA": -0.12,
    "beta_LYA": 1.6,
    "bias_QSO": 3.5,
    "bias_eta_QSO": 1.0,
    "b2_LYA": 0.1,
    "bG2_LYA": 0.05,
    "bEta2_LYA": -0.2,
    "bPi3Par_LYA": 0.02,
    "bGamma3_LYA": 0.03,
    "cs_LYA": 0.5,
    "cs2_LYA": -0.3,
    "cs4_LYA": 0.1,
    "a0_LYA": 0.2,
    "Pshot_QSO": 100.0,
    "b2_QSO": 0.4,
    "cs2_QSO": 1.5,
    "cx": 0.7,
}


def make_model_config(**options):
    """Build a ``[model]`` section for the EFT backend.

    Parameters
    ----------
    **options
        Options overriding or extending the defaults (keys with '_' for '-').

    Returns
    -------
    configparser.SectionProxy
        The ``[model]`` section.
    """
    config = configparser.ConfigParser()
    config.optionxform = str
    section = {
        "power-spectrum": "eft1loop",
        "eft-regulator-k-half": repr(float(REGULATOR_K_HALF)),
        "eft-regulator-power": str(REGULATOR_POWER),
        "bin_size_rp": str(BIN_SIZE),
        "bin_size_rt": str(BIN_SIZE),
    }
    # None removes an option (its default applies)
    section.update(
        {key.replace("_", "-"): str(value) for key, value in options.items() if value is not None}
    )
    config["model"] = section
    return config["model"]


@pytest.fixture(scope="module")
def fiducial():
    """Default bundled eftkernels Planck18 template (eftkernels >= 0.5: 1e-5 to 1152.5 h/Mpc)."""
    template = eftkernels.read_template()
    return {
        "k": np.asarray(template["k"], dtype=float),
        "pk_linear": np.asarray(template["pk_full"], dtype=float),
        "pk_no_wiggle": np.asarray(template["pk_nw"], dtype=float),
        "growth_rate": float(template["growth_rate"]),
        "rd_mpc_h": float(template["rd_mpc_h"]),
    }


# The backend tests compare with eftkernels' own defaults, which include every template:
# stochastic terms on and bGamma3 of the forest kept (Vega's defaults switch both off; see
# test_default_linear_set)
# All templates of eftkernels, and cx in the eftkernels convention (c_x, not
# c'_x = c_x (f / f_fid)^4), so that the backend can be compared with eftkernels directly
ALL_TEMPLATES = {
    "eft_stochastic_terms": True,
    "eft_lya_bgamma3": True,
    "eft_cx_fiducial_growth": False,
}


def prepare_backend(fiducial, tracer1, tracer2, **options):
    """Construct an EFT backend and install the template cosmology.

    Parameters
    ----------
    fiducial : dict
        Template cosmology (``fiducial`` fixture).
    tracer1, tracer2 : dict
        Tracer configs.
    **options
        ``[model]`` options; ``ALL_TEMPLATES`` unless overridden.

    Returns
    -------
    EFTPowerSpectrum
        Backend ready for evaluation, on the template k grid.
    """
    backend = EFTPowerSpectrum(
        make_model_config(**(ALL_TEMPLATES | options)),
        tracer1,
        tracer2,
        fiducial["k"],
        dataset_name="test",
    )
    backend.prepare_linear_cosmology(
        fiducial["k"],
        fiducial["pk_linear"],
        fiducial["pk_no_wiggle"],
        fiducial["growth_rate"],
        fiducial["rd_mpc_h"],
    )
    return backend


@pytest.fixture(scope="module")
def backends(fiducial):
    """Prepared LYA x LYA and LYA x QSO backends."""
    return {
        "lyaxlya": prepare_backend(fiducial, LYA, LYA),
        "lyaxqso": prepare_backend(fiducial, LYA, QSO),
    }


def reference_window(backend):
    """Window G(k, mu) x exp[-ln 2 (k / k_1/2)^n] x cut, written out independently.

    Returns
    -------
    2D Array
        Window of shape (n_mu, n_k).
    """
    k_grid = backend.k_grid
    mu_nodes = backend.mu_nodes[:, None]
    k_par = k_grid * mu_nodes
    k_perp = k_grid * np.sqrt(1 - mu_nodes**2)

    binning = np.sin(k_par * BIN_SIZE / 2) / (k_par * BIN_SIZE / 2)
    binning *= np.sin(k_perp * BIN_SIZE / 2) / (k_perp * BIN_SIZE / 2)
    regulator = np.exp(-np.log(2) * (k_grid / REGULATOR_K_HALF) ** REGULATOR_POWER)
    # Zero below the first FFTLog wavenumber of the eftkernels settings and above eft-k-max
    k_fft = backend.eft_model.kfft
    in_fftlog_range = (k_grid >= k_fft[0] * (1 - 1e-10)) & (k_grid <= backend.k_max_cut)
    return binning * regulator * in_fftlog_range


def direct_eft_model(fiducial, tracer1, tracer2, mu_nodes, k_grid, nmax=512):
    """eftkernels model built and prepared independently of the backend.

    ``nmax`` is the FFTLog resolution; it must equal the backend's (the Vega default, 512,
    differs from the eftkernels default, 256).
    """
    model = eftkernels.EFTModel(tracer1, tracer2, mu=mu_nodes, nmax=nmax)
    model.update_fiducial(
        fiducial["k"],
        fiducial["pk_linear"],
        fiducial["pk_no_wiggle"],
        fiducial["growth_rate"],
        fiducial["rd_mpc_h"],
    )
    model.set_output_grid(k_grid, mu=mu_nodes)
    return model


# ---------------------------------------------------------------------------------------
# (a) Backend stack against a direct eftkernels evaluation
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("corr_name", ["lyaxlya", "lyaxqso"])
@pytest.mark.parametrize("component", ["full", "smooth", "wiggle"])
def test_backend_matches_direct_eftkernels(fiducial, backends, corr_name, component):
    backend = backends[corr_name]
    model = direct_eft_model(
        fiducial, backend.tracer1, backend.tracer2, backend.mu_nodes, backend.k_grid
    )
    window = reference_window(backend)

    # External forest sign convention: bias_eta = beta bias / f
    direct_parameters = dict(EFT_PARAMETERS)
    direct_parameters["bias_eta_LYA"] = (
        EFT_PARAMETERS["beta_LYA"] * EFT_PARAMETERS["bias_LYA"] / GROWTH_RATE
    )
    evaluation = {"growth_rate": GROWTH_RATE, "amplitude": SIGMA8_RATIO**2}

    # Complete spectrum with all coefficients
    expected = model.compute(direct_parameters, component, **evaluation) * window
    stack = backend.compute(EFT_PARAMETERS, component, templates=False)
    assert stack.shape == (1, backend.num_mu, backend.k_grid.size)
    np.testing.assert_allclose(stack[0], expected, rtol=1e-13, atol=0)

    # Core and additive templates
    marginalized = model.compute(direct_parameters, component, True, **evaluation)
    stack = backend.compute(EFT_PARAMETERS, component, templates=True)
    assert backend.template_names[component] == marginalized.template_names
    assert stack.shape == (1 + len(marginalized.template_names),) + expected.shape
    np.testing.assert_allclose(stack[0], marginalized.core * window, rtol=1e-13, atol=0)
    np.testing.assert_allclose(stack[1:], marginalized.templates * window, rtol=1e-13, atol=0)

    # The reconstruction core + sum_i c_i T_i gives the complete spectrum
    if component == "full":
        names = backend.template_names[component]
        coefficients = np.array([EFT_PARAMETERS.get(name, 0.0) for name in names])
        reconstructed = stack[0] + np.tensordot(coefficients, stack[1:], axes=1)
        scale = np.abs(expected).max()
        np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-11 * scale)


def test_default_linear_set(fiducial):
    """Vega defaults: stochastic terms off, bGamma3 of the forest fixed to zero, no template.

    The complete spectrum equals eftkernels without stochastic terms at bGamma3_LYA = 0, the
    stack is eftkernels' minus the bGamma3_LYA template, and a non-zero bGamma3_LYA is refused.
    """
    defaults = {"eft_stochastic_terms": None, "eft_lya_bgamma3": None}
    backend = prepare_backend(fiducial, LYA, QSO, **defaults)
    expected_names = (
        "bPi3Par_LYA", "bdeltaPi2Par_LYA", "bKPi2Par_LYA", "bEtaPi2Par_LYA",
        "cs_LYA", "cs2_LYA", "cs4_LYA", "bGamma3_QSO", "cs_QSO", "cs2_QSO", "cs4_QSO", "cx",
    )  # fmt: skip
    assert not backend.eft_model.add_stochastic_terms
    assert backend.excluded_coefficients == ("bGamma3_LYA",)
    assert backend.linear_coefficient_names() == expected_names
    assert backend.template_names["wiggle"] == expected_names

    with pytest.raises(ValueError, match="eft-lya-bgamma3"):
        backend.compute(EFT_PARAMETERS, "full")

    parameters = {key: value for key, value in EFT_PARAMETERS.items() if key != "bGamma3_LYA"}
    direct_parameters = parameters | {
        "bias_eta_LYA": parameters["beta_LYA"] * parameters["bias_LYA"] / GROWTH_RATE
    }
    model = eftkernels.EFTModel(LYA, QSO, mu=backend.mu_nodes, nmax=512, add_stochastic_terms=False)
    model.update_fiducial(
        fiducial["k"],
        fiducial["pk_linear"],
        fiducial["pk_no_wiggle"],
        fiducial["growth_rate"],
        fiducial["rd_mpc_h"],
    )
    model.set_output_grid(backend.k_grid, mu=backend.mu_nodes)
    evaluation = {"growth_rate": GROWTH_RATE, "amplitude": SIGMA8_RATIO**2}
    window = reference_window(backend)

    expected = model.compute(direct_parameters, "full", **evaluation) * window
    np.testing.assert_allclose(backend.compute(parameters, "full")[0], expected, rtol=1e-13, atol=0)

    marginalized = model.compute(direct_parameters, "full", True, **evaluation)
    kept = [i for i, name in enumerate(marginalized.template_names) if name != "bGamma3_LYA"]
    stack = backend.compute(parameters, "full", templates=True)
    np.testing.assert_allclose(stack[0], marginalized.core * window, rtol=1e-13, atol=0)
    np.testing.assert_allclose(stack[1:], marginalized.templates[kept] * window, rtol=1e-13, atol=0)

    # Included on request
    backend = prepare_backend(fiducial, LYA, LYA, eft_stochastic_terms=None)
    assert "bGamma3_LYA" in backend.linear_coefficient_names()
    assert backend.excluded_coefficients == ()


def test_cx_fiducial_growth_parametrization(fiducial):
    """With eft-cx-fiducial-growth (default) the parameter cx is c'_x = c_x (f / f_fid)^4.

    The complete spectrum with cx = c'_x equals the eftkernels-convention spectrum with
    cx = c'_x (f_fid / f)^4, the cx template is rescaled by (f_fid / f)^4 so that
    core + sum c_i T_i still reconstructs the spectrum, and the two parametrizations
    coincide at f = f_fid.
    """
    reparametrized = prepare_backend(fiducial, LYA, QSO, eft_cx_fiducial_growth=None)
    native = prepare_backend(fiducial, LYA, QSO)
    assert reparametrized.cx_fiducial_growth and not native.cx_fiducial_growth

    fiducial_growth_rate = reparametrized.fiducial_growth_rate
    growth_factor = (fiducial_growth_rate / GROWTH_RATE) ** 4
    assert reparametrized.cx_growth_factor(GROWTH_RATE) == pytest.approx(growth_factor, rel=1e-15)
    assert native.cx_growth_factor(GROWTH_RATE) == 1.0

    # Complete spectra
    eft_params, _, _ = reparametrized.map_parameters(EFT_PARAMETERS)
    assert eft_params["cx"] == pytest.approx(EFT_PARAMETERS["cx"] * growth_factor, rel=1e-15)
    expected = native.compute(EFT_PARAMETERS | {"cx": EFT_PARAMETERS["cx"] * growth_factor})[0].copy()
    complete = reparametrized.compute(EFT_PARAMETERS)[0].copy()
    scale = np.abs(expected).max()
    np.testing.assert_allclose(complete, expected, rtol=0, atol=1e-14 * scale)

    # Templates: only cx changes, by (f_fid / f)^4; the reconstruction holds with c'_x
    names = reparametrized.template_names["full"]
    cx_index = 1 + names.index("cx")
    native_stack = native.compute(EFT_PARAMETERS, "full", templates=True).copy()
    stack = reparametrized.compute(EFT_PARAMETERS, "full", templates=True).copy()
    # The window multiplies before the rescaling here and after it in the reference, so
    # subnormal values (~1e-312) differ in their last bits: absolute floor far below them
    cx_scale = np.abs(native_stack[cx_index]).max()
    np.testing.assert_allclose(
        stack[cx_index], growth_factor * native_stack[cx_index], rtol=1e-14, atol=1e-280 * cx_scale
    )
    other_members = [i for i in range(stack.shape[0]) if i != cx_index]
    np.testing.assert_array_equal(stack[other_members], native_stack[other_members])
    coefficients = np.array([EFT_PARAMETERS.get(name, 0.0) for name in names])
    reconstructed = stack[0] + np.tensordot(coefficients, stack[1:], axes=1)
    np.testing.assert_allclose(reconstructed, complete, rtol=0, atol=1e-11 * scale)

    # At the fiducial growth rate both parametrizations give the same spectrum
    at_fiducial = EFT_PARAMETERS | {"growth_rate": fiducial_growth_rate}
    np.testing.assert_allclose(
        reparametrized.compute(at_fiducial)[0].copy(), native.compute(at_fiducial)[0].copy(),
        rtol=1e-14, atol=0,
    )


def test_output_zero_outside_fftlog_range(backends):
    backend = backends["lyaxqso"]
    stack = backend.compute(EFT_PARAMETERS, "full", templates=True)
    k_fft = backend.eft_model.kfft
    outside = (backend.k_grid < k_fft[0] * (1 - 1e-10)) | (backend.k_grid > backend.k_max_cut)
    assert outside.any()
    assert np.all(stack[..., outside] == 0)
    assert np.all(np.isfinite(stack))


def test_configurable_k_cut_and_window_update(fiducial):
    backend = prepare_backend(fiducial, LYA, LYA, eft_k_max=10.0)
    stack = backend.compute(EFT_PARAMETERS, "full")
    assert np.all(stack[..., backend.k_grid > 10.0] == 0)
    assert np.any(stack[..., backend.k_grid <= 10.0] != 0)

    # Bin-size parameters override the config and update the cached window
    window_config = backend.compute_window({}).copy()
    window_params = backend.compute_window({"par binsize test": 2.0})
    assert not np.allclose(window_config, window_params)

    k_fft_max = backend.eft_model.kfft[-1]
    with pytest.raises(ValueError, match="exceeds the FFTLog"):
        prepare_backend(fiducial, LYA, LYA, eft_k_max=2 * k_fft_max)


def test_prepare_linear_cosmology_replaces_cosmology(fiducial):
    backend = prepare_backend(fiducial, LYA, LYA)
    stack_fiducial = backend.compute(EFT_PARAMETERS, "full").copy()

    # Doubling P_lin and P_nw equals sigma8_ratio = sqrt(2) on the original cosmology
    backend.prepare_linear_cosmology(
        fiducial["k"],
        2 * fiducial["pk_linear"],
        2 * fiducial["pk_no_wiggle"],
        fiducial["growth_rate"],
        fiducial["rd_mpc_h"],
    )
    stack_doubled = backend.compute(EFT_PARAMETERS, "full").copy()
    assert not np.allclose(stack_doubled, stack_fiducial)

    backend.prepare_linear_cosmology(
        fiducial["k"],
        fiducial["pk_linear"],
        fiducial["pk_no_wiggle"],
        fiducial["growth_rate"],
        fiducial["rd_mpc_h"],
    )
    stack_amplitude = backend.compute(EFT_PARAMETERS | {"sigma8_ratio": SIGMA8_RATIO * 2**0.5})
    scale = np.abs(stack_doubled).max()
    np.testing.assert_allclose(stack_amplitude, stack_doubled, rtol=0, atol=1e-9 * scale)


# ---------------------------------------------------------------------------------------
# (b) Gauss-Legendre projection
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_mu", [8, 12])
def test_gauss_legendre_projection_exact_for_polynomials(num_mu):
    mu_nodes, mu_weights = gauss_legendre_mu_nodes(num_mu)
    assert np.isclose(mu_weights.sum(), 1.0, rtol=1e-15)
    k_grid = np.logspace(-4, 1, 64)
    pktoxi = PktoXi(
        k_grid, mu_nodes[:, None], make_model_config(), mu_weights=mu_weights, ell_max=8
    )

    # P(k, mu) = sum_n a_n(k) mu^(2n); L_ell(mu) mu^(2n) is integrated exactly up to
    # degree 2 num_mu - 1, i.e. 2n <= 2 num_mu - 1 - ell_max
    max_power = (2 * num_mu - 1 - 8) // 2
    rng = np.random.default_rng(1)
    amplitudes = rng.normal(size=(max_power + 1, k_grid.size))
    pk = sum(amplitudes[n] * mu_nodes[:, None] ** (2 * n) for n in range(max_power + 1))

    pk_ells = pktoxi.compute_pk_ells_stack(pk[None])[0]
    for i, ell in enumerate(pktoxi.ell_vals):
        legendre = np.polynomial.Legendre.basis(ell).convert(kind=np.polynomial.Polynomial)
        # Exact (2 ell + 1) int_0^1 L_ell(mu) mu^(2n) dmu
        moments = [
            (2 * ell + 1) * (legendre * np.polynomial.Polynomial.basis(2 * n)).integ()(1.0)
            for n in range(max_power + 1)
        ]
        expected = np.tensordot(moments, amplitudes, axes=1)
        np.testing.assert_allclose(pk_ells[i], expected, rtol=0, atol=1e-13 * np.abs(pk).max())


# ---------------------------------------------------------------------------------------
# (c), (d) Stacked transform
# ---------------------------------------------------------------------------------------


def rescaled_model_grid(ap=1.02, at=0.97):
    """AP-rescaled (r, mu) of a small cross-correlation model grid, with r = 0 excluded."""
    coordinates = RtRpCoordinates(-100.0, 100.0, 100.0, 25, 25)
    return CorrelationFunction._rescale_coords(
        coordinates.r_grid, coordinates.mu_grid, ap, at, delta_rp=0.5
    )


def test_stacked_transform_matches_single_weighted_path(backends):
    backend = backends["lyaxqso"]
    stack = backend.compute(EFT_PARAMETERS, "full", templates=True)
    pktoxi = PktoXi(
        backend.k_grid,
        backend.muk_grid,
        make_model_config(),
        mu_weights=backend.mu_weights,
        ell_max=backend.ell_max,
    )
    assert pktoxi.ell_vals == (0, 2, 4, 6, 8)

    rescaled_r, rescaled_mu = rescaled_model_grid()
    xi_stack = pktoxi.compute_stack(rescaled_r, rescaled_mu, stack)
    assert xi_stack.shape == (stack.shape[0], rescaled_r.size)

    for member, xi_member in zip(stack, xi_stack):
        xi_single = pktoxi.compute(rescaled_r, rescaled_mu, member)
        scale = np.abs(xi_single).max()
        np.testing.assert_allclose(xi_member, xi_single, rtol=0, atol=1e-12 * scale)


def test_stacked_transform_midpoint_matches_existing_compute(fiducial):
    # Kaiser P(k, mu) on Vega's default 1000-midpoint grid and the existing transform
    k_grid = fiducial["k"]
    num_bins_muk = 1000
    muk_grid = ((np.arange(num_bins_muk) + 0.5) / num_bins_muk)[:, None]
    kaiser = (1 + 1.6 * muk_grid**2) * (1 + 0.3 * muk_grid**2)
    pk = fiducial["pk_linear"] * kaiser * np.exp(-(k_grid**2) / 2)
    pk_second = fiducial["pk_no_wiggle"] * muk_grid**4 * np.exp(-(k_grid**2) / 2)

    pktoxi = PktoXi(k_grid, muk_grid, make_model_config())
    assert pktoxi.mu_weights is None and pktoxi.ell_vals == (0, 2, 4, 6)

    rescaled_r, rescaled_mu = rescaled_model_grid()
    xi_stack = pktoxi.compute_stack(rescaled_r, rescaled_mu, np.stack([pk, pk_second]))
    for member, xi_member in zip((pk, pk_second), xi_stack):
        xi_existing = pktoxi.compute(rescaled_r, rescaled_mu, member)
        scale = np.abs(xi_existing).max()
        np.testing.assert_allclose(xi_member, xi_existing, rtol=0, atol=1e-12 * scale)

    # Multipoles of the matrix projection against the existing midpoint sums
    pk_ells = pktoxi.compute_pk_ells_stack(pk[None])[0]
    pk_ells_existing = pktoxi.compute_pk_ells(pk)
    # Roundoff relative to the monopole (P_6 of this spectrum is pure midpoint error)
    scale = np.abs(pk_ells_existing[0]).max()
    assert np.all(np.abs(pk_ells - pk_ells_existing) <= 1e-13 * scale)


def test_stacked_transform_bounds_error(backends):
    backend = backends["lyaxlya"]
    stack = backend.compute(EFT_PARAMETERS, "full")
    pktoxi = PktoXi(
        backend.k_grid, backend.muk_grid, make_model_config(), mu_weights=backend.mu_weights
    )
    r_grid = np.array([10.0, 1e8])
    with pytest.raises(VegaBoundsError):
        pktoxi.compute_stack(r_grid, np.array([0.5, 0.5]), stack)


def test_quadrature_weights_validation():
    k_grid = np.logspace(-4, 1, 32)
    mu_nodes, mu_weights = gauss_legendre_mu_nodes(12)
    with pytest.raises(ValueError, match="weights"):
        PktoXi(k_grid, mu_nodes[:, None], make_model_config(), mu_weights=mu_weights[:-1])


def test_correlation_function_stack(backends):
    backend = backends["lyaxqso"]
    stack = backend.compute(EFT_PARAMETERS, "full", templates=True)

    config = configparser.ConfigParser()
    config["model"] = {"z evol LYA": "bias_vs_z_std", "z evol QSO": "bias_vs_z_std"}
    config["cosmo"] = {"cosmo fit func": "ap_at"}
    coordinates = RtRpCoordinates(-100.0, 100.0, 100.0, 25, 25, z_eff=2.33)
    coordinates.z_grid = 2.33 + 0.1 * coordinates.rp_grid / 100.0
    # Hand-made fiducial: CorrelationFunction builds a LinearCosmology from it, which needs
    # the (here unused) template spectra
    fiducial = {
        "z_eff": 2.33,
        "z_fiducial": 2.3,
        "Omega_m": 0.31,
        "Omega_de": 0.69,
        "k": backend.k_grid,
        "pk_full": np.ones_like(backend.k_grid),
        "pk_smooth": np.ones_like(backend.k_grid),
    }
    xi_core = CorrelationFunction(
        config["model"],
        fiducial,
        coordinates,
        ScaleParameters(config["cosmo"]),
        LYA,
        QSO,
    )
    pktoxi = PktoXi(
        backend.k_grid,
        backend.muk_grid,
        config["model"],
        mu_weights=backend.mu_weights,
        ell_max=backend.ell_max,
    )
    params = EFT_PARAMETERS | {
        "ap": 1.02,
        "at": 0.97,
        "drp_QSO": 0.5,
        "alpha_LYA": 2.9,
        "alpha_QSO": 1.44,
        # Peak component: the ap_at parametrisation applies (ap, at)
        "peak": True,
    }

    xi_stack = xi_core.compute_stack(stack, pktoxi, params)
    rescaled_r, rescaled_mu = xi_core.rescaled_coordinates
    expected_r, expected_mu = CorrelationFunction._rescale_coords(
        coordinates.r_grid, coordinates.mu_grid, 1.02, 0.97, 0.5
    )
    np.testing.assert_array_equal(rescaled_r, expected_r)
    np.testing.assert_array_equal(rescaled_mu, expected_mu)

    # Member-by-member equality with the single-spectrum compute
    for member, xi_member in zip(stack, xi_stack):
        xi_single = xi_core.compute(member, None, pktoxi, params)
        scale = np.abs(xi_single).max()
        np.testing.assert_allclose(xi_member, xi_single, rtol=0, atol=1e-12 * scale)


# ---------------------------------------------------------------------------------------
# (e) Parameter mapping and configuration checks
# ---------------------------------------------------------------------------------------


def test_two_of_three_rule(backends):
    backend = backends["lyaxlya"]
    growth_rate = 0.95
    bias, beta = -0.12, 1.6
    bias_eta = beta * bias / growth_rate
    base = {"growth_rate": growth_rate}

    for given in (
        {"bias_LYA": bias, "beta_LYA": beta},
        {"bias_LYA": bias, "bias_eta_LYA": bias_eta},
        {"bias_eta_LYA": bias_eta, "beta_LYA": beta},
        # With all three, bias and beta are used (Vega's rule)
        {"bias_LYA": bias, "beta_LYA": beta, "bias_eta_LYA": 10.0},
    ):
        eft_params, f, amplitude = backend.map_parameters(base | given)
        assert f == growth_rate and amplitude == 1.0
        assert eft_params["bias_LYA"] == pytest.approx(bias, rel=1e-14)
        assert eft_params["bias_eta_LYA"] == pytest.approx(bias_eta, rel=1e-14)

    with pytest.raises(ValueError, match="two of"):
        backend.map_parameters(base | {"bias_LYA": bias})
    with pytest.raises(ValueError, match="growth_rate"):
        backend.map_parameters({"bias_LYA": bias, "beta_LYA": beta})


def test_sigma8_ratio_and_coefficients(backends):
    backend = backends["lyaxqso"]
    eft_params, f, amplitude = backend.map_parameters(EFT_PARAMETERS | {"unrelated": 1.0})
    assert f == GROWTH_RATE
    assert amplitude == pytest.approx(SIGMA8_RATIO**2, rel=1e-15)
    assert eft_params["cx"] == EFT_PARAMETERS["cx"]
    assert eft_params["cs2_QSO"] == EFT_PARAMETERS["cs2_QSO"]
    assert "unrelated" not in eft_params and "sigma8_ratio" not in eft_params

    with pytest.raises(ValueError, match="sigma8_ratio"):
        backend.map_parameters(EFT_PARAMETERS | {"sigma8_ratio": -1.0})


def test_qso_convention_errors(backends):
    backend = backends["lyaxqso"]
    lya = {"growth_rate": 0.95, "bias_LYA": -0.12, "beta_LYA": 1.6}

    # bias_eta_QSO = 1 or beta_QSO = f / bias_QSO are accepted
    backend.map_parameters(lya | {"bias_QSO": 3.5, "bias_eta_QSO": 1})
    backend.map_parameters(lya | {"bias_QSO": 3.5, "beta_QSO": 0.95 / 3.5})
    backend.map_parameters(lya | {"bias_QSO": 3.5, "beta_QSO": 0.95 / 3.5, "bias_eta_QSO": 1})

    with pytest.raises(ValueError, match="bias_eta_QSO = 1"):
        backend.map_parameters(lya | {"bias_QSO": 3.5, "bias_eta_QSO": 0.8})
    with pytest.raises(ValueError, match="implies bias_eta_QSO"):
        backend.map_parameters(lya | {"bias_QSO": 3.5, "beta_QSO": 0.25})
    with pytest.raises(ValueError, match="implies bias_eta_QSO"):
        backend.map_parameters(lya | {"bias_QSO": 3.5, "beta_QSO": 0.25, "bias_eta_QSO": 1})


def test_regulator_required():
    config = make_model_config()
    del config["eft-regulator-k-half"]
    with pytest.raises(ValueError, match="regulator"):
        EFTPowerSpectrum(config, LYA, LYA, np.logspace(-4, 2, 64))

    config = make_model_config()
    del config["eft-regulator-power"]
    with pytest.raises(ValueError, match="regulator"):
        EFTPowerSpectrum(config, LYA, LYA, np.logspace(-4, 2, 64))

    # The standard model's parametrization is refused with the EFT model
    config = make_model_config(pk_damping_scale=0.5)
    with pytest.raises(ValueError, match="eft-regulator-k-half"):
        EFTPowerSpectrum(config, LYA, LYA, np.logspace(-4, 2, 64))


@pytest.mark.parametrize("scale, power", [(0.5, 2), (0.25, 4), (0.1, 6)])
def test_half_power_regulator_matches_standard_damping(scale, power):
    """k_1/2 = (2 ln 2 / s^2)^(1/n) reproduces exp(-s^2 k^n / 2) and halves P at k_1/2."""
    k_grid = np.logspace(-3, 2, 200)
    k_half = (2 * np.log(2) / scale**2) ** (1 / power)

    regulator = half_power_regulator(k_grid, k_half, power)
    standard_damping = np.exp(-(scale**2) * k_grid**power / 2)

    np.testing.assert_allclose(regulator, standard_damping, rtol=1e-12, atol=1e-300)
    assert half_power_regulator(k_half, k_half, power) == pytest.approx(0.5, rel=1e-14)


@pytest.mark.parametrize(
    "option, value",
    [
        ("small scale nl", "dnl_arinyo"),
        ("model-hcd", "Rogers2018"),
        ("UVB-fluctuations", "True"),
        ("velocity dispersion", "lorentz"),
        ("radiation effects", "True"),
        ("fullshape smoothing", "gauss"),
    ],
)
def test_unsupported_options(option, value):
    config = make_model_config()
    config[option] = value
    with pytest.raises(NotImplementedError, match=option):
        EFTPowerSpectrum(config, LYA, LYA, np.logspace(-4, 2, 64))

    # Disabled switches are accepted
    config = make_model_config()
    config["radiation effects"] = "False"
    check_eft_model_options(config)


def test_model_selection_and_rmu_binning():
    assert uses_eft_power_spectrum(make_model_config())
    config = make_model_config()
    del config["power-spectrum"]
    assert not uses_eft_power_spectrum(config)
    config["power-spectrum"] = "eft2loop"
    with pytest.raises(ValueError, match="Unknown power-spectrum"):
        uses_eft_power_spectrum(config)

    with pytest.raises(NotImplementedError, match="r_par, r_perp"):
        EFTPowerSpectrum(make_model_config(), LYA, LYA, np.logspace(-4, 2, 64), rmu_binning=True)


def test_options_forwarded_to_eftkernels():
    config = make_model_config(
        eft_num_mu=8, eft_nmax=128, eft_k_nl=2.0, eft_cs6_term=True, eft_stochastic_terms=False
    )
    config["ell_max"] = "6"
    backend = EFTPowerSpectrum(config, LYA, QSO, np.logspace(-4, 2, 64))
    model = backend.eft_model
    assert backend.num_mu == 8 and model.muk_size == 8 and backend.ell_max == 6
    assert model.nmax == 128 and model.knl == 2.0
    assert model.add_cs6_term and not model.add_stochastic_terms
    assert not (model.kaiser_only or model.tree_only or model.no_ir_resummation)
