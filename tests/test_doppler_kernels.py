"""Tests of the kernels (velocity dispersion, BAO damping) applied to the Doppler term."""

import configparser

import numpy as np
import pytest
from astropy.io import fits
from scipy.special import j0

from vega import VegaInterface
from vega.pktoxi import PktoXi
from vega.utils import find_file

AREL = {"Arel1": -1.0e-3, "Arel3": 3.0e-4}
# (r_par, r_trans) [Mpc/h] of the direct evaluation, on both sides of the quasar
R_PAR_TEST = np.array([-60.0, -20.0, 15.0, 40.0, 90.0])
R_TRANS_TEST = np.array([10.0, 30.0, 5.0, 40.0, 20.0])


@pytest.fixture(scope="module")
def damped_setup():
    """Linear P(k) with a Gaussian damping, so that the direct integrals converge, and a PktoXi.

    Returns
    -------
    dict
        'k_grid' [h/Mpc], 'muk_grid' (shape (n_mu, 1)), 'pk' (P_lin(k) exp(-k^2)) and 'pktoxi'
    """
    with fits.open(find_file("Planck18/DESI-2024_z_2.33.fits")) as hdul:
        k_grid = np.array(hdul[1].data["K"])
        pk = np.array(hdul[1].data["PK"]) * np.exp(-(k_grid**2))
    config = configparser.ConfigParser()
    config.read_dict({"model": {}})
    muk_grid = ((np.arange(1000) + 0.5) / 1000)[:, None]
    pktoxi = PktoXi(k_grid, muk_grid, config["model"])
    return {"k_grid": k_grid, "muk_grid": muk_grid, "pk": pk, "pktoxi": pktoxi}


def lorentz_kernel(k_par, sigma):
    """Lorentzian velocity-dispersion kernel of one discrete tracer.

    Parameters
    ----------
    k_par : ND Array
        k_parallel [h/Mpc]
    sigma : float
        Dispersion scale [Mpc/h]

    Returns
    -------
    ND Array
        (1 + k_par^2 sigma^2)^(-1/2), same shape as k_par
    """
    return 1.0 / np.sqrt(1 + (k_par * sigma) ** 2)


def bao_damping_kernel(k_par, k_trans, sigma_par, sigma_trans):
    """Anisotropic Gaussian damping of the BAO peak.

    Parameters
    ----------
    k_par, k_trans : ND Array
        Wavevector components along and across the line of sight [h/Mpc]
    sigma_par, sigma_trans : float
        Damping scales [Mpc/h]

    Returns
    -------
    ND Array
        exp(-(k_par^2 sigma_par^2 + k_trans^2 sigma_trans^2) / 2)
    """
    return np.exp(-((k_par * sigma_par) ** 2 + (k_trans * sigma_trans) ** 2) / 2)


def direct_doppler_xi(k_grid, pk, kernel_function, r_par, r_trans, params):
    """Odd Doppler correlation by direct integration in cylindrical k coordinates.

    For P(k) = i P_I(k_par, k_trans) with P_I odd in k_par,

        xi(r_par, r_trans) = -1 / (2 pi^2) int_0^inf dk_par int_0^inf dk_trans k_trans
                             P_I sin(k_par r_par) J_0(k_trans r_trans),

    with P_I = (1 / k) [-Arel1 L1(mu) + Arel3 L3(mu)] K(k_par, k_trans) P(k). This uses neither
    the Legendre expansion nor the FFTLog, so it tests the multipole sum, its phases and the
    normalisation.

    Parameters
    ----------
    k_grid : 1D Array
        Wavenumbers of the input power spectrum [h/Mpc]
    pk : 1D Array
        Damped linear power spectrum on k_grid
    kernel_function : callable
        K(k_par, k_trans)
    r_par, r_trans : 1D Array
        Separations along and across the line of sight [Mpc/h]
    params : dict
        Arel1, Arel3

    Returns
    -------
    1D Array
        xi at each (r_par, r_trans)
    """
    # Uniform grid fine enough for r < 150 Mpc/h; P exp(-k^2) is negligible beyond k = 4
    k_axis = np.linspace(1e-5, 4.0, 2001)
    k_par, k_trans = np.meshgrid(k_axis, k_axis, indexing="ij")
    k_norm = np.hypot(k_par, k_trans)
    mu_k = k_par / k_norm

    pk_2d = np.interp(np.log(k_norm), np.log(k_grid), pk)
    angular = -params["Arel1"] * mu_k + params["Arel3"] * 0.5 * (5 * mu_k**3 - 3 * mu_k)
    odd_spectrum = angular / k_norm * kernel_function(k_par, k_trans) * pk_2d

    xi = np.zeros(len(r_par))
    for i, (separation_par, separation_trans) in enumerate(zip(r_par, r_trans)):
        integrand = odd_spectrum * k_trans * np.sin(k_par * separation_par)
        integrand *= j0(k_trans * separation_trans)
        inner = np.trapezoid(integrand, k_axis, axis=1)
        xi[i] = -np.trapezoid(inner, k_axis) / (2 * np.pi**2)
    return xi


def _vega_xi(setup, kernel, r_par, r_trans):
    """pk_to_xi_relativistic at (r_par, r_trans) with the given kernel on the (muk, k) grid."""
    r_grid = np.hypot(r_par, r_trans)
    return setup["pktoxi"].pk_to_xi_relativistic(
        r_grid, r_par / r_grid, setup["pk"], AREL, kernel=kernel
    )


def test_unit_kernel_reproduces_separable_term(damped_setup):
    """With K = 1 the multipole sum equals Arel1 nu_1 L1 + Arel3 nu_3 L3 to < 1e-5."""
    r_par, r_trans = np.meshgrid(np.arange(-198.0, 200.0, 4.0), np.arange(2.0, 200.0, 4.0))
    r_par, r_trans = r_par.ravel(), r_trans.ravel()
    unit_kernel = np.ones((len(damped_setup["muk_grid"]), len(damped_setup["k_grid"])))
    separable = _vega_xi(damped_setup, None, r_par, r_trans)
    expanded = _vega_xi(damped_setup, unit_kernel, r_par, r_trans)
    assert np.max(np.abs(expanded - separable)) < 1e-5 * np.max(np.abs(separable))


@pytest.mark.parametrize("kernel_name", ["unit", "lorentz", "bao_damping", "both"])
def test_kernel_matches_direct_integral(damped_setup, kernel_name):
    """The multipole sum agrees with a direct cylindrical integral to 0.5% of its maximum.

    Parameters
    ----------
    damped_setup : dict
        Fixture with the damped template and PktoXi
    kernel_name : str
        Which kernel to test
    """
    sigma_v, sigma_par, sigma_trans = 4.0, 6.4, 3.2
    kernel_functions = {
        "unit": lambda k_par, k_trans: np.ones_like(k_par),
        "lorentz": lambda k_par, k_trans: lorentz_kernel(k_par, sigma_v),
        "bao_damping": lambda k_par, k_trans: bao_damping_kernel(
            k_par, k_trans, sigma_par, sigma_trans
        ),
        "both": lambda k_par, k_trans: (
            lorentz_kernel(k_par, sigma_v)
            * bao_damping_kernel(k_par, k_trans, sigma_par, sigma_trans)
        ),
    }
    kernel_function = kernel_functions[kernel_name]

    k_grid, muk_grid = damped_setup["k_grid"], damped_setup["muk_grid"]
    grid_kernel = kernel_function(k_grid * muk_grid, k_grid * np.sqrt(1 - muk_grid**2))
    model = _vega_xi(damped_setup, grid_kernel, R_PAR_TEST, R_TRANS_TEST)
    direct = direct_doppler_xi(
        k_grid, damped_setup["pk"], kernel_function, R_PAR_TEST, R_TRANS_TEST, AREL
    )
    assert np.max(np.abs(model - direct)) < 5e-3 * np.max(np.abs(direct))


def test_multipole_sum_converges(damped_setup):
    """ell_max = 9 agrees with ell_max = 15 to < 1e-4 for sigma_v = 4 and the BAO damping."""
    k_grid, muk_grid = damped_setup["k_grid"], damped_setup["muk_grid"]
    k_par, k_trans = k_grid * muk_grid, k_grid * np.sqrt(1 - muk_grid**2)
    kernel = lorentz_kernel(k_par, 4.0) * bao_damping_kernel(k_par, k_trans, 6.4, 3.2)

    config = configparser.ConfigParser()
    config.read_dict({"model": {"relativistic kernel ell max": "15"}})
    high_ell = {**damped_setup, "pktoxi": PktoXi(k_grid, muk_grid, config["model"])}

    r_par, r_trans = np.meshgrid(np.arange(-198.0, 200.0, 8.0), np.arange(2.0, 200.0, 8.0))
    r_par, r_trans = r_par.ravel(), r_trans.ravel()
    default = _vega_xi(damped_setup, kernel, r_par, r_trans)
    converged = _vega_xi(high_ell, kernel, r_par, r_trans)
    assert np.max(np.abs(default - converged)) < 1e-4 * np.max(np.abs(converged))


def _write_cross_configs(tmp_path, tag, model_options, removed_options=()):
    """One-dataset Lya x QSO test config with the Doppler term and extra model options.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory in which the configs are written
    tag : str
        Suffix of the file names
    model_options : dict
        Options added to the [model] section
    removed_options : tuple of str, optional
        [model] options removed from the test config, by default none

    Returns
    -------
    pathlib.Path
        Path of the main config
    """
    corr_config = configparser.ConfigParser()
    corr_config.optionxform = str
    corr_config.read(find_file("full_configs/lyalya_qso.ini"))
    corr_config.remove_section("metals")
    corr_config["model"]["relativistic correction"] = "True"
    for name, value in model_options.items():
        corr_config["model"][name] = value
    for name in removed_options:
        corr_config.remove_option("model", name)
    corr_path = tmp_path / f"lyalya_qso_{tag}.ini"
    with open(corr_path, "w") as corr_file:
        corr_config.write(corr_file)

    main_config = configparser.ConfigParser()
    main_config.optionxform = str
    main_config.read(find_file("full_configs/main.ini"))
    main_config["data sets"]["ini files"] = str(corr_path)
    main_config["output"]["filename"] = str(tmp_path / f"output_{tag}")
    if main_config.has_section("Polychord"):
        main_config.remove_section("Polychord")
    main_path = tmp_path / f"main_{tag}.ini"
    with open(main_path, "w") as main_file:
        main_config.write(main_file)
    return main_path


def _model(vega, params):
    """Lya x QSO model of a VegaInterface for the given parameters."""
    return vega.compute_model(params, run_init=False)["lyalya_qso"]


def test_kernels_end_to_end(tmp_path):
    """Full-model checks of the kernel options.

    - Both options on, with sigma_v = 0 and no BAO damping, reproduce the separable Doppler term.
    - The Doppler term stays linear in Arel and vanishes for Arel = 0 with the kernels on.
    - The kernels change the model by a small fraction of the Doppler term.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the generated configs and outputs
    """
    vega_reference = VegaInterface(str(_write_cross_configs(tmp_path, "reference", {})))
    kernel_options = {
        "relativistic velocity dispersion": "True",
        "relativistic bao damping": "True",
    }
    vega_kernels = VegaInterface(str(_write_cross_configs(tmp_path, "kernels", kernel_options)))

    params = dict(vega_reference.params)
    params.update({"sigma_velo_disp_lorentz_QSO": 4.0, "Arel1": 0.0, "Arel3": 0.0})
    vega_reference.compute_model(params)
    vega_kernels.compute_model(params)
    without_doppler = _model(vega_reference, params)
    assert np.allclose(_model(vega_kernels, params), without_doppler, rtol=1e-12, atol=0)

    doppler_params = {**params, **AREL}
    doppler_reference = _model(vega_reference, doppler_params) - without_doppler
    doppler_kernels = _model(vega_kernels, doppler_params) - without_doppler
    double_params = {**params, "Arel1": 2 * AREL["Arel1"], "Arel3": 2 * AREL["Arel3"]}
    double_kernels = _model(vega_kernels, double_params) - without_doppler
    assert np.allclose(double_kernels, 2 * doppler_kernels, rtol=1e-8, atol=1e-14)
    relative_change = np.max(np.abs(doppler_kernels - doppler_reference))
    relative_change /= np.max(np.abs(doppler_reference))
    assert 1e-4 < relative_change < 0.5

    # No dispersion and no BAO damping: the kernel is 1 and the separable term is recovered
    trivial_params = {**params, "sigma_velo_disp_lorentz_QSO": 0.0, "sigmaNL_par": 0.0}
    trivial_params["sigmaNL_per"] = 0.0
    without_trivial = _model(vega_reference, trivial_params)
    trivial_doppler = {**trivial_params, **AREL}
    reference = _model(vega_reference, trivial_doppler) - without_trivial
    expanded = _model(vega_kernels, trivial_doppler) - without_trivial
    assert np.max(np.abs(expanded - reference)) < 1e-5 * np.max(np.abs(reference))


def test_velocity_dispersion_option_requires_the_even_model_option(tmp_path):
    """'relativistic velocity dispersion' without 'velocity dispersion' is refused.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the generated configs
    """
    kernel_option = "relativistic velocity dispersion"
    main_path = _write_cross_configs(
        tmp_path, "invalid", {kernel_option: "True"}, removed_options=("velocity dispersion",)
    )
    with pytest.raises(ValueError, match=kernel_option):
        VegaInterface(str(main_path))


@pytest.mark.parametrize("dispersion_type", ["gauss", "lorentz", "lorentz_gauss"])
def test_doppler_kernel_mirrors_even_model(dispersion_type):
    """compute_doppler_kernel is the quasar kernel of the even model, times the BAO damping on
    the peak only.

    Parameters
    ----------
    dispersion_type : str
        Value of the 'velocity dispersion' option
    """
    from vega.power_spectrum import PowerSpectrum

    config = configparser.ConfigParser()
    config.read_dict(
        {
            "model": {
                "velocity dispersion": dispersion_type,
                "relativistic velocity dispersion": "True",
                "relativistic bao damping": "True",
                "bin_size_rp": "4",
                "bin_size_rt": "4",
                "num_bins_muk": "50",
            }
        }
    )
    fiducial = {"k": np.logspace(-3, 1, 64), "pk_full": np.ones(64), "z_fiducial": 2.3}
    fiducial["z_eff"] = 2.3
    tracer1 = {"name": "LYA", "type": "continuous"}
    tracer2 = {"name": "QSO", "type": "discrete"}
    power_spectrum = PowerSpectrum(config["model"], fiducial, tracer1, tracer2)
    params = {
        "sigma_velo_disp_gauss_QSO": 2.0,
        "sigma_velo_disp_lorentz_QSO": 3.0,
        "sigmaNL_par": 6.4,
        "sigmaNL_per": 3.2,
        "growth_rate": 0.97,
    }

    k_par, k_trans = power_spectrum.k_par_grid, power_spectrum.k_trans_grid
    expected = np.ones(k_par.shape)
    if "gauss" in dispersion_type:
        expected = expected * np.exp(-0.25 * (k_par * 2.0) ** 2)
    if "lorentz" in dispersion_type:
        expected = expected * lorentz_kernel(k_par, 3.0)

    smooth_kernel = power_spectrum.compute_doppler_kernel({**params, "peak": False})
    peak_kernel = power_spectrum.compute_doppler_kernel({**params, "peak": True})
    assert np.allclose(smooth_kernel, expected, rtol=1e-12)
    peak_expected = expected * bao_damping_kernel(k_par, k_trans, 6.4, 3.2)
    assert np.allclose(peak_kernel, peak_expected, rtol=1e-12)
