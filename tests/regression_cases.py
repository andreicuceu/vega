"""Model configurations and inputs of the regression fixtures (``tests/data/regression``).

The regression fixtures freeze the output of the BAO and Arinyo full-shape models of the joint
fit of the four Lya correlations (Lya x Lya, Lya x Lyb, Lya x QSO, Lyb x QSO) at fixed
parameters, so that refactors of the model code can be shown to leave the results unchanged.
This module holds what both the generator (``tests/generate_regression_fixtures.py``) and the
test (``tests/test_regression_models.py``) need:

- ``CASES``: the model options, scale cuts, parameters and sampled parameters of each case,
  mirroring the DESI DR2 BAO and full-shape baselines as far as the bundled test data allow;
- ``write_regression_inputs``: the inputs derived at run time from ``tests/data``;
- ``build_case_configs``: the configs of a case, written with ``vega.BuildConfig`` (used only by
  the generator, which stores them as templates in ``tests/data/regression/configs``);
- ``materialize_case_configs``: the stored config templates with the paths of a given run.

The test reads the stored config templates rather than calling ``BuildConfig``, so that a
change of the config builder (e.g. of its defaults) cannot change the model under test.

Inputs derived from ``tests/data`` (written to a temporary directory by the test):

- copies of the four test correlations (``cf_lya-exp``, ``cf_lyb-exp``, ``xcf_lya-exp``,
  ``xcf_lyb-exp``) with a fiducial cosmology (``DATA_FILE_COSMOLOGY``) added to the header.
  The new-metal model needs it to convert the forest redshifts to comoving separations, and the
  bundled files have none. The files carry no covariance and no distortion matrix, so Vega uses
  identity matrices for both;
- two synthetic stacked-weight files (``delta_attributes_lya.fits``,
  ``delta_attributes_lyb.fits``) for the new-metal matrices of the Lya and Lyb forest regions,
  in the format of picca's ``delta_attributes`` (``LOGLAM``, ``WEIGHT``). The QSO redshift
  distribution of the crosses is that of ``tests/data/qsoauto_zcat.fits``.
"""

import shutil
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from astropy.io import fits

TESTS_DIR = Path(__file__).resolve().parent
REGRESSION_DIR = TESTS_DIR / "data" / "regression"
CONFIG_TEMPLATES_DIR = REGRESSION_DIR / "configs"

# Placeholders of the run-dependent paths in the stored config templates
INPUTS_PLACEHOLDER = "@REGRESSION_INPUTS@"
TESTS_PLACEHOLDER = "@TESTS_DIR@"

# Correlations of the joint fit (Vega naming convention), in the order of the configs
FIT_TYPE = "lyaxlya_lyaxlyb_lyaxqso_lybxqso"

# Test correlation file of each correlation, in tests/data
CORRELATION_FILES = {
    "lyaxlya": "cf_lya-exp.fits.gz",
    "lyaxlyb": "cf_lyb-exp.fits.gz",
    "lyaxqso": "xcf_lya-exp.fits.gz",
    "lybxqso": "xcf_lyb-exp.fits.gz",
}

# Cosmology added to the header of the correlation copies (the values used for the synthetic
# new-metal setups of test_metals.py)
DATA_FILE_COSMOLOGY = {"OMEGAM": 0.3147, "OMEGAK": 0.0, "OMEGAR": 0.0, "WL": -1.0}

# Synthetic stacked weights of the forest pixels: number of pixels, observed wavelength range
# [Angstrom] and relative modulation of the weights. The Lyb region is bluer than the Lya one.
# The small number of pixels keeps the new-metal matrices cheap to build.
NUM_FOREST_PIXELS = 120
FOREST_WAVELENGTH_RANGES = {"lya": (3600.0, 5500.0), "lyb": (3600.0, 4600.0)}
FOREST_WEIGHT_MODULATION = {"lya": 0.5, "lyb": 0.3}

# Template of the fiducial linear power spectrum of the DR2 baselines
FIDUCIAL_TEMPLATE = "Planck18/DESI-2024_z_2.33.fits"
Z_EFF = 2.33

# Metal lines of the DR2 BAO and full-shape baselines
METALS = ["SiII(1190)", "SiII(1193)", "SiIII(1207)", "SiII(1260)", "CIV(eff)"]
SILICON_LINES = ["SiII(1190)", "SiII(1193)", "SiIII(1207)", "SiII(1260)"]

# Options of the new-metal matrices of the DR2 baselines ([metal-matrix])
METAL_MATRIX_OPTIONS = {
    "rebin_factor": "3",
    "weight_evol_LYA": "2.9",
    "weight_evol_QSO": "1.44",
    "z_ref_objects": "2.25",
    "z_bins_objects": "1000",
}

# ----------------------------------------------------------------------------------------------
# Model options
# ----------------------------------------------------------------------------------------------

# Correlation model of the DR2 BAO baseline (benchmarks/bao): Kaiser model with the
# Arinyo-i-Prats et al. (2015) correction in the autos, BAO broadening, HCDs (Rogers et al.
# 2018), metals with new-metal matrices and fast metals, DESI instrumental systematics in the
# autos, Lorentzian QSO velocity dispersion and transverse proximity effect in the crosses.
# Only the BAO peak is rescaled (ap, at); no small-scale marginalization.
BAO_MODEL_OPTIONS = {
    "scale_params": "ap_at",
    "template": FIDUCIAL_TEMPLATE,
    "full_shape": False,
    "full_shape_alpha": False,
    "smooth_scaling": False,
    "model-binning": True,
    "bao_broadening": True,
    "small_scale_nl": True,
    "velocity_dispersion": "lorentz",
    "radiation_effects": True,
    "hcd_model": "Rogers2018",
    "metals": METALS,
    "new_metals": True,
    "rp_only_metal_mats": False,
    "metal_matrix_convention": "estimator",
    "metal-matrix": METAL_MATRIX_OPTIONS,
    "use_metal_autos": True,
    "desi-instrumental-systematics": True,
    "marginalize-all-rmin-cuts": False,
}

# Correlation model of the DR2 full-shape baseline (benchmarks/dr2_full_shape): the BAO model
# plus UV background fluctuations (with the UV shot noise in the autos), the Arinyo correction
# removed from the peak, independent rescaling of the peak (phi, alpha) and of the smooth
# component (phi_smooth, alpha_smooth), and the analytic marginalization of all bins below
# r-min, matching the data binning.
FULLSHAPE_MODEL_OPTIONS = BAO_MODEL_OPTIONS | {
    "scale_params": "phi_alpha",
    "smooth_scaling": True,
    "skip-nl-model-in-peak": True,
    "UVB-fluctuations": True,
    "marginalize-all-rmin-cuts": True,
    "marginalize-prior-sigma": 10.0,
    "fit-marginalized-scales": True,
    "marginalize-match-data-bins": True,
}

# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------

# Parameters common to the DR2 baselines (fixed in the fits)
COMMON_PARAMETERS = {
    "sigmaNL_per": 3.24,
    "sigmaNL_par": 6.36984,
    "bao_amp": 1.0,
    "alpha_LYA": 2.9,
    "bias_eta_QSO": 1.0,
    "alpha_QSO": 1.44,
    "qso_rad_asymmetry": 0.0,
    "qso_rad_lifetime": 9e99,
    "qso_rad_decrease": 300.0,
    **{f"beta_{metal}": 0.5 for metal in METALS},
    **{f"alpha_{metal}": 1.0 for metal in SILICON_LINES},
    # CIV(eff) is an effective tracer of the CIV absorbers without redshift evolution
    "alpha_CIV(eff)": 0.0,
}

# [parameters] of benchmarks/bao/main-baseline.ini (best fit of the DR2 BAO baseline)
BAO_PARAMETERS = COMMON_PARAMETERS | {
    "ap": 1.0019869090771756,
    "at": 0.9946261237705591,
    "bias_LYA": -0.14390517635959213,
    "beta_LYA": 1.3574827261571696,
    "bias_QSO": 3.546809063274911,
    "growth_rate": 0.9674624900622072,
    "dnl_arinyo_q1": 0.8558,
    "dnl_arinyo_q2": 0.267,
    "dnl_arinyo_kv": 1.11454,
    "dnl_arinyo_av": 0.5378,
    "dnl_arinyo_bv": 1.607,
    "dnl_arinyo_kp": 19.47,
    "bias_hcd": -0.013719305722773648,
    "beta_hcd": 0.5006796302394909,
    "L0_hcd": 5.183747994443349,
    "drp_QSO": 0.5538625946195407,
    "sigma_velo_disp_lorentz_QSO": 3.327762322691719,
    "qso_rad_strength": 0.48210212009705133,
    "bias_SiII(1190)": -0.0036639260240174704,
    "bias_SiII(1193)": -0.0031561621886180818,
    "bias_SiIII(1207)": -0.006929443512053902,
    "bias_SiII(1260)": -0.00348866398691555,
    "bias_CIV(eff)": -0.01902289877545477,
    "desi_inst_sys_amp": 0.00021962843867588707,
}

# [parameters] of benchmarks/dr2_full_shape/main-baseline.ini (best fit of the DR2 full-shape
# baseline). The best-fit qso_rad_strength (1.3e-7) makes the proximity effect negligible;
# 0.36 (the starting value of examples/DESI_data_fullshape) is used instead so that the
# fixtures test the proximity-effect model.
FULLSHAPE_PARAMETERS = COMMON_PARAMETERS | {
    "phi": 1.0006682616331768,
    "alpha": 1.0001509152723944,
    "phi_smooth": 1.0064126039590862,
    "alpha_smooth": 1.0462853212266083,
    "bias_LYA": -0.18145251782384145,
    "beta_LYA": 1.119531402115579,
    "bias_QSO": 3.4339252453866314,
    "growth_rate": 1.3829168086240857,
    "dnl_arinyo_q1": 0.303,
    "dnl_arinyo_q2": 0.267,
    "dnl_arinyo_kv": 0.576,
    "dnl_arinyo_av": 0.443,
    "dnl_arinyo_bv": 1.66,
    "dnl_arinyo_kp": 11.062,
    "bias_hcd": -0.0027882129671263018,
    "beta_hcd": 0.5002419190375046,
    "L0_hcd": 5.054977659028896,
    "drp_QSO": 0.2864411558218277,
    "sigma_velo_disp_lorentz_QSO": 3.7744597092915786,
    "qso_rad_strength": 0.36,
    "bias_gamma": 0.14176882851665673,
    "bias_prim": -0.66,
    "lambda_uv": 300.0,
    "uv_shotnoise_amp": 0.0,
    "bias_SiII(1190)": -0.003441588847470867,
    "bias_SiII(1193)": -0.003003408035480056,
    "bias_SiIII(1207)": -0.010882649768079978,
    "bias_SiII(1260)": -0.0028453666072456602,
    "bias_CIV(eff)": -0.019978009403105384,
    "desi_inst_sys_amp": 0.0002206170333985654,
}

# Gaussian smoothing of the full-shape model, with the values of tests/full_configs/main.ini
GAUSS_SMOOTHING_PARAMETERS = {"par_sigma_smooth": 2.0, "per_sigma_smooth": 2.0}

# ----------------------------------------------------------------------------------------------
# Sampled parameters and priors
# ----------------------------------------------------------------------------------------------

# [sample] and [priors] of the DR2 baselines. The sampled parameters do not enter the model at
# fixed parameters, but the Gaussian priors enter the chi2.
BAO_SAMPLE_PARAMS = {
    "ap": "True",
    "at": "True",
    "bias_LYA": "True",
    "beta_LYA": "True",
    "bias_QSO": "True",
    "sigma_velo_disp_lorentz_QSO": "True",
    "drp_QSO": "True",
    "qso_rad_strength": "True",
    "bias_hcd": "-1.0 0.0 -0.05 0.01",
    "beta_hcd": "True",
    "L0_hcd": "0 15",
    **{f"bias_{metal}": "True" for metal in METALS},
    "desi_inst_sys_amp": "True",
}
BAO_PRIORS = {
    "beta_hcd": "gaussian 0.50 0.09",
    "L0_hcd": "gaussian 5.0 1.0",
    "drp_QSO": "gaussian 0.0 1.0",
    "bias_QSO": "gaussian 3.4 0.2",
    "bias_CIV(eff)": "gaussian -0.019 0.005",
}

FULLSHAPE_SAMPLE_PARAMS = {
    "alpha": "True",
    "phi": "True",
    "phi_smooth": "True",
    "alpha_smooth": "True",
    "bias_LYA": "True",
    "beta_LYA": "True",
    "bias_QSO": "True",
    "growth_rate": "True",
    "sigma_velo_disp_lorentz_QSO": "True",
    "drp_QSO": "True",
    "qso_rad_strength": "True",
    "bias_hcd": "True",
    "beta_hcd": "0.0 3.0",
    "L0_hcd": "0.0 10.0",
    **{f"bias_{metal}": "True" for metal in METALS},
    "desi_inst_sys_amp": "True",
    "bias_gamma": "0.0 1.0 0.1 0.05",
}
FULLSHAPE_PRIORS = {
    "drp_QSO": "gaussian 0.0 1.0",
    "beta_hcd": "gaussian 0.50 0.09",
    "L0_hcd": "gaussian 5.0 2.0",
    "bias_CIV(eff)": "gaussian -0.019 0.005",
}

# ----------------------------------------------------------------------------------------------
# Analytic marginalization of the linear parameters (examples/DESI_data_fullshape)
# ----------------------------------------------------------------------------------------------

# Prior N(mean, sigma^2) of the CIV(eff) bias, which sets the prior of amp_CIV(eff)_CIV(eff)
CIV_BIAS_PRIOR = (-0.019, 0.005)


def get_linear_marginalization_setup(parameters):
    """Parameters, sampled parameters and priors of the full-shape case with linear marginalization.

    Follows ``examples/DESI_data_fullshape/build_configs.py``: every metal x metal correlation is
    scaled by its own amplitude ``amp_<m1>_<m2>`` (``metal-auto-amplitudes``), which makes the
    metal biases linear parameters; ``desi_inst_sys_amp``, ``qso_rad_strength``, the four Si
    biases and the metal x metal amplitudes are marginalized analytically. Unlike the example,
    the Si biases have Gaussian priors N(b, b^2) centred on the full-shape best fit instead of
    flat priors: the Si templates of the synthetic metal matrices are close to degenerate, and
    the priors keep the linear system well conditioned, so that its solution is reproducible to
    the tolerance of the test across platforms.

    Parameters
    ----------
    parameters : dict
        Parameters of the full-shape case without linear marginalization, with the reference
        metal biases ``bias_<metal>``.

    Returns
    -------
    parameters : dict
        Parameters with the amplitudes ``amp_<m1>_<m2>`` added at their prior centres.
    sample_params : dict
        Sampled parameters, without the marginalized ones and without ``bias_CIV(eff)``, which
        only entered CIV(eff) x CIV(eff) and is replaced by ``amp_CIV(eff)_CIV(eff)``.
    priors : dict
        Gaussian priors ``"gaussian mean sigma"`` of the sampled and marginalized parameters.
    marginalized_params : list of str
        Parameters listed in ``[analytic marginalization]``.
    """
    from vega.metals import Metals

    parameters = dict(parameters)
    priors = {name: prior for name, prior in FULLSHAPE_PRIORS.items() if name != "bias_CIV(eff)"}

    marginalized_params = ["desi_inst_sys_amp", "qso_rad_strength"]
    priors["qso_rad_strength"] = "gaussian 0.5 0.5"

    for metal in SILICON_LINES:
        reference_bias = parameters[f"bias_{metal}"]
        marginalized_params.append(f"bias_{metal}")
        priors[f"bias_{metal}"] = f"gaussian {reference_bias:.6g} {abs(reference_bias):.6g}"

    # Metal x metal amplitudes: N(b1 b2, (b1 b2 / 3)^2) for the Si lines, and the CIV(eff) bias
    # prior propagated linearly to b^2 for CIV(eff) x CIV(eff)
    amplitude_priors = {}
    for metal1, metal2 in combinations_with_replacement(SILICON_LINES, 2):
        bias_product = parameters[f"bias_{metal1}"] * parameters[f"bias_{metal2}"]
        bias_product = float(f"{bias_product:.6g}")
        amplitude_priors[Metals.amplitude_name(metal1, metal2)] = (
            bias_product,
            abs(bias_product) / 3,
        )

    civ_mean, civ_sigma = CIV_BIAS_PRIOR
    amplitude_priors[Metals.amplitude_name("CIV(eff)", "CIV(eff)")] = (
        civ_mean**2,
        2 * abs(civ_mean) * civ_sigma,
    )

    for name, (mean, sigma) in amplitude_priors.items():
        marginalized_params.append(name)
        parameters[name] = mean
        priors[name] = f"gaussian {mean:.6g} {sigma:.6g}"

    sample_params = {
        name: limits
        for name, limits in FULLSHAPE_SAMPLE_PARAMS.items()
        if name not in marginalized_params and name != "bias_CIV(eff)"
    }

    return parameters, sample_params, priors, marginalized_params


# ----------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------


def _get_cases():
    """Assemble the definitions of the regression cases.

    Returns
    -------
    dict
        Case name -> dictionary with ``description`` (str), ``model_options`` (options of
        ``BuildConfig``), ``fast_metals`` (bool), ``r_min_auto``, ``r_min_cross`` and ``r_max``
        (scale cuts [Mpc/h]), ``parameters``, ``sample_params``, ``priors`` (``[parameters]``,
        ``[sample]`` and ``[priors]``), ``analytic_marginalization`` (list of parameter names),
        ``use_template_growth_rate`` (bool) and ``shifted_parameters`` (the second parameter
        point at which the model is evaluated).
    """
    linear_parameters, linear_sample, linear_priors, linear_marginalized = (
        get_linear_marginalization_setup(FULLSHAPE_PARAMETERS)
    )

    cases = {
        "bao_dr2": {
            "description": (
                "DR2 BAO baseline (benchmarks/bao): ap_at peak rescaling, BAO broadening, "
                "Arinyo correction in the autos, HCDs (Rogers2018), new + fast metals, DESI "
                "instrumental systematics, Lorentzian velocity dispersion, drp, QSO radiation; "
                "r = 30-180 Mpc/h."
            ),
            "model_options": BAO_MODEL_OPTIONS,
            "fast_metals": True,
            "r_min_auto": 30.0,
            "r_min_cross": 30.0,
            "r_max": 180.0,
            "parameters": BAO_PARAMETERS,
            "sample_params": BAO_SAMPLE_PARAMS,
            "priors": BAO_PRIORS,
            "analytic_marginalization": [],
            "use_template_growth_rate": True,
        },
        "fullshape_arinyo_dr2": {
            "description": (
                "DR2 Arinyo full-shape baseline (benchmarks/dr2_full_shape): phi_alpha with "
                "smooth-scaling (phi, alpha, phi_smooth, alpha_smooth), Arinyo correction in "
                "the autos skipped in the peak, UV fluctuations and shot noise, HCDs, new + "
                "fast metals, instrumental systematics, velocity dispersion, drp, QSO "
                "radiation, analytic marginalization of all bins below r-min; "
                "r = 30 (autos) / 40 (crosses) - 200 Mpc/h."
            ),
            "model_options": FULLSHAPE_MODEL_OPTIONS,
            "fast_metals": True,
            "r_min_auto": 30.0,
            "r_min_cross": 40.0,
            "r_max": 200.0,
            "parameters": FULLSHAPE_PARAMETERS,
            "sample_params": FULLSHAPE_SAMPLE_PARAMS,
            "priors": FULLSHAPE_PRIORS,
            "analytic_marginalization": [],
            "use_template_growth_rate": False,
        },
        "fullshape_gauss-smoothing_slow-metals": {
            "description": (
                "DR2 Arinyo full-shape baseline with a Gaussian full-shape smoothing "
                "(par_sigma_smooth, per_sigma_smooth), also applied to the metals, and the "
                "slow (exact) new-metal model (fast_metals = False)."
            ),
            "model_options": FULLSHAPE_MODEL_OPTIONS
            | {"fullshape_smoothing": "gauss", "fullshape_smoothing_metals": True},
            "fast_metals": False,
            "r_min_auto": 30.0,
            "r_min_cross": 40.0,
            "r_max": 200.0,
            "parameters": FULLSHAPE_PARAMETERS | GAUSS_SMOOTHING_PARAMETERS,
            "sample_params": FULLSHAPE_SAMPLE_PARAMS,
            "priors": FULLSHAPE_PRIORS,
            "analytic_marginalization": [],
            "use_template_growth_rate": False,
        },
        "fullshape_linear-marg": {
            "description": (
                "DR2 Arinyo full-shape baseline with metal-auto-amplitudes and the analytic "
                "marginalization of the linear parameters (desi_inst_sys_amp, "
                "qso_rad_strength, Si biases, metal x metal amplitudes), as in "
                "examples/DESI_data_fullshape."
            ),
            "model_options": FULLSHAPE_MODEL_OPTIONS | {"metal-auto-amplitudes": True},
            "fast_metals": True,
            "r_min_auto": 30.0,
            "r_min_cross": 40.0,
            "r_max": 200.0,
            "parameters": linear_parameters,
            "sample_params": linear_sample,
            "priors": linear_priors,
            "analytic_marginalization": linear_marginalized,
            "use_template_growth_rate": False,
        },
    }

    # Second parameter point: the main non-linear parameters shifted by a few per cent, to
    # test the model away from the benchmark values and the reset of the internal caches
    # between evaluations
    for case in cases.values():
        case["shifted_parameters"] = get_shifted_parameters(case["parameters"])

    return cases


# Relative shifts of the parameters at the second parameter point (only those present in a case
# are shifted). drp_QSO is shifted additively, as its benchmark value can be close to zero.
RELATIVE_PARAMETER_SHIFTS = {
    "ap": 1.03,
    "at": 0.97,
    "phi": 1.02,
    "alpha": 0.98,
    "phi_smooth": 0.96,
    "alpha_smooth": 1.03,
    "bias_LYA": 1.1,
    "beta_LYA": 0.9,
    "bias_QSO": 0.95,
    "growth_rate": 1.05,
    "sigmaNL_per": 1.1,
    "dnl_arinyo_q1": 1.15,
    "dnl_arinyo_kv": 0.9,
    "bias_hcd": 1.3,
    "beta_hcd": 1.1,
    "L0_hcd": 0.9,
    "sigma_velo_disp_lorentz_QSO": 1.2,
    "qso_rad_strength": 1.2,
    "bias_gamma": 1.2,
    "bias_SiII(1190)": 1.1,
    "bias_SiIII(1207)": 0.9,
    "bias_CIV(eff)": 1.1,
    "desi_inst_sys_amp": 1.5,
    "par_sigma_smooth": 1.2,
    "per_sigma_smooth": 0.8,
}
ADDITIVE_PARAMETER_SHIFTS = {"drp_QSO": 0.3}


def get_shifted_parameters(parameters):
    """Parameter values at the second evaluation point of a case.

    Parameters
    ----------
    parameters : dict
        Parameter values of the case (first evaluation point).

    Returns
    -------
    dict
        Shifted values of the parameters of ``RELATIVE_PARAMETER_SHIFTS`` and
        ``ADDITIVE_PARAMETER_SHIFTS`` present in ``parameters`` (the others are unchanged and
        not listed).
    """
    shifted = {}
    for name, factor in RELATIVE_PARAMETER_SHIFTS.items():
        if name in parameters:
            shifted[name] = parameters[name] * factor
    for name, shift in ADDITIVE_PARAMETER_SHIFTS.items():
        if name in parameters:
            shifted[name] = parameters[name] + shift

    return shifted


CASES = _get_cases()

# ----------------------------------------------------------------------------------------------
# Inputs and configs
# ----------------------------------------------------------------------------------------------


def write_regression_inputs(inputs_dir):
    """Write the inputs derived from ``tests/data`` (see the module docstring).

    The output is deterministic: the same files are written on every call.

    Parameters
    ----------
    inputs_dir : str or pathlib.Path
        Output directory (created if missing).

    Returns
    -------
    pathlib.Path
        Absolute path of the directory.
    """
    inputs_dir = Path(inputs_dir).resolve()
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # Stacked weights of the forest pixels, uniform in log wavelength, with a smooth modulation
    pixel_index = np.arange(NUM_FOREST_PIXELS)
    for forest, wavelength_range in FOREST_WAVELENGTH_RANGES.items():
        loglam = np.linspace(*np.log10(wavelength_range), NUM_FOREST_PIXELS)
        phase = 2.0 * np.pi * pixel_index / NUM_FOREST_PIXELS
        weight = 1.0 + FOREST_WEIGHT_MODULATION[forest] * np.sin(phase)

        table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="LOGLAM", format="D", array=loglam),
                fits.Column(name="WEIGHT", format="D", array=weight),
            ]
        )
        fits.HDUList([fits.PrimaryHDU(), table]).writeto(
            inputs_dir / f"delta_attributes_{forest}.fits", overwrite=True
        )

    # Correlation copies with the cosmology in the header
    for file_name in CORRELATION_FILES.values():
        with fits.open(TESTS_DIR / "data" / file_name) as hdul:
            for keyword, value in DATA_FILE_COSMOLOGY.items():
                hdul[1].header[keyword] = value
            hdul.writeto(inputs_dir / file_name.removesuffix(".gz"), overwrite=True)

    return inputs_dir


def get_correlation_setup(case, inputs_dir):
    """Data products and scale cuts of the correlations of a case, for ``BuildConfig.build``.

    Parameters
    ----------
    case : dict
        Case definition, an item of ``CASES``.
    inputs_dir : pathlib.Path
        Directory written by ``write_regression_inputs``.

    Returns
    -------
    dict
        Correlation name -> correlation dictionary of ``BuildConfig.build``.
    """
    forest_weights = {
        "lya": str(inputs_dir / "delta_attributes_lya.fits"),
        "lyb": str(inputs_dir / "delta_attributes_lyb.fits"),
    }
    qso_catalog = str(TESTS_DIR / "data" / "qsoauto_zcat.fits")

    # In the Vega convention the forest is tracer1 and the quasars tracer2 in the crosses
    weight_files = {
        "lyaxlya": (forest_weights["lya"], forest_weights["lya"]),
        "lyaxlyb": (forest_weights["lya"], forest_weights["lyb"]),
        "lyaxqso": (forest_weights["lya"], qso_catalog),
        "lybxqso": (forest_weights["lyb"], qso_catalog),
    }

    correlations = {}
    for name, file_name in CORRELATION_FILES.items():
        is_cross = "qso" in name
        correlations[name] = {
            "corr_path": str(inputs_dir / file_name.removesuffix(".gz")),
            "weights-tracer1": weight_files[name][0],
            "weights-tracer2": weight_files[name][1],
            "r-min": case["r_min_cross"] if is_cross else case["r_min_auto"],
            "r-max": case["r_max"],
            "rp-min": -300.0,
            "fast_metals": str(case["fast_metals"]),
        }

    return correlations


def build_case_configs(case_name, inputs_dir, out_dir):
    """Write the configs of a case with ``vega.BuildConfig``.

    Parameters
    ----------
    case_name : str
        Key of ``CASES``.
    inputs_dir : pathlib.Path
        Directory written by ``write_regression_inputs``.
    out_dir : pathlib.Path
        Output directory (created if missing).

    Returns
    -------
    pathlib.Path
        Absolute path of the main config.
    """
    from vega import BuildConfig

    case = CASES[case_name]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fit_info = {
        "zeff": Z_EFF,
        # Lya: (bias, beta); QSO: beta_QSO = bias_eta_QSO * f / bias_QSO
        "bias_beta_config": {"LYA": "bias_beta", "QSO": "bias_bias_eta"},
        "use_template_growth_rate": str(case["use_template_growth_rate"]),
        "sample_params": case["sample_params"],
        "priors": case["priors"],
        "run_sampler": False,
    }
    if case["analytic_marginalization"]:
        fit_info["analytic_marginalization"] = case["analytic_marginalization"]

    config_builder = BuildConfig(case["model_options"], overwrite=True)
    main_path = config_builder.build(
        correlations=get_correlation_setup(case, Path(inputs_dir).resolve()),
        fit_type=FIT_TYPE,
        fit_info=fit_info,
        out_path=str(out_dir),
        parameters=case["parameters"],
    )

    return (out_dir / Path(main_path).name).resolve()


def materialize_case_configs(case_name, inputs_dir, out_dir):
    """Write the stored config templates of a case with the paths of the current run.

    Parameters
    ----------
    case_name : str
        Key of ``CASES``.
    inputs_dir : pathlib.Path
        Directory written by ``write_regression_inputs``.
    out_dir : pathlib.Path
        Output directory (created if missing); the configs refer to it for their outputs.

    Returns
    -------
    pathlib.Path
        Absolute path of the main config.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    replacements = {
        INPUTS_PLACEHOLDER: str(Path(inputs_dir).resolve()),
        TESTS_PLACEHOLDER: str(TESTS_DIR),
        "@CONFIG_DIR@": str(out_dir),
    }
    for template_path in sorted((CONFIG_TEMPLATES_DIR / case_name).glob("*.ini")):
        text = template_path.read_text()
        for placeholder, path in replacements.items():
            text = text.replace(placeholder, path)
        (out_dir / template_path.name).write_text(text)

    return out_dir / "main.ini"


def store_config_templates(case_name, config_dir, inputs_dir):
    """Store the configs written by ``build_case_configs`` as templates with placeholders.

    The absolute paths of the inputs, of ``tests/`` and of the config directory are replaced by
    the placeholders that ``materialize_case_configs`` fills.

    Parameters
    ----------
    case_name : str
        Key of ``CASES``.
    config_dir : pathlib.Path
        Directory of the configs written by ``build_case_configs``.
    inputs_dir : pathlib.Path
        Directory written by ``write_regression_inputs``.

    Returns
    -------
    pathlib.Path
        Directory of the stored templates.
    """
    template_dir = CONFIG_TEMPLATES_DIR / case_name
    if template_dir.exists():
        shutil.rmtree(template_dir)
    template_dir.mkdir(parents=True)

    # Longest paths first, as the inputs or config directories may lie inside tests/
    replacements = sorted(
        [
            (str(Path(inputs_dir).resolve()), INPUTS_PLACEHOLDER),
            (str(TESTS_DIR), TESTS_PLACEHOLDER),
            (str(Path(config_dir).resolve()), "@CONFIG_DIR@"),
        ],
        key=lambda item: -len(item[0]),
    )
    for config_path in sorted(Path(config_dir).glob("*.ini")):
        text = config_path.read_text()
        for path, placeholder in replacements:
            text = text.replace(path, placeholder)
        (template_dir / config_path.name).write_text(text)

    return template_dir


# ----------------------------------------------------------------------------------------------
# Model outputs
# ----------------------------------------------------------------------------------------------

# Separator of the fields of the keys of the fixture arrays: <point>__<correlation>__<quantity>
KEY_SEPARATOR = "__"


def compute_undistorted_model(vega_interface, params=None):
    """Model correlations before the distortion matrix, on the model grid.

    Vega has no public interface for the undistorted model, so the distortion step of every
    ``vega.model.Model`` is switched off for the duration of the call (``_has_distortion_mat``
    and ``_is_multipoles`` set to False) and restored afterwards. Update this function if these
    attributes change. The broadbands, if any, are applied as in the full model.

    Parameters
    ----------
    vega_interface : vega.VegaInterface
        Initialized interface.
    params : dict, optional
        Parameters overriding those of the interface, by default None.

    Returns
    -------
    dict
        Correlation name -> undistorted model correlation (1D array on the model grid).
    """
    saved_flags = {}
    for name, model in vega_interface.models.items():
        saved_flags[name] = (model._has_distortion_mat, model._is_multipoles)
        model._has_distortion_mat = False
        model._is_multipoles = False

    try:
        undistorted = vega_interface.compute_model(params, run_init=False)
    finally:
        for name, model in vega_interface.models.items():
            model._has_distortion_mat, model._is_multipoles = saved_flags[name]

    return undistorted


def evaluate_regression_outputs(vega_interface, shifted_parameters):
    """Model correlations, chi2 and log-likelihood of a case at its parameter points.

    The evaluation order is fixed: first the parameters of the config ("fiducial" point), then
    the shifted parameters ("shifted"), then the fiducial point again ("repeat"), which tests
    that no state of the previous evaluation (e.g. a cached power spectrum or smoothing kernel)
    leaks into the next one. The quantities are:

    - ``chi2`` and ``log_lik``: total chi2 (with the Gaussian priors) and log-likelihood, at
      all points;
    - ``xi_distorted``: full model (as used in the chi2) on the data grid, from
      ``VegaInterface.compute_model``, at all points;
    - ``xi_smooth``: distorted model with ``bao_amp = 0``, i.e. the smooth component (the peak
      component is ``(xi_distorted - xi_smooth) / bao_amp``), at the fiducial and shifted
      points;
    - ``marg_coeff``: best-fit analytically marginalized coefficients (small-scale modes and
      [analytic marginalization] parameters), if any, from ``log_lik(return_marg_coeff=True)``,
      at the fiducial and shifted points;
    - ``xi_undistorted``: full model before the distortion matrix, on the model grid, at the
      fiducial point only.

    Parameters
    ----------
    vega_interface : vega.VegaInterface
        Initialized interface of the case.
    shifted_parameters : dict
        Parameters overriding the config values at the shifted point.

    Returns
    -------
    dict
        ``<point>__<correlation>__<quantity>`` (correlation arrays) or ``<point>__<quantity>``
        (scalars and coefficients) -> float64 array.
    """
    outputs = {}
    points = [("fiducial", None), ("shifted", shifted_parameters), ("repeat", None)]

    for point, params in points:
        prefix = point + KEY_SEPARATOR

        # Likelihood first, as in a fit: chi2, then the log-likelihood with the coefficients
        outputs[prefix + "chi2"] = np.float64(vega_interface.chi2(params))
        log_lik, marg_coeff = vega_interface.log_lik(params, return_marg_coeff=True)
        outputs[prefix + "log_lik"] = np.float64(log_lik)

        xi_distorted = vega_interface.compute_model(params, run_init=False)
        for corr_name, xi in xi_distorted.items():
            key = KEY_SEPARATOR.join([point, corr_name, "xi_distorted"])
            outputs[key] = np.array(xi, dtype=np.float64)

        if point == "repeat":
            continue

        if marg_coeff is not None and np.size(marg_coeff) > 0:
            outputs[prefix + "marg_coeff"] = np.asarray(marg_coeff, dtype=np.float64)

        # Smooth component: the full model is bao_amp * xi_peak + xi_smooth
        params_without_peak = dict(params or {}) | {"bao_amp": 0.0}
        xi_smooth = vega_interface.compute_model(params_without_peak, run_init=False)
        for corr_name, xi in xi_smooth.items():
            key = KEY_SEPARATOR.join([point, corr_name, "xi_smooth"])
            outputs[key] = np.array(xi, dtype=np.float64)

        if point == "fiducial":
            xi_undistorted = compute_undistorted_model(vega_interface, params)
            for corr_name, xi in xi_undistorted.items():
                key = KEY_SEPARATOR.join([point, corr_name, "xi_undistorted"])
                outputs[key] = np.array(xi, dtype=np.float64)

    return outputs
