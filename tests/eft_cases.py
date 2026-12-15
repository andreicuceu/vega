"""Synthetic geometry and configurations of the EFT model tests (``tests/test_eft_model.py``).

The one-loop EFT model (``power-spectrum = eft1loop``) is tested through ``VegaInterface`` on
a small synthetic geometry with the structure of the DESI DR2 data:

- a Lya x Lya auto-correlation (r_par in [0, 160] Mpc/h) and a Lya x QSO cross-correlation
  (r_par in [-160, 160] Mpc/h), both with r_perp in [0, 160] Mpc/h, in 8 Mpc/h data bins;
- separate distortion-matrix files with a model grid twice as fine in each direction
  (``COEFMOD = 2``, 4 Mpc/h), as for the DR2 dmats (auto 3750 x 15000, cross 7500 x 30000
  there; 400 x 1600 and 800 x 3200 here). The synthetic distortion averages the four model
  bins of each data bin and subtracts 5% of the mean along the line of sight (same r_perp),
  in the spirit of the continuum-fitting projection; it is sparse (2.5% / 1.3% fill);
- diagonal covariances and a data vector of Gaussian noise, so that chi2 values can be
  checked; the bin redshifts vary across the grid so that the bias evolution and growth
  scaling are not trivial.

The fiducial template is the eftkernels Planck18 z = 2.33 template bundled with Vega
(``Planck18/Planck18_z_2.33_eftkernels.fits``, no-wiggle column ``PKNW``). The effective
redshift differs from the template redshift so that the z_eff rescaling is exercised.
"""

import configparser

import numpy as np
from astropy.io import fits

EFT_TEMPLATE = "Planck18/Planck18_z_2.33_eftkernels.fits"
NO_WIGGLE_COLUMN = "PKNW"
Z_EFF = 2.40

# Data bins and model-grid refinement of the distortion matrices
BIN_SIZE = 8.0
NUM_RT_BINS = 20
COEFF_BINNING_MODEL = 2
LOS_PROJECTION_AMPLITUDE = 0.05

# Data noise and covariance (diagonal)
DATA_SIGMA = 2e-4
NOISE_SEED = 20261214

# Regulator of the EFT and standard models: s = 0.5 Mpc/h, n = 2 in the standard model's
# parametrization exp(-s^2 k^n / 2), i.e. the half-power wavenumber below for the EFT model
DAMPING_SCALE = 0.5
DAMPING_POWER = 2
REGULATOR_K_HALF = (2 * np.log(2) / DAMPING_SCALE**2) ** (1 / DAMPING_POWER)

CORRELATIONS = {
    "lyaxlya": {
        "tracer1": ("LYA", "continuous"),
        "tracer2": ("LYA", "continuous"),
        "rp_range": (0.0, 160.0),
    },
    "lyaxqso": {
        "tracer1": ("LYA", "continuous"),
        "tracer2": ("QSO", "discrete"),
        "rp_range": (-160.0, 160.0),
    },
}

# Parameter values: DR2-like linear parameters in the (bias, bias_eta, f) parametrization and
# the representative EFT coefficients of tests/eft_mu_quadrature_accuracy.py (project), with
# the QSO coefficients 1.7 times the forest ones
FOREST_EFT_COEFFICIENTS = {
    "b2": 0.07,
    "bG2": -0.03,
    "bEta2": 0.04,
    "bdeltaeta": -0.06,
    "bKKPar": 0.02,
    "bPi2Par": 0.05,
    "bPi3Par": 0.013,
    "bdeltaPi2Par": -0.017,
    "bKPi2Par": 0.019,
    "bEtaPi2Par": -0.023,
    "bGamma3": 0.031,
    "cs": 0.11,
    "cs2": -0.09,
    "cs4": 0.08,
    "Pshot": 0.7,
    "a0": 0.12,
    "a2": -0.08,
    "a4": 0.05,
}
QUASAR_COEFFICIENT_SCALING = 1.7

BASE_PARAMETERS = {
    "bias_LYA": -0.117,
    "bias_eta_LYA": -0.205,
    "alpha_LYA": 2.9,
    "bias_QSO": 3.4,
    "bias_eta_QSO": 1.0,
    "alpha_QSO": 1.44,
    "drp_QSO": 0.3,
    "bao_amp": 1.0,
    "phi": 1.02,
    "alpha": 0.99,
    "phi_smooth": 0.97,
    "alpha_smooth": 1.015,
    "phi_full": 1.01,
    "alpha_full": 0.985,
    "cx": 0.025,
}


def eft_parameters():
    """Parameters of the EFT test configurations.

    Returns
    -------
    dict
        Linear parameters, scale parameters, and EFT coefficients of LYA and QSO (``cx``
        included); ``growth_rate`` and ``sigma8_ratio`` are set by Vega. ``bGamma3_LYA``
        is absent: it is fixed to zero by default (``eft-lya-bgamma3 = False``), and the
        forest selection cubic biases are not used by the QSO.
    """
    parameters = dict(BASE_PARAMETERS)
    for key, value in FOREST_EFT_COEFFICIENTS.items():
        if key != "bGamma3":
            parameters[f"{key}_LYA"] = value
        parameters[f"{key}_QSO"] = QUASAR_COEFFICIENT_SCALING * value
    return parameters


def _bin_centres(low, high, num_bins):
    """Centres of ``num_bins`` equal bins on [low, high]."""
    edges = np.linspace(low, high, num_bins + 1)
    return 0.5 * (edges[1:] + edges[:-1])


def _grid(rp_range, num_rp, num_rt, rt_max):
    """Flattened (r_par, r_perp, z) bin centres, r_par varying slowest (picca order)."""
    rp_centres = _bin_centres(*rp_range, num_rp)
    rt_centres = _bin_centres(0.0, rt_max, num_rt)
    rt_grid, rp_grid = np.meshgrid(rt_centres, rp_centres)
    rp_grid, rt_grid = rp_grid.ravel(), rt_grid.ravel()

    # Redshift of the pairs: a smooth variation of +-0.15 around z_eff across the grid
    z_grid = Z_EFF + 0.15 * np.sin(np.pi * rt_grid / rt_max) * np.cos(np.pi * rp_grid / 400.0)
    return rp_grid, rt_grid, z_grid


def synthetic_distortion_matrix(rp_range, num_rp, num_rt):
    """Sparse-structured synthetic distortion matrix from the fine model grid to the data.

    Each data bin is the mean of its COEFF_BINNING_MODEL^2 model sub-bins, minus
    LOS_PROJECTION_AMPLITUDE times the mean of the model bins at the same r_perp (all r_par),
    a crude analogue of the line-of-sight projection of continuum fitting.

    Parameters
    ----------
    rp_range : tuple of float
        Range of r_par in Mpc/h.
    num_rp, num_rt : int
        Number of data bins in r_par and r_perp.

    Returns
    -------
    2D Array
        Distortion matrix, shape (num_rp num_rt, num_rp num_rt COEFF_BINNING_MODEL^2).
    """
    num_rp_model = num_rp * COEFF_BINNING_MODEL
    num_rt_model = num_rt * COEFF_BINNING_MODEL
    dmat = np.zeros((num_rp * num_rt, num_rp_model * num_rt_model))

    for data_rp in range(num_rp):
        for data_rt in range(num_rt):
            row = data_rp * num_rt + data_rt
            sub_rp = data_rp * COEFF_BINNING_MODEL + np.arange(COEFF_BINNING_MODEL)
            sub_rt = data_rt * COEFF_BINNING_MODEL + np.arange(COEFF_BINNING_MODEL)

            # Average of the model sub-bins of the data bin
            columns = (sub_rp[:, None] * num_rt_model + sub_rt[None, :]).ravel()
            dmat[row, columns] += 1.0 / columns.size

            # Line-of-sight projection: all model r_par at the r_perp of the data bin
            los_columns = (np.arange(num_rp_model)[:, None] * num_rt_model + sub_rt).ravel()
            dmat[row, los_columns] -= LOS_PROJECTION_AMPLITUDE / los_columns.size

    return dmat


def write_synthetic_correlations(directory):
    """Write the synthetic data and distortion-matrix files of both correlations.

    Parameters
    ----------
    directory : pathlib.Path
        Output directory.

    Returns
    -------
    dict
        For each correlation name, the paths ``{'data': ..., 'dmat': ...}`` (str).
    """
    rng = np.random.default_rng(NOISE_SEED)
    rt_max = NUM_RT_BINS * BIN_SIZE
    paths = {}

    for name, setup in CORRELATIONS.items():
        rp_range = setup["rp_range"]
        num_rp = int(round((rp_range[1] - rp_range[0]) / BIN_SIZE))

        # Data file: picca cf/xcf format, diagonal covariance and Gaussian noise
        rp_grid, rt_grid, z_grid = _grid(rp_range, num_rp, NUM_RT_BINS, rt_max)
        num_bins = rp_grid.size
        covariance = np.diag(np.full(num_bins, DATA_SIGMA**2))
        data_vector = rng.normal(0.0, DATA_SIGMA, num_bins)

        columns = [
            fits.Column(name="RP", format="D", array=rp_grid),
            fits.Column(name="RT", format="D", array=rt_grid),
            fits.Column(name="Z", format="D", array=z_grid),
            fits.Column(name="DA", format="D", array=data_vector),
            fits.Column(name="CO", format=f"{num_bins}D", array=covariance),
            fits.Column(name="NB", format="K", array=np.full(num_bins, 1000)),
        ]
        header = fits.Header()
        header["RPMIN"], header["RPMAX"] = rp_range
        header["RTMAX"] = rt_max
        header["NP"], header["NT"] = num_rp, NUM_RT_BINS
        data_hdu = fits.BinTableHDU.from_columns(columns, header=header, name="COR")
        data_path = directory / f"{name}_data.fits"
        fits.HDUList([fits.PrimaryHDU(), data_hdu]).writeto(data_path, overwrite=True)

        # Distortion-matrix file with the finer model grid
        rp_model, rt_model, z_model = _grid(
            rp_range, num_rp * COEFF_BINNING_MODEL, NUM_RT_BINS * COEFF_BINNING_MODEL, rt_max
        )
        dmat = synthetic_distortion_matrix(rp_range, num_rp, NUM_RT_BINS)
        dmat_header = header.copy()
        dmat_header["COEFMOD"] = COEFF_BINNING_MODEL
        dmat_hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name="DM", format=f"{dmat.shape[1]}D", array=dmat)],
            header=dmat_header,
            name="DMAT",
        )
        attributes_hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="RP", format="D", array=rp_model),
                fits.Column(name="RT", format="D", array=rt_model),
                fits.Column(name="Z", format="D", array=z_model),
            ],
            name="ATTRI",
        )
        dmat_path = directory / f"{name}_dmat.fits"
        fits.HDUList([fits.PrimaryHDU(), dmat_hdu, attributes_hdu]).writeto(
            dmat_path, overwrite=True
        )

        paths[name] = {"data": str(data_path), "dmat": str(dmat_path)}

    return paths


def _write_config(path, sections):
    """Write a config file from a dictionary of sections."""
    config = configparser.ConfigParser()
    config.optionxform = str
    for section, options in sections.items():
        config[section] = {key: str(value) for key, value in options.items()}
    with open(path, "w") as file:
        config.write(file)


def write_eft_configs(
    directory,
    data_paths,
    correlations=("lyaxlya", "lyaxqso"),
    scaling="separate",
    model_options=None,
    correlation_sections=None,
    main_sections=None,
    parameters=None,
    tag="eft",
):
    """Write the main and correlation configs of an EFT test run.

    Parameters
    ----------
    directory : pathlib.Path
        Output directory of the configs.
    data_paths : dict
        Output of :func:`write_synthetic_correlations`.
    correlations : tuple of str, optional
        Correlations of the run. Default is both.
    scaling : {'separate', 'full', 'bao'}, optional
        ``separate``: phi_alpha with smooth scaling, separate peak/smooth scale parameters
        (phi, alpha for the peak, phi_smooth, alpha_smooth for the smooth component);
        ``full``: full scaling, full-shape with full-shape-alpha (phi_full, alpha_full for
        both); ``bao``: phi_alpha with the scale parameters on the peak only. Default is
        'separate'.
    model_options : dict, optional
        Options added to (or replacing) the ``[model]`` section of every correlation.
    correlation_sections : dict, optional
        Extra sections of every correlation config (e.g. ``{'broadband': {...}}``).
    main_sections : dict, optional
        Sections of the main config merged into the defaults (e.g. ``{'sample': {...}}``).
    parameters : dict, optional
        Parameters replacing :func:`eft_parameters` (``[parameters]``).
    tag : str, optional
        Prefix of the config file names. Default is 'eft'.

    Returns
    -------
    str
        Path of the main config.
    """
    model_section = {
        "power-spectrum": "eft1loop",
        "z evol LYA": "bias_vs_z_std",
        "z evol QSO": "bias_vs_z_std",
        "eft-regulator-k-half": repr(float(REGULATOR_K_HALF)),
        "eft-regulator-power": DAMPING_POWER,
    }
    model_section.update(model_options or {})

    ini_files = []
    for name in correlations:
        setup = CORRELATIONS[name]
        sections = {
            "data": {
                "name": name,
                "tracer1": setup["tracer1"][0],
                "tracer2": setup["tracer2"][0],
                "tracer1-type": setup["tracer1"][1],
                "tracer2-type": setup["tracer2"][1],
                "filename": data_paths[name]["data"],
                "distortion-file": data_paths[name]["dmat"],
            },
            "cuts": {
                "rp-min": setup["rp_range"][0],
                "rp-max": setup["rp_range"][1],
                "rt-min": 0.0,
                "rt-max": NUM_RT_BINS * BIN_SIZE,
                "r-min": 20.0,
                "r-max": 150.0,
                "mu-min": -1.0,
                "mu-max": 1.0,
            },
            "model": model_section,
        }
        sections.update(correlation_sections or {})
        ini_path = directory / f"{tag}_{name}.ini"
        _write_config(ini_path, sections)
        ini_files.append(str(ini_path))

    cosmo_fit_type = {
        "separate": {"cosmo fit func": "phi_alpha", "smooth-scaling": True},
        "full": {"cosmo fit func": "phi_alpha", "full-shape": True, "full-shape-alpha": True},
        "bao": {"cosmo fit func": "phi_alpha"},
    }[scaling]

    main = {
        "data sets": {"zeff": Z_EFF, "ini files": " ".join(ini_files)},
        "cosmo-fit type": cosmo_fit_type,
        # no-wiggle-column is left to its default for EFT runs (NO_WIGGLE_COLUMN = PKNW)
        "fiducial": {"filename": EFT_TEMPLATE},
        "control": {},
        "output": {"filename": str(directory / f"{tag}_output")},
        "sample": {},
        "parameters": eft_parameters() if parameters is None else parameters,
    }
    for section, options in (main_sections or {}).items():
        main.setdefault(section, {}).update(options)

    main_path = directory / f"{tag}_main.ini"
    _write_config(main_path, main)
    return str(main_path)
