"""One-loop EFT power spectrum backend of Vega, built on ``eftkernels.EFTModel``.

The division of work follows the EFT development plan: eftkernels evaluates the
redshift-space one-loop spectrum P(k, mu) (core and additive templates) on
caller-chosen (k, mu) nodes for a prepared linear cosmology; Vega applies the
observational factors (binning window G(k), high-k regulator, cut at the edges of
the FFTLog range), the Hankel transform, the configuration-space AP rescaling, the
redshift evolution and the distortion.

A correlation selects this model with ``power-spectrum = eft1loop`` in its
``[model]`` section. The options read here are:

=============================  =========  ============================================
Option                         Default    Meaning
=============================  =========  ============================================
``eft-num-mu``                 12         Gauss-Legendre nodes on 0 <= mu_k <= 1
``ell_max``                    8          Maximum even multipole of the transform
``eft-nmax``                   512        FFTLog resolution of the loops (128 to 2048)
``eft-fftlog``                 default    FFTLog settings of the loops: ``default`` or
                                         ``legacy`` (eftkernels < 0.5, see below)
``eft-k-nl``                   3.0        k_nl of the stochastic terms, in h/Mpc
``eft-cs6-term``               False      Include the mu^6 counterterm cs6
``eft-stochastic-terms``       False      Include Pshot, a0, a2, a4
``eft-lya-bgamma3``            False      Include bGamma3 of the continuous (forest)
                                         tracers; fixed to zero otherwise
``eft-cx-fiducial-growth``     True       The parameter ``cx`` is c'_x = c_x (f/f_fid)^4,
                                         whose template carries f_fid^4 instead of f^4
``eft-kaiser-only``            False      Linear Kaiser spectrum only (tests)
``eft-tree-only``              False      IR-resummed tree spectrum only (tests)
``eft-no-ir-resummation``      False      Switch off the IR resummation (tests)
``eft-k-max``                  100.0      Upper k cut in h/Mpc, at most the FFTLog k_max
``eft-regulator-k-half``       required   Half-power wavenumber k_1/2 of the regulator,
                                         P -> P exp[-ln 2 (k / k_1/2)^n], in h/Mpc
``eft-regulator-power``        required   Regulator power n (> 0)
``model binning``              True       Apply the binning window G(k)
=============================  =========  ============================================

The FFTLog settings of the one-loop integrals are those of eftkernels.
``eft-fftlog = default`` (eftkernels >= 0.5: k from 1e-5 to 1e3 h/Mpc, tilt -1.9, power-law
extension of the input outside its range) agrees with a direct quadrature of every loop
column to <= 2e-4 at k <= 4 h/Mpc (development plan step 2.9). ``legacy`` (5e-5 to 100
h/Mpc, tilt -1.7) reproduces the loops of code versions <= v1.2; its P22 contact constants
are wrong by up to 8e-3 at k <= 1 h/Mpc and 0.24 at 1-4 h/Mpc of the linear spectrum (a
change of 4.4e-4 in the DR2 joint-A chi^2). The model is set to zero outside the FFTLog
k range of the chosen settings.

Linear coefficients and their defaults (development plan step 3.0). The stochastic terms
(``Pshot``, ``a0``, ``a2``, ``a4``) are contact terms without support at the separations
fitted in configuration space, so they are off by default. The forest cubic-bias
templates obey the exact identity
T_KPi2 = -(30/101) T_Pi3 + (109/303) T_deltaPi2 + (175/404) T_Gamma3, so ``bGamma3`` of
the continuous tracers is fixed to zero by default and absorbed by the other cubic biases:
b'_KPi2 = b_KPi2 + (404/175) b_Gamma3, b'_Pi3 = b_Pi3 + (24/35) b_Gamma3,
b'_deltaPi2 = b_deltaPi2 - (436/525) b_Gamma3. Its template is then removed from the stack
and a value given for it is refused unless zero (``eft-lya-bgamma3 = True`` keeps it).
``bGamma3`` of the discrete tracers (QSO) is always kept. The coefficients with an
additive template (:meth:`EFTPowerSpectrum.linear_coefficient_names`) can be marginalized
analytically in the ``[analytic marginalization]`` section of the main config.

The mixed counterterm of a continuous x discrete cross-correlation is
P_cx = -c_x f^4 mu^4 k^4 K1^a K1^b P_IR. With ``eft-cx-fiducial-growth = True`` (default)
the Vega parameter ``cx`` is c'_x = c_x (f / f_fid)^4, with f_fid the fiducial growth rate
at z_eff, so that its template -f_fid^4 mu^4 k^4 K1^a K1^b P_IR does not scale as f^4. The
model space is the same; what changes is the variable that carries the prior. The data
constrain the amplitude c_x f^4 of this term, so a Gaussian prior of fixed width on c_x is
a prior of width proportional to f^4 on that amplitude: marginalizing c_x then adds
log det F ~ 8 ln f to -2 ln L, an effective prior proportional to f^-4 that shifts the
marginal posterior of f by about -4 sigma_f^2 / f (-0.48 sigma in the noiseless DR2
joint-A test of the development plan, step 3.0). With c'_x the prior is on the
constrained amplitude and the shift disappears. At f = f_fid both parametrizations
coincide; c_x = c'_x (f_fid / f)^4. ``eft-cx-fiducial-growth = False`` gives the
parametrization of Chudaykin & Ivanov (2025, Eq. 21).

The regulator has no default and must be set explicitly. It is parametrized by the
wavenumber k_1/2 at which it equals 1/2, so that one parameter sets the cut for any power
n. The standard model's ``pk-damping-scale``/``pk-damping-power`` (P exp(-s^2 k^n / 2),
whose s is a length only for n = 2) are rejected with the EFT model; the equivalent
half-power wavenumber is k_1/2 = (2 ln 2 / s^2)^(1/n).

The convergence study of the development plan (step 2.6, DR2 lyaxlya + lyaxqso)
recommends k_1/2 = 2.17 h/Mpc with n = 4 (s = 0.25 Mpc/h in the old parametrization):
the regulator is negligible at k <= 1 h/Mpc, and the distorted model in the fitted bins
differs from the weakly regulated limit by Delta chi^2 = 3e-4. With n = 2, k_1/2 must
stay above about 2.4 h/Mpc (s <= 0.5 Mpc/h); sharper regulators (n >= 6) with
k_1/2 below about 2.3 h/Mpc ring in xi at r = 5-25 Mpc/h.
"""

import numpy as np

from . import utils

POWER_SPECTRUM_MODELS = ("standard", "eft1loop")

# Options of the standard model that describe contaminants or nonlinear corrections
# not implemented with the EFT model in Phase 2. Boolean switches are rejected when
# enabled, model selectors whenever they name a model.
_UNSUPPORTED_BOOLEAN_OPTIONS = (
    "UVB-fluctuations",
    "HeII-reionization",
    "radiation effects",
    "relativistic correction",
    "standard asymmetry",
    "UVB-shotnoise",
    "desi-instrumental-systematics",
    "old_fftlog",
)
_UNSUPPORTED_MODEL_OPTIONS = (
    "small scale nl",
    "model-hcd",
    "fullshape smoothing",
    "velocity dispersion",
    "mock-bin-size",
    "single_multipole",
)

# Oldest eftkernels version with the options used here (include_continuous_bgamma3)
MINIMUM_EFTKERNELS_VERSION = (0, 5, 1)

# Tolerance of the check that a discrete tracer has bias_eta = 1 (halo relations)
_DISCRETE_BIAS_ETA_RTOL = 1e-10


def uses_eft_power_spectrum(config):
    """Return whether a correlation's ``[model]`` section selects the EFT model.

    Parameters
    ----------
    config : configparser.SectionProxy
        ``[model]`` section of the correlation config.

    Returns
    -------
    bool
        True for ``power-spectrum = eft1loop``, False for the default ``standard``
        (Kaiser x Arinyo/McDonald and the existing contaminant models).

    Raises
    ------
    ValueError
        If ``power-spectrum`` names an unknown model.
    """
    model_name = config.get("power-spectrum", "standard").strip().lower()
    if model_name not in POWER_SPECTRUM_MODELS:
        raise ValueError(
            f"Unknown power-spectrum model '{model_name}'. Choose one of {POWER_SPECTRUM_MODELS}."
        )
    return model_name == "eft1loop"


def check_eft_model_options(config):
    """Reject ``[model]`` options that cannot be combined with the EFT model in Phase 2.

    Parameters
    ----------
    config : configparser.SectionProxy
        ``[model]`` section of the correlation config.

    Raises
    ------
    NotImplementedError
        If a contaminant, a nonlinear correction of the standard model or an option
        of the legacy transform is enabled.
    """
    enabled = []
    for option in _UNSUPPORTED_BOOLEAN_OPTIONS:
        if option in config and config.getboolean(option):
            enabled.append(option)
    for option in _UNSUPPORTED_MODEL_OPTIONS:
        if option in config and config.get(option).strip().lower() not in ("", "none", "-1"):
            enabled.append(option)

    if enabled:
        raise NotImplementedError(
            "The following [model] options are not implemented with "
            f"'power-spectrum = eft1loop' (Phase 2): {', '.join(enabled)}."
        )


def fftlog_settings(name):
    """FFTLog settings of the eftkernels one-loop integrals selected by ``eft-fftlog``.

    Parameters
    ----------
    name : {'default', 'legacy'}
        ``default``: the validated settings of eftkernels >= 0.5 (``DEFAULT_FFTLOG``);
        ``legacy``: the settings of earlier versions (``LEGACY_FFTLOG``), to reproduce
        results of code versions <= v1.2.

    Returns
    -------
    eftkernels.FFTLogSettings
        The selected settings.

    Raises
    ------
    ValueError
        If ``name`` is not one of the two options.
    """
    from eftkernels import DEFAULT_FFTLOG, LEGACY_FFTLOG

    settings = {"default": DEFAULT_FFTLOG, "legacy": LEGACY_FFTLOG}
    if name not in settings:
        raise ValueError(f"eft-fftlog must be 'default' or 'legacy', got {name!r}.")
    return settings[name]


def half_power_regulator(k_grid, k_half, power):
    """High-k regulator of the EFT power spectrum, parametrized by its half-power wavenumber.

    R(k) = exp[-ln 2 (k / k_1/2)^n], so that R(k_1/2) = 1/2 for any power n; larger n gives
    a sharper cut at the same k_1/2. It equals the standard model's
    exp(-s^2 k^n / 2) for k_1/2 = (2 ln 2 / s^2)^(1/n).

    Parameters
    ----------
    k_grid : array_like
        Wavenumbers in h/Mpc.
    k_half : float
        Half-power wavenumber k_1/2 in h/Mpc (> 0).
    power : float
        Power n of k in the exponent (> 0).

    Returns
    -------
    ndarray
        Dimensionless regulator, same shape as ``k_grid``.
    """
    scaled_wavenumber = np.asarray(k_grid, dtype=float) / k_half
    return np.exp(-np.log(2.0) * scaled_wavenumber**power)


def gauss_legendre_mu_nodes(num_mu):
    """Gauss-Legendre nodes and weights on 0 <= mu <= 1.

    For a spectrum even in mu, the multipoles are
    P_ell(k) = (2 ell + 1) sum_i w_i L_ell(mu_i) P(k, mu_i), exact for polynomials in
    mu^2 of degree <= 2 num_mu - 1 in mu (after the L_ell factor).

    Parameters
    ----------
    num_mu : int
        Number of nodes on [0, 1].

    Returns
    -------
    mu_nodes : 1D Array
        Strictly increasing nodes in (0, 1), shape (num_mu,).
    mu_weights : 1D Array
        Weights summing to 1, shape (num_mu,).
    """
    if num_mu < 1:
        raise ValueError(f"eft-num-mu must be a positive integer, got {num_mu}.")
    nodes, weights = np.polynomial.legendre.leggauss(num_mu)
    return 0.5 * (nodes + 1.0), 0.5 * weights


class EFTPowerSpectrum:
    """One-loop EFT P(k, mu) stack of one correlation, with Vega's multiplicative factors.

    Holds one ``eftkernels.EFTModel`` for the tracer pair, evaluated on Gauss-Legendre
    mu_k nodes and on the Hankel k grid. :meth:`compute` returns the stack
    ``[core, T_1, ..., T_N]`` of shape (n_stack, n_mu, n_k) multiplied by the
    window W(k, mu) = G(k, mu) exp[-ln 2 (k / k_1/2)^n] 1[k_min_fft <= k <= k_max].

    The linear cosmology (P_lin, P_nw, f_fid, r_d at z_eff) is installed explicitly
    with :meth:`prepare_linear_cosmology` before the first evaluation, and can be
    replaced at any time with the same method. Inside Vega it is installed from the
    fiducial :class:`vega.linear_cosmology.LinearCosmology` with
    :meth:`set_linear_cosmology`, called by ``Model.set_linear_cosmology``.
    """

    def __init__(
        self,
        config,
        tracer1,
        tracer2,
        k_grid,
        dataset_name=None,
        rmu_binning=False,
        z_eff=None,
    ):
        """Read the EFT options and build the eftkernels model (no cosmology yet).

        Parameters
        ----------
        config : configparser.SectionProxy
            ``[model]`` section of the correlation config. Must contain
            ``eft-regulator-k-half`` and ``eft-regulator-power``, and, with model binning,
            ``bin_size_rp`` and ``bin_size_rt`` (set by ``Model`` from the data), in Mpc/h.
        tracer1, tracer2 : dict
            Tracer configs with ``'name'`` and ``'type'`` (``'continuous'`` or
            ``'discrete'``).
        k_grid : 1D Array
            Output (Hankel) wavenumbers in h/Mpc, strictly increasing in log k, shape
            (n_k,); in Vega the fiducial k grid.
        dataset_name : str, optional
            Name of the correlation, used for the bin-size parameter names
            ``par binsize <name>`` and ``per binsize <name>``. Default is None.
        rmu_binning : bool, optional
            Whether the data are binned in (r, mu). Default is False.
        z_eff : float, optional
            Effective redshift of the correlation, at which the spectrum is evaluated
            (redshift of the linear inputs installed by :meth:`set_linear_cosmology`).
            Default is None; it is required only by :meth:`set_linear_cosmology`.

        Raises
        ------
        NotImplementedError
            For (r, mu) binning or options not implemented with the EFT model.
        ValueError
            If the regulator is not set, or an option is invalid.
        ImportError
            If eftkernels is not installed.
        """
        try:
            import eftkernels
            from eftkernels import EFTModel
        except ImportError as exc:
            raise ImportError("The eft1loop power spectrum requires eftkernels.") from exc

        installed_version = tuple(int(part) for part in eftkernels.__version__.split(".")[:3])
        if installed_version < MINIMUM_EFTKERNELS_VERSION:
            required = ".".join(str(part) for part in MINIMUM_EFTKERNELS_VERSION)
            raise ImportError(
                f"The eft1loop power spectrum requires eftkernels >= {required}, "
                f"found {eftkernels.__version__}."
            )

        if rmu_binning:
            raise NotImplementedError(
                "The EFT model supports only (r_par, r_perp) binned data in Phase 2."
            )
        check_eft_model_options(config)

        self._config = config
        self._name = dataset_name
        self.z_eff = None if z_eff is None else float(z_eff)
        self.tracer1 = {"name": tracer1["name"], "type": tracer1["type"]}
        self.tracer2 = {"name": tracer2["name"], "type": tracer2["type"]}
        self.k_grid = np.asarray(k_grid, dtype=float)

        # Angular quadrature and maximum multipole of the transform
        self.num_mu = config.getint("eft-num-mu", 12)
        self.mu_nodes, self.mu_weights = gauss_legendre_mu_nodes(self.num_mu)
        self.muk_grid = self.mu_nodes[:, None]
        self.ell_max = config.getint("ell_max", 8)
        if self.ell_max < 0 or self.ell_max % 2:
            raise ValueError(f"ell_max must be a non-negative even integer, got {self.ell_max}.")

        # High-k regulator, required explicitly for the EFT model and parametrized by
        # its half-power wavenumber (the standard model's s is a length only for n = 2)
        if "pk-damping-scale" in config or "pk-damping-power" in config:
            raise ValueError(
                "The eft1loop model is regulated with 'eft-regulator-k-half' (h/Mpc) and "
                "'eft-regulator-power', not 'pk-damping-scale'/'pk-damping-power'. The "
                "equivalent half-power wavenumber is k_1/2 = (2 ln 2 / s^2)^(1/n)."
            )
        if "eft-regulator-k-half" not in config or "eft-regulator-power" not in config:
            raise ValueError(
                "The eft1loop model requires an explicit high-k regulator: set "
                "'eft-regulator-k-half' (h/Mpc) and 'eft-regulator-power' in [model]."
            )
        self.regulator_k_half = config.getfloat("eft-regulator-k-half")
        self.regulator_power = config.getfloat("eft-regulator-power")
        if not np.isfinite(self.regulator_k_half) or self.regulator_k_half <= 0:
            raise ValueError("eft-regulator-k-half must be finite and positive.")
        if not np.isfinite(self.regulator_power) or self.regulator_power <= 0:
            raise ValueError("eft-regulator-power must be finite and positive.")

        self.k_max_cut = config.getfloat("eft-k-max", 100.0)

        # Binning window G(k) in k_par and k_perp
        self.use_Gk = config.getboolean("model binning", True)
        self._bin_size_rp = config.getfloat("bin_size_rp", None)
        self._bin_size_rt = config.getfloat("bin_size_rt", None)
        if self.use_Gk and (self._bin_size_rp is None or self._bin_size_rt is None):
            raise ValueError("Model binning needs bin_size_rp and bin_size_rt in [model].")
        self.k_par_grid = self.k_grid * self.muk_grid
        self.k_trans_grid = self.k_grid * np.sqrt(1 - self.muk_grid**2)

        self._check_tracers()

        # bGamma3 of the continuous tracers is exactly degenerate with the other forest
        # cubic biases (module docstring): by default it is fixed to zero, and eftkernels
        # drops its template (include_continuous_bgamma3 = False)
        self.include_continuous_bgamma3 = config.getboolean("eft-lya-bgamma3", False)
        self.excluded_coefficients = ()
        if not self.include_continuous_bgamma3:
            continuous_names = dict.fromkeys(
                tracer["name"]
                for tracer in (self.tracer1, self.tracer2)
                if tracer["type"] == "continuous"
            )
            self.excluded_coefficients = tuple(f"bGamma3_{name}" for name in continuous_names)

        # cx is c'_x = c_x (f / f_fid)^4 by default (module docstring): its value and its
        # template are rescaled by (f_fid / f)^4 at every evaluation
        self.cx_fiducial_growth = config.getboolean("eft-cx-fiducial-growth", True)

        self.eft_model = EFTModel(
            self.tracer1,
            self.tracer2,
            mu=self.mu_nodes,
            k_nl=config.getfloat("eft-k-nl", 3.0),
            kaiser_only=config.getboolean("eft-kaiser-only", False),
            tree_only=config.getboolean("eft-tree-only", False),
            no_ir_resummation=config.getboolean("eft-no-ir-resummation", False),
            add_stochastic_terms=config.getboolean("eft-stochastic-terms", False),
            add_cs6_term=config.getboolean("eft-cs6-term", False),
            include_continuous_bgamma3=self.include_continuous_bgamma3,
            nmax=config.getint("eft-nmax", 512),
            fftlog=fftlog_settings(config.get("eft-fftlog", "default")),
        )
        self.eft_model.set_output_grid(self.k_grid, mu=self.mu_nodes)

        # eftkernels dictionary keys of both tracers (Vega uses the same names) and cx
        from eftkernels.parameters import prepare_tracer_parser

        keys = []
        for tracer in (self.tracer1, self.tracer2):
            keys += prepare_tracer_parser(tracer["name"], tracer["type"]).keys
        if self.tracer1["type"] != self.tracer2["type"]:
            keys.append("cx")
        self._eft_keys = tuple(dict.fromkeys(keys))

        # Filled by prepare_linear_cosmology (and set_linear_cosmology)
        self.fiducial_growth_rate = None
        self._ready = False
        self._workspace = None
        self.template_names = None  # dict: component -> tuple of template names
        self._window = None
        self._window_bin_sizes = None
        self._stack_buffers = {}

    def _check_tracers(self):
        """Check the tracer types supported by the EFT backend.

        Raises
        ------
        ValueError
            If a tracer type is neither continuous nor discrete.
        """
        for tracer in (self.tracer1, self.tracer2):
            if tracer["type"] not in ("continuous", "discrete"):
                raise ValueError(f"Unknown tracer type {tracer['type']} for {tracer['name']}.")

    def set_linear_cosmology(self, linear_cosmology):
        """Install the fiducial linear cosmology of a Vega run at the effective redshift.

        The linear inputs at z_eff are taken from ``linear_cosmology.at_redshift(z_eff)``:
        P_lin and P_nw rescaled with Vega's growth factor, the fiducial growth rate
        anchored to the template, f_fid(z_eff) = f_fid(z_fid) f_V(z_eff) / f_V(z_fid)
        (equal to the template f when z_eff = z_fid), and r_d. They are passed to
        :meth:`prepare_linear_cosmology`, which rebuilds the eftkernels loop templates,
        growth decomposition and IR displacements. Called at the construction of the
        model and by ``VegaInterface.set_linear_cosmology`` (through
        ``Model.set_linear_cosmology``), the single entry point of the linear cosmology.

        Parameters
        ----------
        linear_cosmology : vega.linear_cosmology.LinearCosmology
            Fiducial linear cosmology. It must carry the fiducial growth rate and the
            sound horizon (template keywords ``F_ZREF`` and ``RDRAG``, or the
            ``[fiducial]`` options ``growth-rate`` and ``rd-mpc-h``).

        Raises
        ------
        ValueError
            If ``z_eff`` was not given at construction, or if the fiducial growth rate or
            the sound horizon is unknown.
        """
        if self.z_eff is None:
            raise ValueError("EFTPowerSpectrum.set_linear_cosmology needs z_eff (constructor).")
        if linear_cosmology.growth_rate is None:
            raise ValueError(
                "The eft1loop model needs the fiducial growth rate of the template: add F_ZREF "
                "to the template header or set 'growth-rate' (f at the template redshift) in "
                "[fiducial]."
            )
        if linear_cosmology.rd_mpc_h is None:
            raise ValueError(
                "The eft1loop model needs the sound horizon of the template: add RDRAG (and "
                "H0) to the template header or set 'rd-mpc-h' (in Mpc/h) in [fiducial]."
            )

        linear_power = linear_cosmology.at_redshift(self.z_eff)
        self.prepare_linear_cosmology(
            linear_power.k,
            linear_power.pk_linear,
            linear_power.pk_no_wiggle,
            linear_power.growth_rate,
            linear_power.rd_mpc_h,
        )

    def prepare_linear_cosmology(self, k, pk_linear, pk_no_wiggle, growth_rate, rd_mpc_h):
        """Install the linear cosmology at z_eff: loop templates and IR displacements.

        This is the only entry point of the linear cosmology into the backend; it can be
        called again to replace it (nothing is frozen at the first evaluation). It
        also fixes the window (G(k), regulator and cut) and the template names.

        Parameters
        ----------
        k : 1D Array
            Wavenumbers in h/Mpc, strictly increasing, shape (n_input,). With the
            default FFTLog settings (1e-5 to 1e3 h/Mpc) a power-law continuation
            covers the range outside the input, which must then be a power law in
            its outermost decades; the legacy settings need 5e-5 to 100 h/Mpc.
        pk_linear : 1D Array
            Positive linear power spectrum at z_eff, in (Mpc/h)^3, shape (n_input,).
        pk_no_wiggle : 1D Array
            Positive no-wiggle (smooth) linear power spectrum at z_eff, in (Mpc/h)^3,
            shape (n_input,).
        growth_rate : float
            Fiducial logarithmic growth rate f_fid at z_eff. The sampled f is passed at
            every evaluation (``growth_rate`` parameter).
        rd_mpc_h : float
            Sound horizon at the drag epoch in Mpc/h (BAO scale of the IR resummation).

        Raises
        ------
        ValueError
            If the inputs violate the eftkernels requirements (range, positivity), or
            if ``eft-k-max`` exceeds the upper end of the FFTLog grid.
        """
        self.eft_model.update_fiducial(k, pk_linear, pk_no_wiggle, growth_rate, rd_mpc_h)
        self.fiducial_growth_rate = float(growth_rate)
        if self._workspace is None:
            self._workspace = self.eft_model.workspace()

        # The output is zero outside the FFTLog grid, where eftkernels extrapolates
        k_fft = self.eft_model.kfft
        if self.k_max_cut > k_fft[-1] * (1 + 1e-10):
            raise ValueError(
                f"eft-k-max = {self.k_max_cut} h/Mpc exceeds the FFTLog k_max = {k_fft[-1]:.6g}."
            )
        self._k_cut_mask = (self.k_grid >= k_fft[0] * (1 - 1e-10)) & (self.k_grid <= self.k_max_cut)
        self._regulator = half_power_regulator(
            self.k_grid, self.regulator_k_half, self.regulator_power
        )
        self._window = None

        # Template names depend on the component (the wiggle part has no stochastic
        # templates) but not on the coefficient values. Excluded coefficients (bGamma3 of
        # the continuous tracers by default) have no template in eftkernels.
        self.template_names = {}
        for component in ("full", "smooth", "wiggle"):
            spectrum = self.eft_model.compute(
                {}, component, analytic_marginalization=True, workspace=self._workspace
            )
            self.template_names[component] = tuple(spectrum.template_names)
        self._stack_buffers = {}
        self._ready = True

    def num_templates(self, component="full"):
        """Number of additive templates of the marginalized stack of one component.

        Parameters
        ----------
        component : {'full', 'smooth', 'wiggle'}, optional
            Spectrum component. Default is 'full'.

        Returns
        -------
        int
            Number of templates N (the stack has N + 1 members).
        """
        return len(self.stack_names(component, templates=True)) - 1

    def stack_names(self, component="full", templates=False):
        """Names of the members of the stack returned by :meth:`compute`.

        Parameters
        ----------
        component : {'full', 'smooth', 'wiggle'}, optional
            Spectrum component. Default is 'full'.
        templates : bool, optional
            Whether the stack includes the additive templates. Default is False.

        Returns
        -------
        tuple of str
            ``('core',)`` followed by ``template_names[component]`` when ``templates``
            is True. The wiggle templates are a subset of the smooth ones (no
            stochastic terms); the smooth and full ones coincide.
        """
        if not templates:
            return ("core",)
        if self.template_names is None:
            raise RuntimeError("Call prepare_linear_cosmology first.")
        return ("core",) + self.template_names[component]

    @property
    def coefficient_names(self):
        """Names of all EFT coefficients of the tracer pair, linear or not.

        Returns
        -------
        tuple of str
            eftkernels dictionary keys with the tracer suffix (``bias_LYA``, ``b2_LYA``,
            ``cs2_QSO``, ...) and ``cx`` for a cross-correlation of a continuous and a
            discrete tracer.
        """
        return self._eft_keys

    def linear_coefficient_names(self):
        """Coefficients that enter the spectrum linearly, through one additive template.

        These are the coefficients of the full-spectrum stack of :meth:`compute` (the
        smooth stack has the same ones), i.e. the forest cubic biases, ``bGamma3``,
        counterterms, ``cx`` and, when enabled, the stochastic terms and ``cs6``, minus the
        excluded coefficients. All other EFT coefficients (``bias``, ``bias_eta``, ``b2``,
        ``bG2``, ...) enter non-linearly through the loops.

        Returns
        -------
        tuple of str
            Coefficient names in stack order.
        """
        return self.stack_names("full", templates=True)[1:]

    def compute_Gk(self, params=None):
        """Binning window G(k, mu) on the EFT (mu_k, k) nodes.

        Same form as ``PowerSpectrum.compute_Gk``: sinc(k_par Delta r_par / 2)
        sinc(k_perp Delta r_perp / 2), with the bin sizes from the config or from the
        parameters ``par binsize <name>`` and ``per binsize <name>``.

        Parameters
        ----------
        params : dict, optional
            Computation parameters. Default is None (config bin sizes).

        Returns
        -------
        ND Array or float
            G(k, mu), shape (n_mu, n_k), or 1.0 if both bin sizes are zero.
        """
        params = {} if params is None else params
        bin_size_rp = params.get(f"par binsize {self._name}", self._bin_size_rp)
        bin_size_rt = params.get(f"per binsize {self._name}", self._bin_size_rt)

        Gk = 1.0
        if bin_size_rp != 0:
            Gk = Gk * utils.sinc(self.k_par_grid * bin_size_rp / 2)
        if bin_size_rt != 0:
            Gk = Gk * utils.sinc(self.k_trans_grid * bin_size_rt / 2)
        return Gk

    def compute_window(self, params=None):
        """Multiplicative window W(k, mu) applied to every member of the stack.

        W = G(k, mu) x exp[-ln 2 (k / k_1/2)^n] x 1[k_min_fft <= k <= k_max], with G = 1 without
        model binning. Cached and recomputed only when the bin sizes change.

        Parameters
        ----------
        params : dict, optional
            Computation parameters (bin-size parameters). Default is None.

        Returns
        -------
        2D Array
            Window of shape (n_mu, n_k).
        """
        if not self._ready:
            raise RuntimeError("Call prepare_linear_cosmology first.")

        params = {} if params is None else params
        bin_sizes = (
            params.get(f"par binsize {self._name}", self._bin_size_rp),
            params.get(f"per binsize {self._name}", self._bin_size_rt),
        )
        if self._window is not None and bin_sizes == self._window_bin_sizes:
            return self._window

        radial_factor = np.where(self._k_cut_mask, self._regulator, 0.0)
        window = np.broadcast_to(radial_factor, (self.num_mu, self.k_grid.size)).copy()
        if self.use_Gk:
            window *= self.compute_Gk(params)

        self._window, self._window_bin_sizes = window, bin_sizes
        return window

    @staticmethod
    def _linear_bias_and_eta(params, tracer, growth_rate):
        """Density bias and eta bias of one tracer from Vega's parameters.

        Two of (bias, bias_eta, beta) must be given; with all three, bias and beta are
        used (``utils._tracer_bias_beta``), with bias_eta = beta bias / f. A discrete
        tracer follows the halo relations, bias_eta = 1 in Vega's convention (beta = f /
        bias), which eftkernels imposes internally.

        Parameters
        ----------
        params : dict
            Computation parameters.
        tracer : dict
            Tracer config with ``'name'`` and ``'type'``.
        growth_rate : float
            Sampled logarithmic growth rate f.

        Returns
        -------
        bias : float
            Linear density bias.
        bias_eta : float
            Velocity-gradient bias in Vega's (external) sign convention.

        Raises
        ------
        ValueError
            If fewer than two of the three parameters are given, or a discrete tracer
            has bias_eta != 1 (given or implied by bias and beta).
        """
        name = tracer["name"]
        given = {
            key: params[f"{key}_{name}"]
            for key in ("bias", "bias_eta", "beta")
            if params.get(f"{key}_{name}") is not None
        }
        if len(given) < 2:
            raise ValueError(
                f"Tracer {name}: give two of (bias, bias_eta, beta), got {sorted(given)}."
            )

        if "bias" in given and "beta" in given:
            bias, beta = given["bias"], given["beta"]
            bias_eta = beta * bias / growth_rate
        elif "bias" in given:
            bias, bias_eta = given["bias"], given["bias_eta"]
        else:
            bias_eta, beta = given["bias_eta"], given["beta"]
            bias = bias_eta * growth_rate / beta

        if tracer["type"] == "discrete":
            if "bias_eta" in given and given["bias_eta"] != 1:
                raise ValueError(
                    f"The EFT model treats {name} as a discrete (halo) tracer with "
                    f"bias_eta_{name} = 1; got bias_eta_{name} = {given['bias_eta']}."
                )
            if not np.isclose(bias_eta, 1.0, rtol=_DISCRETE_BIAS_ETA_RTOL, atol=0):
                raise ValueError(
                    f"beta_{name} = {given.get('beta')} with bias_{name} = {bias} and "
                    f"growth_rate = {growth_rate} implies bias_eta_{name} = {bias_eta} != 1. "
                    f"The EFT model requires beta_{name} = growth_rate / bias_{name}; "
                    f"remove beta_{name} or set bias_eta_{name} = 1."
                )

        return bias, bias_eta

    def map_parameters(self, params):
        """Map Vega parameters to the eftkernels coefficients, growth rate and amplitude.

        Parameters
        ----------
        params : dict
            Computation parameters. Required: ``growth_rate`` (sampled f) and two of
            ``bias_<T>``, ``bias_eta_<T>``, ``beta_<T>`` per tracer. Optional: EFT
            coefficients with the eftkernels keys (``b2_LYA``, ``bG2_LYA``, ``cs2_LYA``,
            ``Pshot_QSO``, ..., ``cx``; absent ones are zero) and ``sigma8_ratio``
            = sigma8 / sigma8_fid (default 1).

        Returns
        -------
        eft_params : dict
            eftkernels coefficient dictionary (external sign convention of bias_eta).
        growth_rate : float
            Sampled f.
        amplitude : float
            Ratio of linear power amplitudes A = sigma8_ratio^2.

        Raises
        ------
        ValueError
            If ``growth_rate`` is missing, ``sigma8_ratio`` is not positive, or the
            linear biases are under-specified or inconsistent (see
            :meth:`_linear_bias_and_eta`).
        """
        if params.get("growth_rate") is None:
            raise ValueError("The eft1loop model needs the growth_rate parameter.")
        growth_rate = float(params["growth_rate"])

        sigma8_ratio = float(params.get("sigma8_ratio", 1.0))
        if not np.isfinite(sigma8_ratio) or sigma8_ratio <= 0:
            raise ValueError(f"sigma8_ratio must be finite and positive, got {sigma8_ratio}.")
        amplitude = sigma8_ratio**2

        eft_params = {key: params[key] for key in self._eft_keys if key in params}

        # Excluded coefficients stay at zero (eftkernels also refuses non-zero values; the
        # check here gives the Vega option in the message)
        for name in self.excluded_coefficients:
            value = eft_params.pop(name, 0.0)
            if value != 0:
                raise ValueError(
                    f"{name} = {value}, but bGamma3 of the continuous tracers is fixed to zero "
                    "(exact identity of the forest cubic-bias templates). Set it to zero, "
                    "remove it, or set 'eft-lya-bgamma3 = True' in [model]."
                )

        for tracer in (self.tracer1, self.tracer2):
            bias, bias_eta = self._linear_bias_and_eta(params, tracer, growth_rate)
            eft_params[f"bias_{tracer['name']}"] = bias
            eft_params[f"bias_eta_{tracer['name']}"] = bias_eta

        # The Vega parameter is c'_x = c_x (f / f_fid)^4; eftkernels takes c_x
        if "cx" in eft_params:
            eft_params["cx"] = eft_params["cx"] * self.cx_growth_factor(growth_rate)

        return eft_params, growth_rate, amplitude

    def cx_growth_factor(self, growth_rate):
        """Factor converting the Vega parameter ``cx`` to the eftkernels coefficient c_x.

        Parameters
        ----------
        growth_rate : float
            Sampled growth rate f.

        Returns
        -------
        float
            (f_fid / f)^4 with ``eft-cx-fiducial-growth = True`` (the parameter is
            c'_x = c_x (f / f_fid)^4, f_fid the fiducial f at z_eff), 1 otherwise.
        """
        if not self.cx_fiducial_growth:
            return 1.0
        return (self.fiducial_growth_rate / growth_rate) ** 4

    def _stack_buffer(self, component, templates):
        """Return the preallocated stack buffer of one component.

        Parameters
        ----------
        component : str
            'full', 'smooth' or 'wiggle'.
        templates : bool
            Whether the buffer holds the templates.

        Returns
        -------
        3D Array
            Buffer of shape (n_stack, n_mu, n_k).
        """
        key = (component, templates)
        if key not in self._stack_buffers:
            n_stack = len(self.stack_names(component, templates))
            self._stack_buffers[key] = np.empty((n_stack, self.num_mu, self.k_grid.size))
        return self._stack_buffers[key]

    def compute(self, params, component="full", templates=False):
        """Compute the windowed EFT P(k, mu) stack of one component.

        Parameters
        ----------
        params : dict
            Computation parameters (see :meth:`map_parameters`).
        component : {'full', 'smooth', 'wiggle'}, optional
            Spectrum component: the full spectrum, or the no-wiggle and wiggle parts
            for separate peak/smooth scale parameters. Default is 'full'.
        templates : bool, optional
            If False (default), the stack has one member: the complete spectrum with
            all coefficients from ``params``. If True, member 0 is the core (additive
            coefficients set to zero) and members 1..N the additive templates, in the
            order of ``template_names[component]``, so that P = core + sum_i c_i T_i.

        Returns
        -------
        3D Array
            W(k, mu) P(k, mu) stack, shape (n_stack, n_mu, n_k), in (Mpc/h)^3 (templates
            per unit coefficient). The array is an internal buffer per (component,
            templates) pair, overwritten at the next call with the same pair; copy it to
            keep it.
        """
        if not self._ready:
            raise RuntimeError("Call prepare_linear_cosmology before compute.")

        eft_params, growth_rate, amplitude = self.map_parameters(params)
        window = self.compute_window(params)
        stack = self._stack_buffer(component, templates)

        # The core (or the full spectrum) is written directly into member 0
        spectrum = self.eft_model.compute(
            eft_params,
            component,
            analytic_marginalization=templates,
            out=stack[0],
            workspace=self._workspace,
            growth_rate=growth_rate,
            amplitude=amplitude,
        )
        if templates:
            stack[1:] = spectrum.templates

            # The cx template is the response to c'_x when cx = c'_x (module docstring)
            names = self.template_names[component]
            if self.cx_fiducial_growth and "cx" in names:
                stack[1 + names.index("cx")] *= self.cx_growth_factor(growth_rate)

        # G(k), regulator and the FFTLog-range cut act identically on every member
        np.multiply(stack, window, out=stack)
        return stack
