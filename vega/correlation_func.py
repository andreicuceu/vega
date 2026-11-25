import numpy as np
from astropy.table import Table
from scipy.interpolate import interp1d
from scipy.special import expn

from . import redshift_weights, utils


class CorrelationFunction:
    """Correlation function computation and handling.

    # ! Slow operations should be kept in init as that is only called once

    # ! Compute is called many times and should be fast

    Extensions should have their separate method of the form
    'compute_extension' that can be called from outside
    """

    def __init__(
        self,
        config,
        fiducial,
        coordinates,
        scale_params,
        tracer1,
        tracer2,
        cosmo=None,
        metal_corr=False,
        full_config=None,
        use_catalog_bias_evolution=False,
    ):
        """

        Parameters
        ----------
        config : ConfigParser
            model section of config file
        fiducial : dict
            fiducial config
        coordinates : Coordinates
            Vega coordinates object
        scale_params : ScaleParameters
            ScaleParameters object
        tracer1 : dict
            Config of tracer 1
        tracer2 : dict
            Config of tracer 2
        cosmo : picca.Cosmo, optional
            Cosmology object for bias evolution, by default None
        metal_corr : bool, optional
            Whether this is a metal correlation, by default False
        full_config : ConfigParser, optional
            Full component config (for metal-matrix weight options)
        use_catalog_bias_evolution : bool, optional
            If True, average bias evolution over tracer weight catalogs
        """
        self._config = config
        self._full_config = full_config
        self._r = coordinates.r_grid
        self._mu = coordinates.mu_grid
        self._z = coordinates.z_grid
        self._multipole = config.getint("single_multipole", -1)
        self._tracer1 = tracer1
        self._tracer2 = tracer2
        self._is_auto = (self._tracer1["type"] == "continuous") and (
            self._tracer2["type"] == "continuous"
        )
        self._corr_name = f"{tracer1['name']}x{tracer2['name']}"
        self._z_eff = fiducial["z_eff"]
        self._scale_params = scale_params
        self._metal_corr = metal_corr
        self._use_new_bias_evol = config.getboolean("new-bias-evolution", False)
        self._use_catalog_bias_evol = bool(use_catalog_bias_evolution) and not metal_corr
        self._rescale_coords_systematics = config.getboolean("rescale-coords-systematics", False)
        self._fiducial = fiducial

        # Catalog bias evolution state (filled in init_bias_evol when enabled)
        self._catalog_weights = None  # {1: (z, w, z_eff), 2: (z, w, z_eff)}
        self.z_eff_LYA = None
        self.z_eff_QSO = None

        # Template-data scalings
        self._ap_dt = 1
        self._at_dt = 1

        # Initialize the bias evolution
        self.init_bias_evol(tracer1["type"], tracer2["type"], cosmo)

        # Check if we need delta rp (Only for the cross)
        self._delta_rp_name = None
        if tracer1["type"] == "discrete" and tracer2["type"] != "discrete":
            self._delta_rp_name = "drp_" + tracer1["name"]
        elif tracer2["type"] == "discrete" and tracer1["type"] != "discrete":
            self._delta_rp_name = "drp_" + tracer2["name"]

        # Precompute growth
        self._z_fid = fiducial["z_fiducial"]
        self._Omega_m = fiducial.get("Omega_m", None)
        self._Omega_de = fiducial.get("Omega_de", None)
        if config.getboolean("old_growth_func", False):
            raise ValueError(
                "The option 'old_growth_func' has been removed. The growth factor is now always "
                "computed with utils.growth_function (or the Einstein-de Sitter solution if the "
                "fiducial has no Omega_de). Remove 'old_growth_func' from the config."
            )
        self.xi_growth = self.compute_growth(self._z, self._z_fid, self._Omega_m, self._Omega_de)

        # Check for QSO radiation modeling and check if it is QSOxLYA. The quasar tracer can be any
        # discrete tracer whose name starts with "QSO" (e.g. QSOF for a quasar sub-sample fitted
        # jointly with QSO). Its amplitude is the parameter radiation-strength-name (default
        # qso_rad_strength) times the fixed radiation-strength-scale (default 1), so that
        # sub-samples can have separate amplitudes or amplitudes tied with a fixed ratio.
        self.radiation_flag = False
        self.radiation_strength_name = self._config.get(
            "radiation-strength-name", "qso_rad_strength"
        )
        self.radiation_strength_scale = self._config.getfloat("radiation-strength-scale", 1.0)
        if "radiation effects" in self._config:
            self.radiation_flag = self._config.getboolean("radiation effects")
            if self.radiation_flag and not self._is_lya_qso_cross():
                raise ValueError(
                    "You asked for QSO radiation effects, but it"
                    " can only be applied to the cross (QSOxLya)"
                )

        # Check for relativistic effects and standard asymmetry
        self.relativistic_flag = False
        if "relativistic correction" in self._config:
            self.relativistic_flag = self._config.getboolean("relativistic correction")

        self.asymmetry_flag = False
        if "standard asymmetry" in self._config:
            self.asymmetry_flag = self._config.getboolean("standard asymmetry")
        if self.relativistic_flag or self.asymmetry_flag:
            types = [self._tracer1["type"], self._tracer2["type"]]
            if ("continuous" not in types) or (types[0] == types[1]):
                raise ValueError(
                    "You asked for relativistic effects or standard asymmetry,"
                    " but they only work for the cross"
                )

        # Asymmetric redshift errors of the discrete tracer (cross-correlations only)
        self.zerr_asymmetry = self._config.get("redshift-error asymmetry", None)
        self._zerr_tracer = None
        if self.zerr_asymmetry is not None:
            self._init_zerr_asymmetry()

        self.uv_shotnoise_flag = False
        self._uv_shotnoise_tau = None
        self._uv_shotnoise_A = None
        if "UVB-shotnoise" in self._config:
            self.uv_shotnoise_flag = self._config.getboolean("UVB-shotnoise")
            self._uv_shotnoise_tau, self._uv_shotnoise_A = self.compute_shotnoise_A()

        # Place holder for interpolation function for DESI intrumental systematics
        self.desi_instrumental_systematics_interp = None

        # Rescaled (r, mu) of the last call to compute; the analytic marginalization uses
        # them to evaluate the QSO radiation template at the same parameters.
        self.rescaled_coordinates = None

        apply_data_template_correction = self._config.getboolean(
            "apply-data-template-correction", False
        )
        if apply_data_template_correction:
            if cosmo is not None:
                # Compute additional scaling for differences
                # between catalogue and template cosmology
                self._compute_data_template_correction(cosmo)
            else:
                print("Unable to check consistency of cosmology used to compute data")

    def compute(self, pk, pk_lin, PktoXi_obj, params, doppler_kernel=None):
        """Compute correlation function for input P(k).

        Parameters
        ----------
        pk : ND Array
            Input power spectrum
        pk_lin : 1D Array
            Linear isotropic power spectrum
        PktoXi_obj : vega.PktoXi
            An instance of the transform object used to turn Pk into Xi
        params : dict
            Computation parameters
        doppler_kernel : ND Array, optional
            Kernel K(k, mu_k) of the Doppler term on the (muk, k) grid
            (PowerSpectrum.compute_doppler_kernel), by default None (no kernel)

        Returns
        -------
        1D Array
            Output correlation function
        """
        # Compute the core
        xi, rescaled_r, rescaled_mu = self.compute_core(pk, PktoXi_obj, params)
        self.rescaled_coordinates = (rescaled_r, rescaled_mu)

        # Add bias evolution
        xi *= self.compute_bias_evol(params)

        # Add growth
        xi *= self.xi_growth

        # Add QSO radiation modeling for cross
        if self.radiation_flag and not params["peak"]:
            xi += self.compute_qso_radiation(params, rescaled_r, rescaled_mu)

        # Add relativistic effects
        if self.relativistic_flag:
            xi += self.compute_xi_relativistic(pk_lin, PktoXi_obj, params, doppler_kernel)

        # Add standard asymmetry
        if self.asymmetry_flag:
            xi += self.compute_xi_asymmetry(pk_lin, PktoXi_obj, params)

        # Add UV shotnoise
        if self.uv_shotnoise_flag:
            xi += self.compute_uv_shotnoise(params, rescaled_r, rescaled_mu)

        return xi

    def compute_core(self, pk, PktoXi_obj, params):
        """Compute the core of the correlation function.

        This does the Hankel transform of the input P(k),
        sums the necessary multipoles and rescales the coordinates

        Parameters
        ----------
        pk : ND Array
            Input power spectrum
        PktoXi_obj : vega.PktoXi
            An instance of the transform object used to turn Pk into Xi
        params : dict
            Computation parameters

        Returns
        -------
        1D Array
            Output correlation function
        """

        # Check for delta rp
        delta_rp = 0.0
        if self._delta_rp_name is not None:
            delta_rp = params.get(self._delta_rp_name, 0.0)

        # Get rescaled Xi coordinates
        ap, at = self._scale_params.get_ap_at(
            params, corr_name=self._corr_name, metal_corr=self._metal_corr
        )

        # Rescale coordinates
        rescaled_r, rescaled_mu = self._rescale_coords(
            self._r, self._mu, ap * self._ap_dt, at * self._at_dt, delta_rp
        )

        # Compute correlation function
        if self.zerr_asymmetry is None:
            xi = PktoXi_obj.compute(rescaled_r, rescaled_mu, pk, self._multipole)
        else:
            # Asymmetric redshift errors: the real part of the kernel ratio rescales the even part,
            # the imaginary part gives the odd multipoles. Both are evaluated at the same rescaled
            # coordinates, so drp and ap/at apply to them as to the rest of the core.
            k_par = PktoXi_obj.k_grid * PktoXi_obj.muk_grid
            even_ratio, odd_ratio = self.zerr_kernel_ratios(params, k_par)
            pk_even = pk if even_ratio is None else pk * even_ratio
            xi = PktoXi_obj.compute(rescaled_r, rescaled_mu, pk_even, self._multipole)
            xi += PktoXi_obj.compute_odd(rescaled_r, rescaled_mu, pk * odd_ratio)

        return xi, rescaled_r, rescaled_mu

    def _init_zerr_asymmetry(self):
        """Check the configuration of the asymmetric redshift-error kernel.

        Raises
        ------
        ValueError
            If the option is not one of 'skewness', 'asymmetric-lorentz' or 'exponential-tail', the
            correlation is not a continuous x discrete cross, a single multipole is requested, or
            (for the last two forms) the velocity dispersion is not Lorentzian.
        """
        valid_forms = ("skewness", "asymmetric-lorentz", "exponential-tail")
        if self.zerr_asymmetry not in valid_forms:
            raise ValueError(
                f"'redshift-error asymmetry' must be one of {valid_forms}, "
                f"got {self.zerr_asymmetry}"
            )
        types = [self._tracer1["type"], self._tracer2["type"]]
        if sorted(types) != ["continuous", "discrete"]:
            raise ValueError(
                "'redshift-error asymmetry' only applies to continuous x discrete crosses"
            )
        if self._multipole >= 0:
            raise ValueError("'redshift-error asymmetry' does not support 'single_multipole'")
        discrete = self._tracer1 if self._tracer1["type"] == "discrete" else self._tracer2
        self._zerr_tracer = discrete["name"]
        if self.zerr_asymmetry != "skewness":
            if "lorentz" not in self._config.get("velocity dispersion", ""):
                raise ValueError(
                    f"'redshift-error asymmetry = {self.zerr_asymmetry}' requires "
                    "'velocity dispersion = lorentz'"
                )

    def zerr_kernel_ratios(self, params, k_par):
        """Real and imaginary parts of the redshift-error kernel relative to the symmetric one.

        The positions of the discrete tracer are displaced along the line of sight by
        Delta = chi_obs - chi_true. The cross-correlation (r_par = chi_continuous - chi_discrete)
        becomes xi_obs(r_par) = < xi(r_par + Delta) >, i.e. the power spectrum is multiplied by the
        characteristic function q(k_par) = < exp(i k_par Delta) >. The mean of Delta is drp (applied
        as a coordinate shift), and the symmetric Lorentzian kernel K(k_par) = (1 + k_par^2
        sigma^2)^(-1/2) is already in the input power spectrum, so this function returns
        Re q / K and Im q / K for the mean-free q of each form. Positive asymmetry parameters
        mean a tail towards larger observed distance (redshift overestimated).

        Forms (parameters named <name>_<tracer>, e.g. zerr_kappa3_QSO):

        - 'skewness': leading third-cumulant term, q = K (1 - i kappa3 k_par^3 / 6), i.e.
          xi_obs = xi_sym + (kappa3 / 6) d^3 xi_sym / d r_par^3; zerr_kappa3 = <(Delta - drp)^3>
          [(Mpc/h)^3]. Valid while kappa3^(1/3) is small compared with the scales of xi.
        - 'asymmetric-lorentz': q = [(1 - i k_par l+)(1 + i k_par l-)]^(-1/2)
          exp(-i k_par (l+ - l-) / 2), with l+- = sigma (1 +- epsilon), the square root of the
          characteristic function of an asymmetric Laplace distribution (tails l+ towards
          Delta > 0, l- towards Delta < 0), which reduces to K for epsilon = 0;
          zerr_asymmetry = epsilon, |epsilon| < 1.
        - 'exponential-tail': q = K exp(-i k_par tau) / (1 - i k_par tau), the symmetric kernel
          convolved with a mean-free one-sided exponential of scale |tau| (towards Delta > 0 for
          tau > 0); zerr_tail = tau [Mpc/h].

        Parameters
        ----------
        params : dict
            Computation parameters
        k_par : ND Array
            k_parallel on the (muk, k) grid of the power spectrum [h/Mpc]

        Returns
        -------
        tuple
            (even_ratio, odd_ratio): Re q / K (None when it is 1) and Im q / K on the k_par grid
        """
        tracer = self._zerr_tracer
        if self.zerr_asymmetry == "skewness":
            kappa3 = params[f"zerr_kappa3_{tracer}"]
            return None, -kappa3 * k_par**3 / 6

        sigma = params[f"sigma_velo_disp_lorentz_{tracer}"]
        symmetric_kernel = 1.0 / np.sqrt(1 + (k_par * sigma) ** 2)
        if self.zerr_asymmetry == "asymmetric-lorentz":
            epsilon = params[f"zerr_asymmetry_{tracer}"]
            if not abs(epsilon) < 1:
                raise ValueError(f"zerr_asymmetry_{tracer} must satisfy |epsilon| < 1")
            scale_plus, scale_minus = sigma * (1 + epsilon), sigma * (1 - epsilon)
            # The real part of the product is >= 1, so the principal power is continuous
            kernel = ((1 - 1j * k_par * scale_plus) * (1 + 1j * k_par * scale_minus)) ** -0.5
            kernel *= np.exp(-1j * k_par * (scale_plus - scale_minus) / 2)
            return kernel.real / symmetric_kernel, kernel.imag / symmetric_kernel

        tau = params[f"zerr_tail_{tracer}"]
        tail_kernel = np.exp(-1j * k_par * tau) / (1 - 1j * k_par * tau)
        return tail_kernel.real, tail_kernel.imag

    def _compute_data_template_correction(self, cosmo):
        """Automatically compute a scale factor to correct between any difference
        between catalogue cosmology (normally picca) and template cosmology"""

        # Calculate shifts given the fiducial and catalogue cosmology
        self._at_dt = self._fiducial["DM"] / cosmo.get_dist_m(self._z_fid)
        self._ap_dt = self._fiducial["DH"] / cosmo.get_dist_hubble(self._z_fid)

        _lim = 0.01
        if abs(1 - self._ap_dt) > _lim or abs(1 - self._at_dt) > _lim:
            print("Warning: Catalogue cosmology differs strongly with template cosmology")

        print(f"Applying data-template correction; ap_dt = {self._ap_dt} and at_dt = {self._at_dt}")

        # Extra check if z_eff and z_fid differ by a lot
        _z_diff = abs(self._z_eff - self._z_fid)
        if _z_diff > 0.025:
            print("Warning: z_eff and z_fid differ by: ", _z_diff)

    @staticmethod
    def _rescale_coords(r, mu, ap, at, delta_rp=0.0):
        """Rescale Xi coordinates using ap/at.

        Parameters
        ----------
        r : ND array
            Array of radius coords of Xi
        mu : ND array
            Array of mu = rp/r coords of Xi
        ap : float
            Alpha parallel
        at : float
            Alpha transverse
        delta_rp : float, optional
            Delta radius_parallel - nuisance correction for wrong redshift,
            used for discrete tracers, by default 0.

        Returns
        -------
        ND Array
            Rescaled radii
        ND Array
            Rescaled mu
        """
        mask = r != 0
        rp = r[mask] * mu[mask] + delta_rp
        rt = r[mask] * np.sqrt(1 - mu[mask] ** 2)
        rescaled_rp = ap * rp
        rescaled_rt = at * rt

        rescaled_r = np.zeros(len(r))
        rescaled_mu = np.zeros(len(mu))
        rescaled_r[mask] = np.sqrt(rescaled_rp**2 + rescaled_rt**2)
        rescaled_mu[mask] = rescaled_rp / rescaled_r[mask]

        return rescaled_r, rescaled_mu

    def init_bias_evol(self, type1, type2, cosmo=None):
        """Initialize bias evolution arrays for the correlation function.

        Parameters
        ----------
        type1 : str
            Type of tracer 1 ('continuous' or 'discrete')
        type2 : str
            Type of tracer 2 ('continuous' or 'discrete')
        cosmo : picca.Cosmo, optional
            Cosmology object for computing separate redshifts in cross-correlations,
            by default None
        """
        # Catalog-averaged bias evolution for QSO-involving correlations
        if self._use_catalog_bias_evol:
            involves_qso = (type1 == "discrete") or (type2 == "discrete")
            if not involves_qso:
                # Forest autos: keep classic pair-mean evolution (backward compatible)
                self._use_catalog_bias_evol = False
            else:
                if self._use_new_bias_evol:
                    print(
                        "WARNING: catalog-bias-evolution supersedes new-bias-evolution; "
                        "disabling geometric z_Q/z_F split."
                    )
                    self._use_new_bias_evol = False
                self._init_catalog_bias_evol()
                # Still define classic relative evolution as fallback for growth grids etc.
                self._rel_z_evol = (1.0 + self._z) / (1 + self._z_eff)
                return

        # For auto-correlations use mean redshift and return
        self._rel_z_evol = (1.0 + self._z) / (1 + self._z_eff)
        if type1 == type2:
            self._use_new_bias_evol = False
            return

        if cosmo is None:
            print("Warning: No cosmology found in xcf files, using mean redshift evolution.")
            self._use_new_bias_evol = False
            return

        # For cross-correlation compute the separate redshifts
        # Assumes rp ~ (z_F - z_Q) * D_H(z)
        rp = self._r * self._mu
        z_q = self._z - rp / (2 * cosmo.get_dist_hubble(self._z))
        z_f = self._z + rp / (2 * cosmo.get_dist_hubble(self._z))

        rel_z_evol_q = (1.0 + z_q) / (1 + self._z_eff)
        rel_z_evol_f = (1.0 + z_f) / (1 + self._z_eff)

        assert type1 != type2
        self._rel_z_evol_1 = rel_z_evol_q if type1 == "discrete" else rel_z_evol_f
        self._rel_z_evol_2 = rel_z_evol_q if type2 == "discrete" else rel_z_evol_f

    def _init_catalog_bias_evol(self):
        """Load per-tracer catalog weights and compute z_eff_LYA / z_eff_QSO."""
        self._catalog_weights = {}
        for side, tracer in ((1, self._tracer1), (2, self._tracer2)):
            absorber = tracer.get("name", "LYA")
            # Metal / region names still map through ABSORBER_IGM for continuous
            if tracer["type"] == "continuous" and absorber not in ("LYA", "LYB"):
                absorber = "LYA"
            z_arr, w_arr = redshift_weights.load_tracer_redshift_weights(
                tracer,
                config=self._full_config,
                absorber_name=absorber if absorber in ("LYA", "LYB") else "LYA",
            )
            z_mean = redshift_weights.weighted_mean_z(z_arr, w_arr)

            if tracer["type"] == "discrete":
                self.z_eff_QSO = z_mean
                pivot = z_mean
            else:
                # Continuous forest side: use as z_eff_LYA (A or B region stack)
                self.z_eff_LYA = z_mean
                pivot = z_mean

            self._catalog_weights[side] = {
                "tracer": tracer,
                "z": z_arr,
                "weights": w_arr,
                "z_eff": pivot,
            }

        print(
            f"INFO: catalog-bias-evolution for {self._corr_name}: "
            f"z_eff_LYA={self.z_eff_LYA}, z_eff_QSO={self.z_eff_QSO}"
        )

    def compute_bias_evol(self, params):
        """Compute bias evolution for the correlation function.

        Parameters
        ----------
        params : dict
            Computation parameters

        Returns
        -------
        ND Array or float
            Bias evolution for tracer
        """
        if self._use_catalog_bias_evol and self._catalog_weights is not None:
            return self._compute_catalog_bias_evol(params)

        # Get the relative redshift evolution
        if self._use_new_bias_evol:
            rel_z_evol_1, rel_z_evol_2 = self._rel_z_evol_1, self._rel_z_evol_2
        else:
            rel_z_evol_1, rel_z_evol_2 = self._rel_z_evol, self._rel_z_evol

        # Compute the bias evolution
        bias_evol = self._get_tracer_evol(params, self._tracer1["name"], rel_z_evol_1)
        bias_evol *= self._get_tracer_evol(params, self._tracer2["name"], rel_z_evol_2)

        return bias_evol

    def _compute_catalog_bias_evol(self, params):
        """Product of catalog-averaged F factors for each tracer side."""
        factor = 1.0
        for side in (1, 2):
            info = self._catalog_weights[side]
            tracer = info["tracer"]
            name = tracer["name"]
            handle_name = f"z evol {name}"
            if handle_name in self._config:
                evol_model = self._config.get(handle_name, "standard")
            else:
                evol_model = self._config.get("z evol", "standard")

            if "croom" in evol_model:
                # Average Croom factor over the catalog redshifts
                assert name == "QSO"
                p0 = params["croom_par0"]
                p1 = params["croom_par1"]
                z = info["z"]
                w = info["weights"]
                num = p0 + p1 * (1.0 + z) ** 2
                den = p0 + p1 * (1.0 + info["z_eff"]) ** 2
                factor *= float(np.sum(w * (num / den)) / np.sum(w))
            else:
                alpha = params[f"alpha_{name}"]
                factor *= redshift_weights.catalog_bias_evolution_factor(
                    info["z"], info["weights"], alpha, info["z_eff"]
                )
        return factor

    def _get_tracer_evol(self, params, tracer_name, rel_z_evol):
        """Compute tracer bias evolution.

        Parameters
        ----------
        params : dict
            Computation parameters
        tracer_name : string
            Name of tracer

        Returns
        -------
        ND Array
            Bias evolution for tracer
        """
        handle_name = "z evol {}".format(tracer_name)

        if handle_name in self._config:
            evol_model = self._config.get(handle_name, "standard")
        else:
            evol_model = self._config.get("z evol", "standard")

        # Compute the bias evolution using the right model
        if "croom" in evol_model:
            assert not self._use_new_bias_evol, "Croom model is not supported with new bias evol"
            bias_evol = self._bias_evol_croom(params, tracer_name)
        else:
            bias_evol = self._bias_evol_std(params, tracer_name, rel_z_evol)

        return bias_evol

    @staticmethod
    def _bias_evol_std(params, tracer_name, rel_z_evol):
        """Bias evolution standard model.

        Parameters
        ----------
        params : dict
            Computation parameters
        tracer_name : string
            Tracer name

        Returns
        -------
        ND Array
            Bias evolution for tracer
        """
        p0 = params["alpha_{}".format(tracer_name)]
        return rel_z_evol**p0

    def _bias_evol_croom(self, params, tracer_name):
        """Bias evolution Croom model for QSO, see Croom et al. 2005.

        Parameters
        ----------
        params : dict
            Computation parameters
        tracer_name : string
            Tracer name

        Returns
        -------
        ND Array
            Bias evolution for tracer
        """
        assert tracer_name == "QSO"
        p0 = params["croom_par0"]
        p1 = params["croom_par1"]
        bias_z = (p0 + p1 * (1.0 + self._z) ** 2) / (p0 + p1 * (1 + self._z_eff) ** 2)
        return bias_z

    def compute_growth(self, z_grid=None, z_fid=None, Omega_m=None, Omega_de=None):
        """Compute the squared growth factor applied to the correlation function.

        Returns D^2(z) / D^2(z_fid), the ratio of the squared linear growth factors,
        which rescales the correlation function from the fiducial redshift to each
        redshift of the grid. The growth factor D is computed with
        :func:`vega.utils.growth_function` (eq. 7.77 from S. Dodelson's Modern
        Cosmology book), or is the Einstein-de Sitter solution D ~ 1 / (1 + z) if
        there is no dark energy.

        Parameters
        ----------
        z_grid : array_like, optional
            Redshifts at which the growth is evaluated, by default the stored
            redshift grid.
        z_fid : float, optional
            Fiducial redshift of the normalization, by default the stored value.
        Omega_m : float, optional
            Matter density parameter at z = 0, by default the stored value.
        Omega_de : float, optional
            Dark energy density parameter at z = 0, by default the stored value.
            If None (and none is stored), Einstein-de Sitter growth is used.

        Returns
        -------
        ND Array
            Dimensionless D^2(z) / D^2(z_fid), with the shape of ``z_grid``.
        """
        # Check the defaults
        if z_grid is None:
            z_grid = self._z
        if z_fid is None:
            z_fid = self._z_fid
        if Omega_m is None:
            Omega_m = self._Omega_m
        if Omega_de is None:
            Omega_de = self._Omega_de

        # Growth normalized at the fiducial redshift, squared for the correlation function
        return utils.normalized_growth_factor(z_grid, z_fid, Omega_m, Omega_de) ** 2

    def _is_lya_qso_cross(self):
        """Whether the correlation is LYA x a discrete tracer whose name starts with "QSO".

        Returns
        -------
        bool
        """
        tracers = (self._tracer1, self._tracer2)
        has_lya = any(tracer["name"] == "LYA" for tracer in tracers)
        has_qso = any(
            tracer["type"] == "discrete" and tracer["name"].startswith("QSO") for tracer in tracers
        )
        return has_lya and has_qso

    def compute_qso_radiation(self, params, rescaled_r, rescaled_mu):
        """Model the contribution of QSO radiation to the cross
        (the transverse proximity effect)

        Parameters
        ----------
        params : dict
            Computation parameters
        rescaled_r : ND Array
            Rescaled r coordinates of Xi
        rescaled_mu : ND Array
            Rescaled mu coordinates of Xi

        Returns
        -------
        1D
            Xi QSO radiation model
        """
        assert self._is_lya_qso_cross()

        # Compute the shifted r and mu grids
        delta_rp = params.get(self._delta_rp_name, 0.0)

        if self._rescale_coords_systematics:
            rp = rescaled_r * rescaled_mu + delta_rp
            rt = rescaled_r * np.sqrt(1 - rescaled_mu**2)
        else:
            rp = self._r * self._mu + delta_rp
            rt = self._r * np.sqrt(1 - self._mu**2)

        r_shift = np.sqrt(rp**2 + rt**2)
        mu_shift = rp / r_shift

        # Get the QSO radiation model parameters
        strength = params[self.radiation_strength_name] * self.radiation_strength_scale
        asymmetry = params["qso_rad_asymmetry"]
        lifetime = params["qso_rad_lifetime"]
        decrease = params["qso_rad_decrease"]

        # Compute the QSO radiation model
        xi_rad = strength / (r_shift**2) * (1 - asymmetry * (1 - mu_shift**2))
        xi_rad *= np.exp(-r_shift * ((1 + mu_shift) / lifetime + 1 / decrease))
        return xi_rad

    def compute_xi_relativistic(self, pk, PktoXi_obj, params, doppler_kernel=None):
        """Calculate the cross-correlation contribution from the Doppler (velocity) terms
        (Bonvin et al. 2014), see PktoXi.pk_to_xi_relativistic.

        Parameters
        ----------
        pk : 1D Array
            Isotropic linear power spectrum
        PktoXi_obj : vega.PktoXi
            An instance of the transform object used to turn Pk into Xi
        params : dict
            Computation parameters
        doppler_kernel : ND Array, optional
            Kernel K(k, mu_k) on the (muk, k) grid, by default None (separable model)

        Returns
        -------
        1D Array
            Output xi relativistic
        """
        assert "continuous" in [self._tracer1["type"], self._tracer2["type"]]
        assert self._tracer1["type"] != self._tracer2["type"]

        # Get rescaled Xi coordinates, as in compute_core
        delta_rp = 0.0
        if self._delta_rp_name is not None:
            delta_rp = params.get(self._delta_rp_name, 0.0)
        ap, at = self._scale_params.get_ap_at(
            params, corr_name=self._corr_name, metal_corr=self._metal_corr
        )
        rescaled_r, rescaled_mu = self._rescale_coords(
            self._r, self._mu, ap * self._ap_dt, at * self._at_dt, delta_rp
        )

        # Compute the correlation function
        xi_rel = PktoXi_obj.pk_to_xi_relativistic(
            rescaled_r, rescaled_mu, pk, params, kernel=doppler_kernel
        )

        return xi_rel

    def compute_xi_asymmetry(self, pk, PktoXi_obj, params):
        """Calculate the cross-correlation contribution from
        standard asymmetry (Bonvin et al. 2014).

        Parameters
        ----------
        pk : ND Array
            Input power spectrum
        PktoXi_obj : vega.PktoXi
            An instance of the transform object used to turn Pk into Xi
        params : dict
            Computation parameters

        Returns
        -------
        1D Array
            Output xi asymmetry
        """
        assert "continuous" in [self._tracer1["type"], self._tracer2["type"]]
        assert self._tracer1["type"] != self._tracer2["type"]

        # Get rescaled Xi coordinates, as in compute_core
        delta_rp = 0.0
        if self._delta_rp_name is not None:
            delta_rp = params.get(self._delta_rp_name, 0.0)
        ap, at = self._scale_params.get_ap_at(
            params, corr_name=self._corr_name, metal_corr=self._metal_corr
        )
        rescaled_r, rescaled_mu = self._rescale_coords(
            self._r, self._mu, ap * self._ap_dt, at * self._at_dt, delta_rp
        )

        # Compute the correlation function
        xi_asy = PktoXi_obj.pk_to_xi_asymmetry(rescaled_r, rescaled_mu, pk, params)

        return xi_asy

    def compute_desi_instrumental_systematics(self, params, bin_size_rp):
        """Compute DESI instrumental systematics model
        TODO add link to Satya's paper describing this

        Parameters
        ----------
        params : dict
            Computation parameters
        bin_size_rp : float
            Bin size along the line-of-sight

        Returns
        -------
        1D Array
            Output correction
        """
        if self._tracer1["type"] != self._tracer2["type"]:
            raise ValueError(
                "DESI instrumental systematics model only applies to auto-correlation functions."
            )

        rp = self._r * self._mu
        rt = self._r * np.sqrt(1 - self._mu**2)

        # b = 0.0003189935987295203
        b = params.get("desi_inst_sys_amp", 0.0003189935987295203)

        w = (rp > 0) & (rp < bin_size_rp)
        correction = np.zeros(rt.shape)

        if self.desi_instrumental_systematics_interp is None:
            # See in the cvs table directory the code to generate the table.
            # This is the correlation function induced by the sky model white noise.
            path = "instrumental_systematics/desi-instrument-syst-for-forest-auto-correlation.csv"
            table_filename = utils.find_file(path)
            print("Reading desi_instrumental_systematics table", table_filename)
            syst_table = Table.read(table_filename)
            self.desi_instrumental_systematics_interp = interp1d(
                syst_table["RT"], syst_table["XI"], kind="linear"
            )

        correction[w] = b * self.desi_instrumental_systematics_interp(rt[w])

        return correction

    @staticmethod
    def compute_shotnoise_A(ntau=100, nrho=10000):
        """Compute the UV shotnoise amplitude function A(tau).

        Implements Eq. 19 of Gontcho A Gontcho et al. (arXiv:1404.7425).

        Parameters
        ----------
        ntau : int, optional
            Number of tau grid points, by default 100
        nrho : int, optional
            Number of rho integration points, by default 10000

        Returns
        -------
        array, array
            tau grid and corresponding A(tau) values
        """
        # compute function of Eq. 19 of Gontcho A Gontcho et al, arxiv:1404.7425
        tau = np.linspace(0.01, 5, ntau)
        a = np.zeros(tau.size)
        rho = np.linspace(0.0001, 10, nrho)
        drho = rho[1] - rho[0]
        for i, t in enumerate(tau):
            a[i] = -np.sum(
                drho
                * np.exp(-rho)
                / rho
                * (expn(1, rho * np.sqrt(1 + (t / rho) ** 2)) - expn(1, rho * np.abs(1 - t / rho)))
            )
        return tau, a

    def uv_A(self, tau):
        """Interpolate the UV shotnoise amplitude A at given tau values.

        Parameters
        ----------
        tau : array
            Optical depth values (r / lambda_uv)

        Returns
        -------
        array
            Interpolated A(tau) values
        """
        if self._uv_shotnoise_A is None:
            print("compute_shotnoise_A")
            self._uv_shotnoise_tau, self._uv_shotnoise_A = self.compute_shotnoise_A()

        return np.interp(
            tau, self._uv_shotnoise_tau, self._uv_shotnoise_A, left=self._uv_shotnoise_A[0], right=0
        )

    def compute_uv_shotnoise(self, params, rescaled_r, rescaled_mu):
        """Compute the UV background shotnoise contribution to the correlation function.

        Parameters
        ----------
        params : dict
            Computation parameters including uv_shotnoise_amp and lambda_uv
        rescaled_r : array
            Rescaled r coordinates (after AP distortion)
        rescaled_mu : array
            Rescaled mu coordinates (after AP distortion)

        Returns
        -------
        array
            UV shotnoise contribution to the correlation function
        """
        shotnoise_amp = params["uv_shotnoise_amp"]
        # lambda0 = 1/kappa0 is the mean free path of ionizing photons
        # in Gontcho A Gontcho et al, arxiv:1404.7425
        lambda_uv = params["lambda_uv"]
        if "bias_gamma" in params:
            bias_gamma = params["bias_gamma"]
        elif "bias_gamma_e" in params:
            bias_gamma = params["bias_gamma_e"]
        else:
            raise ValueError(
                "You asked for UV shotnoise, but bias_gamma or bias_gamma_e is"
                " not in the parameters."
            )

        # r (before distortion)
        if self._rescale_coords_systematics:
            r = np.sqrt(rescaled_r**2 + rescaled_mu**2)
        else:
            r = self._r

        return bias_gamma**2 * shotnoise_amp * lambda_uv / r * self.uv_A(r / lambda_uv)
