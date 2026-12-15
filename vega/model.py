import numpy as np

from . import broadband_poly, metals, pktoxi, power_spectrum
from . import correlation_func as corr_func


class Model:
    """
    Class for computing Lyman-alpha forest correlation function models.
    """

    def __init__(self, corr_item, fiducial, scale_params, data=None):
        """

        Parameters
        ----------
        corr_item : CorrelationItem
            Item object with the component config
        fiducial : dict
            fiducial config
        scale_params : ScaleParameters
            ScaleParameters object
        data : Data, optional
            data object corresponding to the cf component, by default None
        """
        self._corr_item = corr_item
        self._model_pk = corr_item.model_pk
        self.fiducial = fiducial

        assert corr_item.model_coordinates is not None

        self._data = data
        data_has_distortion = (self._data is not None) and self._data.has_distortion
        data_is_multipoles = (self._data is not None) and self._data.use_multipoles
        data_is_direct_multipoles = (self._data is not None) and self._data.is_direct_multipoles
        self._has_distortion_mat = corr_item.has_distortion and data_has_distortion
        self._is_multipoles = (
            corr_item.use_multipoles or data_is_multipoles or data_is_direct_multipoles
        )
        self._rmu_binning = self._data is not None and self._data._rmu_binning

        if self._rmu_binning:
            corr_item.config["model"]["bin_size_r"] = str(corr_item.data_coordinates.r_binsize)
            # mu smoothing does not make sense
            # corr_item.config['model']['bin_size_mu'] = str(corr_item.data_coordinates.mu_binsize)
        else:
            corr_item.config["model"]["bin_size_rp"] = str(corr_item.data_coordinates.rp_binsize)
            corr_item.config["model"]["bin_size_rt"] = str(corr_item.data_coordinates.rt_binsize)

        self.save_components = fiducial.get("save-components", False)
        if self.save_components:
            self.pk = {"peak": {}, "smooth": {}, "full": {}}
            self.xi = {"peak": {}, "smooth": {}, "full": {}}
            self.xi_distorted = {"peak": {}, "smooth": {}, "full": {}}

        # Initialize Broadband
        self.broadband = None
        if "broadband" in corr_item.config:
            self.broadband = broadband_poly.BroadbandPolynomials(
                corr_item.config["broadband"],
                corr_item.name,
                corr_item.model_coordinates,
                corr_item.dist_model_coordinates,
            )

        # Initialize main Power Spectrum object
        self.Pk_core = power_spectrum.PowerSpectrum(
            corr_item.config["model"],
            fiducial,
            corr_item.tracer1,
            corr_item.tracer2,
            corr_item.name,
            self._rmu_binning,
        )

        # if self._rmu_binning and self.Pk_core.use_Gk:
        #     dmu_smooth_xiell = corr_item.data_coordinates.mu_binsize
        # else:
        # Turn off mu smoothing as I think it is included in Legendre decomp.
        dmu_smooth_xiell = 0

        # Initialize the Pk to Xi transform
        self.PktoXi = pktoxi.PktoXi.init_from_Pk(
            self.Pk_core, corr_item.config["model"], dmu_smooth_xiell=dmu_smooth_xiell
        )

        # Initialize main Correlation function object
        involves_qso = (
            corr_item.tracer1["type"] == "discrete" or corr_item.tracer2["type"] == "discrete"
        )
        use_catalog_bias = involves_qso and (
            corr_item.is_direct_multipoles or corr_item.catalog_bias_evolution
        )

        self.Xi_core = corr_func.CorrelationFunction(
            corr_item.config["model"],
            fiducial,
            corr_item.model_coordinates,
            scale_params,
            corr_item.tracer1,
            corr_item.tracer2,
            cosmo=corr_item.cosmo,
            full_config=corr_item.config,
            use_catalog_bias_evolution=use_catalog_bias,
        )

        # Propagate calculated pivots to the correlation item for output
        if self.Xi_core.z_eff_LYA is not None:
            corr_item.z_eff_LYA = self.Xi_core.z_eff_LYA
        if self.Xi_core.z_eff_QSO is not None:
            corr_item.z_eff_QSO = self.Xi_core.z_eff_QSO

        # Initialize metals if needed
        self.metals = None
        if corr_item.has_metals:
            self.metals = metals.Metals(corr_item, fiducial, scale_params, data)
            self.no_metal_decomp = corr_item.config["model"].getboolean("no-metal-decomp", True)

        self._instrumental_systematics_flag = corr_item.config["model"].getboolean(
            "desi-instrumental-systematics", False
        )

        # Needed if passing pk model directly
        self._pktoxi_alternative = None

        # Linear parameters whose unit-amplitude templates are captured at every evaluation,
        # set by the analytic marginalization. The templates are on the model grid, before
        # the distortion matrix and without broadbands, keyed by parameter name.
        self.linear_parameters = set()
        self.linear_templates = {}

    def set_linear_cosmology(self, linear_cosmology):
        """Rebuild the quantities derived from the fiducial linear cosmology.

        Propagates the cosmology to the core power spectrum (Arinyo P_lin(z_eff)), the core
        correlation function (growth scaling, data-template correction) and the metals
        (fiducial growth rate, metal P(k) and correlation functions, fast-metal caches).
        Called by ``VegaInterface.set_linear_cosmology``, which also updates the fiducial
        dictionary read by this model at every evaluation.

        Parameters
        ----------
        linear_cosmology : vega.linear_cosmology.LinearCosmology
            The fiducial linear cosmology. Its k grid must be the one of the model.
        """
        self.Pk_core.set_linear_cosmology(linear_cosmology)
        self.Xi_core.set_linear_cosmology(linear_cosmology)
        if self.metals is not None:
            self.metals.set_linear_cosmology(linear_cosmology)

    def _compute_model(self, pars, pk_input, component="smooth", xi_metals=None):
        """Compute a model correlation function given the input pars
        and a fiducial linear power spectrum.

        This is used internally for computing the peak and smooth
        components separately.

        Parameters
        ----------
        pars : dict
            Computation parameters
        pk_input : 1D Array
            Input (usually linear) power spectrum
        component : str, optional
            Name of pk component, used as key for dictionary of saved
            components ('peak' or 'smooth' or 'full' or 'full_2D'), by default 'smooth'
        xi_metals : 1D Array, optional
            Metal correlation functions, by default None

        Returns
        -------
        1D Array
            Model correlation function for the specified component
        """
        if component == "full_2D":
            pk_model = pk_input

            if self._model_pk:
                return self._pktoxi_alternative.compute_pk_ells(pk_model)

            xi_model = self.Xi_core.compute(
                pk_model, self.fiducial["pk_full"], self._pktoxi_alternative, pars
            )
        else:
            # Compute core model correlation function
            pk_model = self.Pk_core.compute(pk_input, pars)

            if self._model_pk:
                return self.PktoXi.compute_pk_ells(pk_model)

            xi_model = self.Xi_core.compute(pk_model, pk_input, self.PktoXi, pars)

        # Templates of the linear terms added to the smooth (or full) component below
        if self.linear_parameters and component != "peak":
            self._add_core_linear_templates(pars)

        # Save the components
        if self.save_components:
            self.pk[component]["core"] = pk_model.copy()
            self.xi[component]["core"] = xi_model.copy()

        # Compute metal correlations
        if self._corr_item.has_metals:
            if self.no_metal_decomp and xi_metals is not None:
                xi_model += xi_metals
            elif not self.no_metal_decomp:
                xi_model += self.metals.compute(pars, pk_input, component)

                # Merge saved metal components into the member dictionaries
                if self.save_components:
                    self.pk[component] = {**self.pk[component], **self.metals.pk[component]}
                    self.xi[component] = {**self.xi[component], **self.metals.xi[component]}
                    self.xi_distorted[component] = {
                        **self.xi_distorted[component],
                        **self.metals.xi_distorted[component],
                    }

        # Add DESI instrumental systematics model
        if self._instrumental_systematics_flag and component != "peak":
            xi_model += self.Xi_core.compute_desi_instrumental_systematics(
                pars, self._corr_item.data_coordinates.rp_binsize
            )

        # Apply pre distortion broadband
        if self.broadband is not None:
            xi_model *= self.broadband.compute(pars, "pre-mul")
            xi_model += self.broadband.compute(pars, "pre-add")

        # Apply the distortion matrix
        if self._has_distortion_mat:
            # multipole matrix included.
            xi_model = self._data.distortion_mat.dot(xi_model)
        elif self._is_multipoles:
            xi_model = self._data._multipole_matrix.dot(xi_model)

        # Apply post distortion broadband
        if self.broadband is not None:
            xi_model *= self.broadband.compute(pars, "post-mul")
            xi_model += self.broadband.compute(pars, "post-add")

        # Save final xi
        if self.save_components:
            self.xi_distorted[component]["core"] = xi_model.copy()

        return xi_model

    def compute(self, pars, pk_full, pk_smooth):
        """Compute correlation function model using the peak/smooth
        (wiggles/no-wiggles) decomposition.

        Parameters
        ----------
        pars : dict
            Computation parameters
        pk_full : 1D Array
            Full fiducial linear power spectrum
        pk_smooth : 1D Array
            Smooth component of the fiducial linear power spectrum

        Returns
        -------
        1D Array
            Full correlation function
        """

        pars["peak"] = True
        xi_peak = self._compute_model(pars, pk_full - pk_smooth, "peak")

        pars["peak"] = False
        self._reset_linear_templates()
        xi_metals = None
        if self._corr_item.has_metals and self.no_metal_decomp:
            xi_metals = self._compute_metals_with_templates(pars, pk_full)

        xi_smooth = self._compute_model(pars, pk_smooth, "smooth", xi_metals=xi_metals)

        xi_full = pars["bao_amp"] * xi_peak + xi_smooth
        return xi_full

    def compute_direct(self, pars, pk_full):
        """Compute full correlation function model directly from the full
        power spectrum.

        Parameters
        ----------
        pars : dict
            Computation parameters
        pk_full : 1D Array
            Full fiducial linear power spectrum

        Returns
        -------
        1D Array
            Full correlation function
        """
        pars["peak"] = False
        self._reset_linear_templates()
        xi_full = self._compute_model(pars, pk_full, "full")

        return xi_full

    def compute_from_input_pk_model(self, pars, k_grid, muk_grid, pk_model, no_metals=False):
        """Compute the correlation function model directly from an input 2D power spectrum.

        Parameters
        ----------
        pars : dict
            Computation parameters
        k_grid : 1D Array
            Wavenumber grid
        muk_grid : 1D Array
            Cosine of the angle between the wavevector and the line of sight
        pk_model : 2D Array
            Input 2D power spectrum
        no_metals : bool, optional
            If True, the metal contribution will be ignored. Default is False.

        Returns
        -------
        2D Array
            Full 2D correlation function
        """
        assert pk_model.shape[1] == k_grid.size, "Mismatch between pk_model and k_grid sizes"
        assert pk_model.shape[0] == muk_grid.size, "Mismatch between pk_model and muk_grid sizes"

        if len(muk_grid.shape) == 1:
            muk_grid = muk_grid[:, None]

        self._pktoxi_alternative = pktoxi.PktoXi(k_grid, muk_grid, self._corr_item.config["model"])

        self._reset_linear_templates()
        xi_metals = None
        if self._corr_item.has_metals and self.no_metal_decomp and not no_metals:
            xi_metals = self._compute_metals_with_templates(pars, self.fiducial["pk_full"])

        xi_model = self._compute_model(pars, pk_model, "full_2D", xi_metals=xi_metals)

        return xi_model

    def _reset_linear_templates(self):
        """Start the templates of the requested linear parameters from zero."""
        model_size = self._corr_item.model_coordinates.rp_grid.size
        self.linear_templates = {name: np.zeros(model_size) for name in self.linear_parameters}

    def _compute_metals_with_templates(self, pars, pk_full):
        """Compute the metal correlations and add the templates of the metal parameters.

        Parameters
        ----------
        pars : dict
            Computation parameters
        pk_full : 1D Array
            Full fiducial linear power spectrum

        Returns
        -------
        1D Array
            Metal correlation functions on the model grid
        """
        # Only metal biases and metal x metal amplitudes have templates in the metals
        metal_parameters = [
            name for name in self.linear_parameters if name.startswith(("amp_", "bias_"))
        ]
        if not metal_parameters:
            return self.metals.compute(pars, pk_full, "full")

        metal_templates = dict.fromkeys(metal_parameters)
        xi_metals = self.metals.compute(pars, pk_full, "full", linear_templates=metal_templates)
        for name, template in metal_templates.items():
            self.linear_templates[name] += template

        return xi_metals

    def _add_core_linear_templates(self, pars):
        """Add the templates of the QSO radiation strength and the instrumental systematics.

        Both terms are linear in their amplitude and are added to the smooth (or full)
        component before the broadbands and the distortion matrix.

        Parameters
        ----------
        pars : dict
            Computation parameters of the current evaluation
        """
        if "qso_rad_strength" in self.linear_templates and self.Xi_core.radiation_flag:
            rescaled_r, rescaled_mu = self.Xi_core.rescaled_coordinates
            unit_pars = pars | {"qso_rad_strength": 1.0}
            self.linear_templates["qso_rad_strength"] += self.Xi_core.compute_qso_radiation(
                unit_pars, rescaled_r, rescaled_mu
            )

        if "desi_inst_sys_amp" in self.linear_templates and self._instrumental_systematics_flag:
            unit_pars = {"desi_inst_sys_amp": 1.0}
            self.linear_templates["desi_inst_sys_amp"] += (
                self.Xi_core.compute_desi_instrumental_systematics(
                    unit_pars, self._corr_item.data_coordinates.rp_binsize
                )
            )
