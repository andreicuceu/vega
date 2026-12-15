import numpy as np

from . import broadband_poly, eft_power_spectrum, metals, pktoxi, power_spectrum
from . import correlation_func as corr_func
from .linear_cosmology import get_linear_cosmology


def uses_full_eft_scaling(scale_params):
    """Whether the peak and smooth components share one set of scale parameters.

    This is the case when ``ScaleParameters.get_ap_at`` returns the same (ap, at) for the
    peak (``params['peak'] = True``) and smooth components for any parameter values, i.e.
    ``full-shape = True`` with ``full-shape-alpha = True``: ``phi_full``, ``alpha_full``
    (``phi_alpha``), ``ap_full``, ``at_full`` (``ap_at``) or ``aiso_full``,
    ``epsilon_full`` (``aiso_epsilon``) for both components (full scaling). With
    ``full-shape = True`` and ``full-shape-alpha = False`` (``phi_alpha`` only),
    ``phi_full`` is shared but the peak uses ``alpha`` and the smooth component
    ``alpha_smooth``, so the components are rescaled separately.

    Parameters
    ----------
    scale_params : vega.scale_parameters.ScaleParameters
        Scale parameters of the run.

    Returns
    -------
    bool
        True if the full EFT spectrum can be transformed once with one set of scale
        parameters, False if the wiggle and smooth components need separate transforms.
    """
    return scale_params.full_shape and scale_params.full_shape_alpha


class Model:
    """
    Class for computing Lyman-alpha forest correlation function models.

    With ``power-spectrum = eft1loop`` in the ``[model]`` section, the core P(k, mu) is
    the one-loop EFT spectrum of :class:`vega.eft_power_spectrum.EFTPowerSpectrum`,
    propagated as a stack (core, and the templates of the analytically marginalized EFT
    coefficients) through the Gauss-Legendre multipole projection, the Hankel transform,
    the configuration-space scaling (AP), the per-bin redshift evolution (normalized at
    z_eff) and the distortion matrix (:meth:`compute_eft_xi_stack`, :meth:`distort_stack`).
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
        self._use_eft = eft_power_spectrum.uses_eft_power_spectrum(corr_item.config["model"])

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

        if self._use_eft:
            self._check_eft_configuration()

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

        if self._use_eft:
            # One-loop EFT P(k, mu) on Gauss-Legendre mu_k nodes and the fiducial (Hankel) k
            # grid, transformed with the quadrature weights of those nodes
            self.Pk_core = eft_power_spectrum.EFTPowerSpectrum(
                corr_item.config["model"],
                corr_item.tracer1,
                corr_item.tracer2,
                fiducial["k"],
                corr_item.name,
                self._rmu_binning,
                z_eff=fiducial["z_eff"],
            )
            self.PktoXi = pktoxi.PktoXi(
                fiducial["k"],
                self.Pk_core.muk_grid,
                corr_item.config["model"],
                mu_weights=self.Pk_core.mu_weights,
                ell_max=self.Pk_core.ell_max,
            )
            self._eft_full_scaling = uses_full_eft_scaling(scale_params)
        else:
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
            # The EFT P(k) is computed at z_eff, so the growth scaling is normalized there
            growth_normalization_redshift=fiducial["z_eff"] if self._use_eft else None,
        )

        # Linear cosmology of the EFT model at z_eff: loop templates and IR displacements
        if self._use_eft:
            self.Pk_core.set_linear_cosmology(get_linear_cosmology(fiducial))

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
        # the distortion matrix and without broadbands, keyed by parameter name. The EFT
        # templates are captured after the distortion, on the output grid.
        self.linear_parameters = set()
        self.linear_templates = {}
        self.distorted_linear_templates = {}

    def set_linear_cosmology(self, linear_cosmology):
        """Rebuild the quantities derived from the fiducial linear cosmology.

        Propagates the cosmology to the core power spectrum (Arinyo P_lin(z_eff), or for
        ``power-spectrum = eft1loop`` the EFT loop templates, growth decomposition and IR
        displacements at z_eff), the core correlation function (growth scaling,
        data-template correction) and the metals (fiducial growth rate, metal P(k) and
        correlation functions, fast-metal caches).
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

        Notes
        -----
        With ``power-spectrum = eft1loop`` the input spectra are not used: the EFT model
        uses the linear cosmology installed with :meth:`set_linear_cosmology` (see
        :meth:`compute_eft`).
        """
        if self._use_eft:
            return self.compute_eft(pars)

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

        Raises
        ------
        NotImplementedError
            For ``power-spectrum = eft1loop``, which takes its linear power spectrum from
            the installed linear cosmology (``VegaInterface.set_linear_cosmology``).
        """
        if self._use_eft:
            raise NotImplementedError(
                "A direct input power spectrum (direct_pk) is not supported with "
                "'power-spectrum = eft1loop'. Install a different linear cosmology with "
                "VegaInterface.set_linear_cosmology instead."
            )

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
        if self._use_eft:
            raise NotImplementedError(
                "compute_from_input_pk_model is not supported with 'power-spectrum = eft1loop'."
            )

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

    # ------------------------------------------------------------------------------------
    # One-loop EFT model (power-spectrum = eft1loop)
    # ------------------------------------------------------------------------------------

    def _check_eft_configuration(self):
        """Reject correlation and run settings not implemented with the EFT model.

        The options of the ``[model]`` section itself (contaminants, nonlinear corrections
        of the standard model, regulator) are checked by ``EFTPowerSpectrum``.

        Raises
        ------
        NotImplementedError
            For metals (Phase 4.2), multipole or direct-multipole data, (r, mu) binned
            data, and ``model_pk = True``.
        """
        name = self._corr_item.name
        problems = []
        if self._corr_item.has_metals:
            problems.append("metals ([metals] section)")
        if self._is_multipoles:
            problems.append("multipole or direct-multipole data")
        if self._rmu_binning:
            problems.append("(r, mu) binned data")
        if self._model_pk:
            problems.append("model_pk = True")

        if problems:
            raise NotImplementedError(
                f"'{name}': the following are not implemented with "
                f"'power-spectrum = eft1loop': {', '.join(problems)}."
            )

    def _wiggle_rows_in_smooth_stack(self, templates):
        """Rows of the smooth stack matching the members of the wiggle stack.

        The wiggle component has no stochastic templates, so its stack is a subset of the
        smooth one; members are matched by name.

        Parameters
        ----------
        templates : bool
            Whether the stacks include the additive templates.

        Returns
        -------
        1D Array of int
            Index in the smooth stack of each member of the wiggle stack.
        """
        smooth_names = self.Pk_core.stack_names("smooth", templates)
        wiggle_names = self.Pk_core.stack_names("wiggle", templates)
        return np.array([smooth_names.index(name) for name in wiggle_names])

    def compute_eft_xi_stack(self, pars, templates=False):
        """Compute the undistorted EFT correlation-function stack on the full model grid.

        The scale parameters follow ``ScaleParameters.get_ap_at``:

        - full scaling, one set of scale parameters for both components
          (:func:`uses_full_eft_scaling`, e.g. ``full-shape = True`` with
          ``full-shape-alpha = True``): the full EFT spectrum is transformed once at the
          smooth-component (``peak = False``) scale parameters, which are then those of the
          peak as well. ``bao_amp`` must be 1.
        - otherwise, separate peak/smooth scale parameters: the wiggle component at the
          peak scale parameters (``peak = True``, e.g. ``phi``, ``alpha``) and the smooth
          component at the smooth ones (``peak = False``: ``phi_smooth``, ``alpha_smooth``
          with ``smooth-scaling``, or none), two transforms,
          xi = bao_amp xi_wiggle + xi_smooth.

        The IR damping of the BAO is part of the eftkernels wiggle component; the
        ``sigmaNL`` peak damping of the standard model is never applied. Every member of
        the stack goes through the same linear operations, so with templates the result
        is the stack of the core and of the unit-coefficient templates. With separate
        scale parameters the wiggle members, multiplied by ``bao_amp``, are added to the
        smooth members of the same name, so that each template is the response of the
        complete model to its coefficient.

        Parameters
        ----------
        pars : dict
            Computation parameters. ``pars['peak']`` is overwritten.
        templates : bool, optional
            If False (default), the stack has one member, the complete EFT correlation
            function. If True, member 0 is the core (additive coefficients set to zero)
            and the others are the additive templates.

        Returns
        -------
        xi_stack : 2D Array
            Correlation functions on the full (unmasked) model grid, shape
            (n_stack, n_model). A new array owned by the caller.
        stack_names : tuple of str
            Names of the members (``'core'`` and the template names).

        Raises
        ------
        ValueError
            With full scaling and ``bao_amp`` != 1, which needs the wiggle component to be
            transformed separately.
        """
        bao_amp = pars.get("bao_amp", 1.0)

        if self._eft_full_scaling:
            if bao_amp != 1:
                raise ValueError(
                    f"bao_amp = {bao_amp}, but with full scaling (one set of scale "
                    "parameters) the EFT model transforms the full spectrum and cannot "
                    "rescale the BAO peak. Fix bao_amp = 1 or use separate peak/smooth "
                    "scale parameters."
                )

            pars["peak"] = False
            pk_stack = self.Pk_core.compute(pars, "full", templates)
            xi_stack = self.Xi_core.compute_stack(pk_stack, self.PktoXi, pars)

            # The backend P(k) buffers are overwritten at the next call: save copies
            if self.save_components:
                self.pk["full"]["core"] = pk_stack[0].copy()
                self.xi["full"]["core"] = xi_stack[0].copy()

            return xi_stack, self.Pk_core.stack_names("full", templates)

        # Wiggle component at the peak scale parameters
        pars["peak"] = True
        pk_wiggle_stack = self.Pk_core.compute(pars, "wiggle", templates)
        xi_wiggle_stack = self.Xi_core.compute_stack(pk_wiggle_stack, self.PktoXi, pars)

        # Smooth component at the smooth scale parameters
        pars["peak"] = False
        pk_smooth_stack = self.Pk_core.compute(pars, "smooth", templates)
        xi_stack = self.Xi_core.compute_stack(pk_smooth_stack, self.PktoXi, pars)

        if self.save_components:
            self.pk["peak"]["core"] = pk_wiggle_stack[0].copy()
            self.pk["smooth"]["core"] = pk_smooth_stack[0].copy()
            self.xi["peak"]["core"] = xi_wiggle_stack[0].copy()
            self.xi["smooth"]["core"] = xi_stack[0].copy()

        # xi = bao_amp xi_wiggle + xi_smooth, member by member
        wiggle_rows = self._wiggle_rows_in_smooth_stack(templates)
        xi_stack[wiggle_rows] += bao_amp * xi_wiggle_stack

        return xi_stack, self.Pk_core.stack_names("smooth", templates)

    def distort_stack(self, xi_stack):
        """Apply the distortion matrix to a stack of correlation functions.

        The whole stack is distorted with one sparse x dense product,
        D (n_out, n_model) @ xi_stack.T (n_model, n_stack). The input is the undistorted
        model on the full model grid, including the bins outside the scale cuts, which the
        distortion mixes into the fitted bins.

        Parameters
        ----------
        xi_stack : 2D Array
            Undistorted correlation functions on the model grid, shape (n_stack, n_model).

        Returns
        -------
        2D Array
            Distorted correlation functions on the output (data) grid, shape
            (n_stack, n_out). Without a distortion matrix, ``xi_stack`` itself.
        """
        if not self._has_distortion_mat:
            return xi_stack

        # Sparse CSR (n_out, n_model) times the dense (n_model, n_stack) transpose
        return (self._data.distortion_mat @ xi_stack.T).T

    def eft_linear_coefficient_names(self):
        """EFT coefficients of this correlation that enter the model linearly.

        Returns
        -------
        tuple of str
            Coefficients with an additive template (see
            ``EFTPowerSpectrum.linear_coefficient_names``); empty for the standard model.
        """
        if not self._use_eft:
            return ()
        return self.Pk_core.linear_coefficient_names()

    def eft_coefficient_names(self):
        """All EFT coefficients of this correlation, linear or not.

        Returns
        -------
        tuple of str
            ``EFTPowerSpectrum.coefficient_names`` plus the excluded coefficients (fixed to
            zero); empty for the standard model.
        """
        if not self._use_eft:
            return ()
        return self.Pk_core.coefficient_names

    def _reduce_eft_stack(self, xi_stack, stack_names, marginalized_names, pars):
        """Keep the templates of the marginalized coefficients and fold the others into the core.

        The model is linear in every template coefficient, so the coefficients that are not
        marginalized (sampled or fixed) enter the core with their values in ``pars``,
        and the marginalized ones keep their unit-coefficient templates.

        Parameters
        ----------
        xi_stack : 2D Array
            Stack ``[core, T_1, ..., T_N]`` of :meth:`compute_eft_xi_stack`, shape
            (N + 1, n_model). Its core row is updated in place.
        stack_names : tuple of str
            Names of the members.
        marginalized_names : collection of str
            Marginalized coefficients; all must be in ``stack_names``.
        pars : dict
            Computation parameters (values of the other coefficients; absent ones are zero).

        Returns
        -------
        reduced_stack : 2D Array
            ``[core + sum_j c_j T_j, T_m1, T_m2, ...]``, shape (1 + n_marginalized, n_model).
        template_names : tuple of str
            Marginalized coefficients in the order of the reduced stack (stack order).
        """
        template_rows = [
            row for row, name in enumerate(stack_names) if row > 0 and name in marginalized_names
        ]
        folded_rows = [
            row
            for row, name in enumerate(stack_names)
            if row > 0 and name not in marginalized_names and pars.get(name, 0.0) != 0
        ]

        if folded_rows:
            folded_coefficients = np.array([pars[stack_names[row]] for row in folded_rows])
            xi_stack[0] += folded_coefficients @ xi_stack[folded_rows]

        reduced_stack = xi_stack[[0] + template_rows]
        template_names = tuple(stack_names[row] for row in template_rows)
        return reduced_stack, template_names

    def compute_eft(self, pars):
        """Compute the distorted EFT correlation function of this correlation.

        Stages: the undistorted stack on the full model grid
        (:meth:`compute_eft_xi_stack`, one or two transforms), the pre-distortion
        broadbands, the distortion matrix (:meth:`distort_stack`) and the post-distortion
        broadbands. Additive broadbands are added once to the total correlation function
        (in the standard model they are added to the peak and smooth components
        separately); multiplicative ones multiply it.

        Without analytically marginalized EFT coefficients the stack holds only the
        complete model. With them (``linear_parameters``, set by the analytic
        marginalization), the stack holds the core and the templates of the marginalized
        coefficients (the other coefficients are folded into the core,
        :meth:`_reduce_eft_stack`), and every member goes through the same operations:
        the same transform, scaling, redshift evolution, ``bao_amp`` of the wiggle part,
        multiplicative broadbands and distortion. The distorted templates on the output
        grid are stored in ``distorted_linear_templates``, so that
        model(c) = model(0) + sum_i c_i T_i holds exactly in the data space.

        Parameters
        ----------
        pars : dict
            Computation parameters. ``pars['peak']`` is overwritten.

        Returns
        -------
        1D Array
            Model correlation function on the output (data) grid, with the marginalized
            coefficients at their values in ``pars`` (zero in the likelihood).
        """
        # Linear terms of the standard model (QSO radiation, instrumental systematics) are
        # refused on the EFT path; its templates are captured after the distortion below
        self.linear_templates = {}
        self.distorted_linear_templates = {}
        marginalized_names = self.linear_parameters & set(self.eft_linear_coefficient_names())

        if marginalized_names:
            xi_stack, stack_names = self.compute_eft_xi_stack(pars, templates=True)
            xi_stack, template_names = self._reduce_eft_stack(
                xi_stack, stack_names, marginalized_names, pars
            )

            # The marginalized coefficients themselves enter with their values in pars
            # (zero in the likelihood, the fitted values for the best-fit model)
            template_values = np.array([pars.get(name, 0.0) for name in template_names])
            if np.any(template_values != 0):
                xi_stack[0] += template_values @ xi_stack[1:]
        else:
            xi_stack, _ = self.compute_eft_xi_stack(pars, templates=False)
            template_names = ()

        # Pre-distortion broadbands: multiplicative ones act on every member, additive ones
        # belong to the core only (the templates are per unit coefficient)
        if self.broadband is not None:
            xi_stack *= self.broadband.compute(pars, "pre-mul")
            xi_stack[0] += self.broadband.compute(pars, "pre-add")

        distorted_stack = self.distort_stack(xi_stack)

        if self.broadband is not None:
            distorted_stack = distorted_stack * self.broadband.compute(pars, "post-mul")

        xi_model = np.array(distorted_stack[0])
        if self.broadband is not None:
            xi_model += self.broadband.compute(pars, "post-add")

        for row, name in enumerate(template_names, start=1):
            self.distorted_linear_templates[name] = distorted_stack[row]

        if self.save_components:
            self._save_distorted_eft_components(xi_model)

        return xi_model

    def _save_distorted_eft_components(self, xi_model):
        """Save the distorted EFT components (output and plots only).

        With full scaling the saved distorted 'full' component is the model itself
        (broadbands included). With separate scale parameters, the saved undistorted
        wiggle ('peak', without bao_amp) and smooth components are distorted together in
        one product, without broadbands. With marginalized EFT coefficients the saved
        undistorted components are the core of the template stack, i.e. with all template
        coefficients set to zero.

        Parameters
        ----------
        xi_model : 1D Array
            Distorted model correlation function.
        """
        if self._eft_full_scaling:
            self.xi_distorted["full"]["core"] = xi_model.copy()
            return

        component_stack = np.vstack([self.xi["peak"]["core"], self.xi["smooth"]["core"]])
        distorted_components = self.distort_stack(component_stack)
        self.xi_distorted["peak"]["core"] = np.array(distorted_components[0])
        self.xi_distorted["smooth"]["core"] = np.array(distorted_components[1])
