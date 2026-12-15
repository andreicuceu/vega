"""Main module."""

import configparser
import copy
import dataclasses
import os.path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import scipy.stats
from astropy.io import fits
from scipy.sparse import block_array, eye_array

from vega.analysis import Analysis
from vega.analytic_marginalization import LINEAR_PARAMETERS_KEY, AnalyticMarginalization
from vega.eft_power_spectrum import uses_eft_power_spectrum
from vega.linear_cosmology import (
    FIDUCIAL_DICT_KEYS,
    LinearCosmology,
    get_linear_cosmology,
)
from vega.minimizer import Minimizer, read_minimizer_options
from vega.model import Model
from vega.output import Output
from vega.parameters.param_utils import get_default_values
from vega.plots.plot import VegaPlots
from vega.postprocess.fit_results import FitResults
from vega.scale_parameters import ScaleParameters

from . import correlation_item, data, interface_utils, utils


class VegaInterface:
    """Main Vega class.

    Parse the main config and initialize a correlation item for each component.

    If there is data, initialize data and model objects for each component.

    Handle the parameter config and call the analysis class.
    """

    _blind = None
    _use_global_cov = False
    global_cov = None
    _random_marg_coeff = None

    def __init__(self, main_path):
        """

        Parameters
        ----------
        main_path : string
            Path to main.ini config file
        """
        try:
            package_version = version("vega")
            print(f"Initializing Vega version {package_version}")
        except PackageNotFoundError:
            print("Vega version not found. Continuing initialization.")

        # Read the main config file
        self.main_config = configparser.ConfigParser()
        self.main_config.optionxform = lambda option: option
        self.main_config.read(utils.find_file(main_path))

        self.fiducial = {}

        # Read the effective redshift and the data config paths
        self.fiducial["z_eff"] = self.main_config["data sets"].getfloat("zeff")
        write_cf = self.main_config["output"].getboolean("write_cf", False)
        write_pk = self.main_config["output"].getboolean("write_pk", False)
        self.fiducial["save-components"] = write_cf or write_pk
        ini_files = self.main_config["data sets"].get("ini files").split()
        global_cov_file = self.main_config["data sets"].get("global-cov-file", None)
        self.apply_global_hartlap = self.main_config["data sets"].getboolean(
            "apply-global-hartlap", False
        )
        self._percival_corr = 1.0

        self.model_pk = self.main_config["control"].getboolean("model_pk", False)
        self.low_mem_mode = self.main_config["control"].getboolean("low_mem_mode", False)
        self.low_mem_mode &= global_cov_file is not None

        self.marginalize_in_fit = self.main_config["control"].getboolean(
            "marginalize-in-fit", False
        )
        if self.marginalize_in_fit:
            print("Computing marginalized coefficients at every likelihood evaluation")

        # Initialize the individual components
        self.corr_items = {}
        for path in ini_files:
            config = configparser.ConfigParser()
            config.optionxform = lambda option: option
            config.read(utils.find_file(os.path.expandvars(path)))

            name = config["data"].get("name")
            self.corr_items[name] = correlation_item.CorrelationItem(config, self.model_pk)
            self.corr_items[name].low_mem_mode = self.low_mem_mode

        # Correlations modelled with the one-loop EFT power spectrum
        self.eft_correlations = [
            name
            for name, corr_item in self.corr_items.items()
            if uses_eft_power_spectrum(corr_item.config["model"])
        ]

        # Objective of the [analytic marginalization] parameters. With EFT correlations the
        # default is the marginal likelihood (with log det F) for both the fits and the
        # samplers. Without them the defaults of earlier versions are kept: the fits minimize
        # the chi2 (profile in the linear coefficients) and the samplers use the marginal
        # likelihood. An explicit marginalization-log-det applies to both. The minimizer
        # restarts are also on by default only with EFT correlations, so that results of
        # runs without them are unchanged.
        uses_eft = bool(self.eft_correlations)
        control_config = self.main_config["control"]
        self.marginalization_log_det = control_config.getboolean(
            "marginalization-log-det", uses_eft
        )
        if "marginalization-log-det" in control_config:
            self._likelihood_log_det = self.marginalization_log_det
        else:
            self._likelihood_log_det = True
        self.minimizer_options = read_minimizer_options(
            self.main_config["control"], uses_eft=uses_eft
        )

        # Read the inputs of the fiducial linear cosmology (installed below, once the
        # parameters are known, by set_linear_cosmology). The default no-wiggle column
        # depends on whether any correlation uses the one-loop EFT model.
        linear_cosmology = self.read_linear_cosmology(
            self.main_config["fiducial"], uses_eft=bool(self.eft_correlations)
        )

        # Read parameters
        self.params = self._read_parameters(self.corr_items, self.main_config["parameters"])
        if self.eft_correlations:
            # Amplitude of the EFT linear power, sigma8 / sigma8_fid (P_lin -> ratio^2 P_lin).
            # It must be in the parameters to be sampled.
            self.params.setdefault("sigma8_ratio", 1.0)
        self.sample_params = self._read_sample(self.main_config["sample"])

        # The EFT model needs the fiducial f and r_d from the template or [fiducial]
        if self.eft_correlations:
            self._check_eft_linear_cosmology(linear_cosmology)

        # Set growth rate
        use_template_growth_rate = self.main_config["control"].getboolean(
            "use_template_growth_rate", True
        )
        if use_template_growth_rate and linear_cosmology.growth_rate is not None:
            assert "growth_rate" not in self.sample_params["limits"], (
                "use_template_growth_rate is True, but growth_rate is in the sample params. "
                "Remove growth_rate from [sample] or set use_template_growth_rate = False."
            )
            self.params["growth_rate"] = linear_cosmology.growth_rate

            # The EFT spectrum is evaluated at z_eff, so f is the fiducial f at z_eff,
            # anchored to the template f (equal to it if z_eff = z_fid)
            if self.eft_correlations:
                self.params["growth_rate"] = linear_cosmology.template_growth_rate_at(
                    self.fiducial["z_eff"]
                )
                if len(self.eft_correlations) < len(self.corr_items) and (
                    self.fiducial["z_eff"] != linear_cosmology.z_fid
                ):
                    print(
                        "WARNING: z_eff differs from the template redshift; the growth rate "
                        f"f_fid(z_eff) = {self.params['growth_rate']} of the EFT correlations "
                        "is also used by the other correlations of the run."
                    )
        elif linear_cosmology.growth_rate is None:
            # Without a fiducial f (template or [fiducial] growth-rate), the [parameters]
            # value is used as the fiducial f (e.g. in the fast-metal terms)
            print("WARNING: No growth rate specified in the template file. Using input value.")
            if "growth_rate" in self.params:
                linear_cosmology = dataclasses.replace(
                    linear_cosmology, growth_rate=self.params["growth_rate"]
                )

        # Install the fiducial linear cosmology. The models built below take all their
        # cosmology-dependent quantities from it.
        self.models = {}
        self.set_linear_cosmology(linear_cosmology)

        if "par_sigma_smooth" in self.params:
            self.fiducial["par_sigma_smooth"] = self.params["par_sigma_smooth"]
        if "per_sigma_smooth" in self.params:
            self.fiducial["per_sigma_smooth"] = self.params["per_sigma_smooth"]

        # Propagate z_eff to each component so that direct-multipoles components
        # can build their model coordinate z_grid. The parameter values are also propagated:
        # the new-metal matrices are built at initialization using the [parameters] values of
        # the amplitude exponents (alpha_<tracer>, alpha_<metal>).
        for corr_item in self.corr_items.values():
            corr_item.z_eff = self.fiducial["z_eff"]
            corr_item.parameters = self.params

        # Check if all correlations have data files
        self.data = {}
        self._has_data = True
        for corr_item in self.corr_items.values():
            if not corr_item.has_data:
                self._has_data = False

        # Initialize the data
        for name, corr_item in self.corr_items.items():
            if self._has_data:
                self.data[name] = data.Data(corr_item)
            else:
                self.data[name] = None

        # Check blinding
        self._blind = False
        self._rnsps = None
        if self._has_data:
            self._init_blinding()

        # Initialize scale parameters
        self.scale_params = ScaleParameters(self.main_config["cosmo-fit type"])

        # Collect the analytically marginalized linear templates of all components
        self.marginalization = None
        if self._has_data:
            self.marginalization = AnalyticMarginalization(self)

        # initialize the models
        self.models = {}
        if self._has_data:
            for name, corr_item in self.corr_items.items():
                self.models[name] = Model(
                    corr_item, self.fiducial, self.scale_params, self.data[name]
                )

        # Read the monte carlo parameters
        self.mc_config = None
        if "monte carlo" in self.main_config:
            self.mc_config = {}
            config = self.main_config["monte carlo"]

            self.mc_config["params"] = {}
            mc_params = self.main_config["mc parameters"]
            for param, value in mc_params.items():
                self.mc_config["params"][param] = float(value)

            self.mc_config["sample"] = self._read_sample(config)

        # Get priors
        self.priors = {}
        if "priors" in self.main_config:
            self.priors = self._init_priors(self.main_config["priors"])
        if self.marginalization is not None:
            self.priors = self.marginalization.consume_priors(self.priors)
        if self.priors:
            for param in self.priors.keys():
                param_is_not_sampled = param not in self.sample_params["limits"]
                if self.mc_config is not None:
                    param_is_not_sampled &= param not in self.mc_config["sample"]["limits"]
                if param_is_not_sampled:
                    raise ValueError(
                        f"Prior specified for a parameter that is not sampled: {param}"
                    )
        self._check_blinded_priors()

        # Read the global covariance
        cov_scale = self.main_config["control"].getfloat("cov_scale", None)
        if global_cov_file is not None and global_cov_file:
            self.read_global_cov(global_cov_file, cov_scale)
            self._use_global_cov = True

        # Refuse model options that are inconsistent with the sampled/scanned parameters
        if self._has_data:
            interface_utils.check_metal_model_options(self)
            self._check_excluded_eft_coefficients()

        # Initialize the minimizer and the analysis objects
        if not self.sample_params["limits"]:
            self.minimizer = None
        else:
            self.minimizer = Minimizer(
                self.fit_objective, self.sample_params, **self.minimizer_options
            )
        self.analysis = Analysis(
            self.fit_objective,
            self.sample_params,
            self.main_config,
            self.corr_items,
            self.data,
            self.mc_config,
            self.global_cov,
        )

        # Check for analytic marginalization configuration
        # Marginalized coefficients are saved as derived parameters of a chain only
        # when they are computed at every likelihood evaluation.
        self.corr_num_marg_modes = dict.fromkeys(self.corr_items, 0)
        self.num_model_params = len(self.sample_params["limits"])
        if self._has_data:
            self.marginalization.validate_configuration()
            if self.marginalize_in_fit:
                self.corr_num_marg_modes = self.marginalization.num_coefficients

            # Marginalized coefficients other than small-scale modes count as model parameters
            self.num_model_params += self.marginalization.num_marginalized_model_parameters

        # Check for sampler
        self.run_sampler = False
        if "control" in self.main_config:
            self.run_sampler = self.main_config["control"].getboolean("run_sampler", False)
            self.sampler = self.main_config["control"].get("sampler", None)
            if self.run_sampler:
                if self.sampler not in ["Polychord", "PocoMC"]:
                    raise ValueError("Sampler not recognized. Please use Polychord or PocoMC.")
                if self.sampler not in self.main_config:
                    raise RuntimeError("run_sampler called, but no sampler config found")

        # Initialize the output object
        self.output = Output(
            self.main_config["output"],
            self.data,
            self.corr_items,
            self.analysis,
            self.percival_correction,
        )

        # Initialize the monte carlo flag
        self.monte_carlo = False

        # Terms of the [analytic marginalization] coefficients in the last chi2 evaluation:
        # the normalization of the marginal likelihood and its log det F part
        self._linear_log_normalization = 0.0
        self._linear_log_det = 0.0

        # Initialize vega plots
        self.plots = None
        if self._has_data:
            self.plots = VegaPlots(vega_data=self.data)

    def compute_model(self, params=None, run_init=True, direct_pk=None, marg_coeff=None):
        """Compute correlation function model using input parameters.

        Parameters
        ----------
        params : dict, optional
            Computation parameters, by default None
        run_init: boolean, optional
            Whether to run model.init() before computing the model, by default True
        direct_pk: 1D array or None, optional
            If not None, the full Pk (e.g. from CLASS/CAMB) to be used directly, by default None
        marg_coeff : dict, optional
            Analytically marginalized coefficients, as returned by ``chi2`` with
            ``return_marg_coeff``. If given, the model is computed with the marginalized
            coefficients set to zero and their template contribution is added, by default None

        Returns
        -------
        dict
            Dictionary of cf models for each component
        """
        # With coefficients, the model is the base model (marginalized coefficients set to
        # zero) plus the template contribution
        if marg_coeff is not None:
            params = self.marginalization.get_base_model_params(params)

        # Get computation parameters
        local_params = self._get_lcl_prms(params)

        # Go through each component and compute the model cf
        model_cf = {}
        if run_init:
            self.models = {}
        for name, corr_item in self.corr_items.items():
            if run_init:
                self.models[name] = Model(
                    corr_item, self.fiducial, self.scale_params, self.data[name]
                )

            if direct_pk is None:
                model_cf[name] = self.models[name].compute(
                    local_params, self.fiducial["pk_full"], self.fiducial["pk_smooth"]
                )
            else:
                model_cf[name] = self.models[name].compute_direct(local_params, direct_pk)

        if marg_coeff is not None:
            self.marginalization.add_templates(model_cf, marg_coeff, direct_pk is not None)

        return model_cf

    def chi2(self, params=None, direct_pk=None, return_marg_coeff=False):
        """Compute full chi2 for all components.

        Parameters
        ----------
        params : dict, optional
            Computation parameters, by default None
        direct_pk: 1D array or None, optional
            If not None, the full Pk (e.g. from CLASS/CAMB) to be used directly, by default None

        Returns
        -------
        float
            chi^2
        """
        assert self._has_data

        if direct_pk is not None:
            self.marginalization.check_direct_model()

        # Compute the model with all analytically marginalized coefficients set to zero,
        # and marginalize the [analytic marginalization] parameters for this model
        linear_solution = None
        try:
            base_params = self.marginalization.get_base_model_params(params)
            model_cf = self.compute_model(base_params, run_init=False, direct_pk=direct_pk)
            if self.marginalization.linear is not None:
                linear_solution = self.marginalization.linear.solve(model_cf)
        except utils.VegaModelError:
            self._linear_log_normalization = 0.0
            self._linear_log_det = 0.0

            if return_marg_coeff and self._random_marg_coeff is not None:
                return 1e100, self._random_marg_coeff
            elif return_marg_coeff:
                return 1e100, None
            else:
                return 1e100

        # Get the best-fit marginalized coefficients. The chi2 itself does not need
        # them: the covariance already contains the marginalization.
        if return_marg_coeff:
            marg_coeff = self.compute_marg_coeff(
                model_cf, direct_pk is not None, linear_solution=linear_solution
            )

            if self._random_marg_coeff is None:
                self._random_marg_coeff = marg_coeff

        # With [analytic marginalization] parameters, the chi2 at their best-fit values
        if linear_solution is not None:
            chi2 = linear_solution.chi2
            self._linear_log_normalization = linear_solution.log_normalization
            self._linear_log_det = linear_solution.log_det_normal_matrix

        # Compute chisq for the case where we use the global covariance
        elif self._use_global_cov:
            if self.monte_carlo:
                full_masked_data = self.analysis.current_mc_mock
            else:
                full_masked_data = np.concatenate(
                    [self.data[name].masked_data_vec for name in self.corr_items]
                )

            full_model = np.concatenate([model_cf[name] for name in self.corr_items])
            diff = full_masked_data - full_model[self.full_model_mask]
            chi2 = diff.T.dot(self.masked_global_invcov.dot(diff))

        # Compute chisq for the case where the correlations are independent
        else:
            chi2 = 0
            for name in self.corr_items:
                model_corr = model_cf[name][self.data[name].model_mask]
                if self.monte_carlo:
                    diff = self.data[name].masked_mc_mock - model_corr
                    chi2 += diff.T.dot(self.data[name].scaled_inv_masked_cov.dot(diff))
                else:
                    diff = self.data[name].masked_data_vec - model_corr
                    chi2 += diff.T.dot(self.data[name].inv_masked_cov.dot(diff))

        # Add priors
        chi2 += self.compute_prior_chi2(params)
        assert isinstance(chi2, float)

        if return_marg_coeff:
            return chi2, marg_coeff

        return chi2

    def log_lik(self, params=None, direct_pk=None, return_marg_coeff=False):
        """Compute full log likelihood for all components.

        Parameters
        ----------
        params : dict, optional
            Computation parameters, by default None
        direct_pk: 1D array or None, optional
            If not None, the full Pk (e.g. from CLASS/CAMB) to be used directly, by default None

        Returns
        -------
        float
            log Likelihood
        """
        assert self._has_data

        # Get the full chi2
        if return_marg_coeff:
            chi2, marg_coeff = self.chi2(params, direct_pk, return_marg_coeff)
        else:
            chi2 = self.chi2(params, direct_pk)

        # Compute the normalization for each component
        log_norm = 0
        for name in self.corr_items:
            log_norm -= 0.5 * self.data[name].data_size * np.log(2 * np.pi)

            if not self._use_global_cov:
                if self.monte_carlo:
                    log_norm -= 0.5 * self.data[name].scaled_log_cov_det
                else:
                    log_norm -= 0.5 * self.data[name].log_cov_det

        if self._use_global_cov:
            log_norm -= 0.5 * self.masked_global_log_cov_det

        # Integration over the [analytic marginalization] coefficients. Without log det F
        # (marginalization-log-det = False) this is the profile likelihood in them.
        if self.marginalization.linear is not None and self._likelihood_log_det:
            log_norm -= 0.5 * self._linear_log_normalization

        # Compute log lik
        log_lik = log_norm - 0.5 * chi2

        # Add priors normalization
        for prior in self.priors.values():
            log_lik += self._gaussian_lik_prior(prior[1])

        if return_marg_coeff and marg_coeff is not None:
            # Same order as the derived parameters of the samplers: sorted keys
            corr_names = sorted(marg_coeff.keys())
            if len(corr_names) > 1:
                marg_coeff_list = np.hstack([marg_coeff[corr] for corr in corr_names])
            elif len(corr_names) == 1:
                marg_coeff_list = marg_coeff[corr_names[0]]
            else:
                marg_coeff_list = np.array([])

            return log_lik, marg_coeff_list
        elif return_marg_coeff:
            return log_lik, None

        return log_lik

    def fit_objective(self, params=None, direct_pk=None):
        """Objective minimized by the fits: chi2, plus log det F of the marginal likelihood.

        Without ``[analytic marginalization]`` parameters this is the chi2. With them, the
        chi2 (data and priors at the best-fit linear coefficients) plus ``log det F``,
        F = T.T P T + Lambda being the Fisher matrix of the linear coefficients, i.e.
        -2 ln L of the marginal likelihood up to a constant (``marginalization-log-det =
        True``, the default in runs with EFT correlations). With
        ``marginalization-log-det = False`` (the default without EFT correlations, as in
        earlier versions) the term is dropped and the objective is the chi2 of the
        profile likelihood in the linear coefficients. F depends on the sampled parameters only through templates rebuilt
        at every evaluation (e.g. the EFT coefficients), so for fixed templates the two
        objectives differ by a constant.

        Parameters
        ----------
        params : dict, optional
            Computation parameters, by default None
        direct_pk : 1D array or None, optional
            Full P(k) used directly (see ``chi2``), by default None

        Returns
        -------
        float
            Objective value.
        """
        chi2 = self.chi2(params, direct_pk)
        if self.marginalization.linear is None or not self.marginalization_log_det:
            return chi2
        return chi2 + self._linear_log_det

    def compute_fit_statistics(self, params=None):
        """Terms of the objective and the linear coefficients at one point.

        Parameters
        ----------
        params : dict, optional
            Sampled parameters, by default None (the ``[parameters]`` values).

        Returns
        -------
        dict
            - ``chi2``: chi2 of the data plus both prior terms (the profile objective);
            - ``chi2_data``: chi2 of the data at the best-fit linear coefficients;
            - ``chi2_prior_linear``: Gaussian prior term of the ``[analytic
              marginalization]`` coefficients at their best-fit values;
            - ``chi2_prior_nonlinear``: prior term of the sampled parameters;
            - ``log_det_fisher``: log det F of the linear coefficients (0 without them);
            - ``num_effective_linear``: tr[(F - Lambda) inv(F)], the number of linear
              coefficients set by the data;
            - ``objective``: the minimized objective (``fit_objective``);
            - ``marginalization_log_det``: whether the objective includes log det F.
        """
        chi2 = self.chi2(params)
        chi2_prior_nonlinear = self.compute_prior_chi2(params)

        linear = self.marginalization.linear
        statistics = {
            "chi2": chi2,
            "chi2_data": chi2 - chi2_prior_nonlinear,
            "chi2_prior_linear": 0.0,
            "chi2_prior_nonlinear": chi2_prior_nonlinear,
            "log_det_fisher": 0.0,
            "num_effective_linear": 0.0,
            "objective": chi2,
            "marginalization_log_det": self.marginalization_log_det,
        }
        if linear is not None and linear.last_solution is not None and chi2 < 1e100:
            solution = linear.last_solution
            statistics["chi2_data"] = solution.data_chi2
            statistics["chi2_prior_linear"] = solution.prior_chi2
            statistics["log_det_fisher"] = solution.log_det_normal_matrix
            statistics["num_effective_linear"] = solution.num_effective
            if self.marginalization_log_det:
                statistics["objective"] = chi2 + solution.log_det_normal_matrix

        return statistics

    def _check_excluded_eft_coefficients(self):
        """Refuse sampling EFT coefficients that are fixed to zero in some correlation.

        Raises
        ------
        ValueError
            If a coefficient excluded from an EFT model (``bGamma3`` of the continuous
            tracers without ``eft-lya-bgamma3``) is sampled, scanned or Monte Carlo sampled.
        """
        varied = set(self.sample_params["limits"])
        if self.mc_config is not None:
            varied |= set(self.mc_config["sample"]["limits"])
        if "chi2 scan" in self.main_config:
            varied |= set(self.main_config["chi2 scan"])

        for name, model in self.models.items():
            excluded = set(getattr(model.Pk_core, "excluded_coefficients", ())) & varied
            if excluded:
                raise ValueError(
                    f"{sorted(excluded)} are fixed to zero in '{name}' (exact identity of the "
                    "forest cubic-bias templates) and cannot be varied. Set "
                    "'eft-lya-bgamma3 = True' in [model] to keep them."
                )

    def _get_lcl_prms(self, params=None):
        """Build a local copy of computation parameters, applying blinding if needed.

        Parameters
        ----------
        params : dict, optional
            Additional or override parameters to merge in, by default None

        Returns
        -------
        dict
            Combined computation parameters with blinding applied if active
        """
        local_params = copy.deepcopy(self.params)
        if params is not None:
            local_params |= params

        assert self._blind is not None, (
            "Blinding flag is not set. Call _init_blinding() before computing the model."
        )
        if self._rnsps is not None:
            assert self._blind, (
                "Blinding offsets (_rnsps) are set but blinding flag is False. "
                "This is an inconsistent state."
            )
            local_params = utils.apply_blinding(local_params, self._rnsps)

            # Enforce blinding
            for par in local_params:
                if par in utils.BLIND_FIXED_PARS:
                    local_params[par] = 1.0

        return local_params

    def compute_prior_chi2(self, params=None):
        """Compute the Gaussian prior chi2 contribution for all configured priors.

        Parameters
        ----------
        params : dict, optional
            Computation parameters to evaluate the priors at, by default None

        Returns
        -------
        float
            Sum of Gaussian chi2 contributions from all priors
        """
        local_params = self._get_lcl_prms(params)

        chi2 = 0
        for param, prior in self.priors.items():
            if param not in local_params:
                err_msg = (
                    "You have specified a prior for a parameter not in "
                    f"the model. Offending parameter: {param}"
                )
                assert param in local_params, err_msg
            chi2 += self._gaussian_chi2_prior(local_params[param], prior[0], prior[1])

        return chi2

    def get_fiducial_for_monte_carlo(self, print_func=print):
        """Compute the fiducial model used to generate Monte Carlo mocks.

        Optionally starts from an existing fit or runs a new minimization to
        set the template parameters before computing the fiducial model.

        Parameters
        ----------
        print_func : callable, optional
            Function used for log output, by default print

        Returns
        -------
        dict
            Fiducial model correlation functions keyed by component name
        """
        mc_params = self.mc_config["params"]
        mc_start_from_fit = self.main_config["control"].get("mc_start_from_fit", None)

        # Read existing fit and use the bestfit values for the MC template
        if mc_start_from_fit is not None:
            print_func(f"Reading input fit {mc_start_from_fit}")
            existing_fit = FitResults(utils.find_file(mc_start_from_fit))
            mc_params = existing_fit.params | existing_fit.marginalized_params | mc_params
            print_func(f"Set template parameters to {mc_params}.")

        # Do fit on input data and use the bestfit values for the MC template
        elif self.sample_params["limits"]:
            print_func("Running initial fit")
            # run compute_model once to initialize all the caches
            _ = self.compute_model(run_init=False)

            # Run minimizer
            self.minimize()

            # The fiducial includes the best-fit analytically marginalized coefficients
            mc_params = self.bestfit.values | self.bestfit_marginalized_values | mc_params
            print_func(f"Set template parameters to {mc_params}.")

        # Get fiducial model
        use_measured_fiducial = self.main_config["control"].getboolean(
            "use_measured_fiducial", False
        )
        if use_measured_fiducial:
            fiducial_model = {}
            for name in self.corr_items.keys():
                fiducial_path = self.main_config["control"].get(f"mc_fiducial_{name}")
                with fits.open(utils.find_file(fiducial_path)) as hdul:
                    fiducial_model[name] = hdul[1].data["DA"]
                assert fiducial_model[name].size == self.data[name].full_data_size, (
                    f"Input fiducial model size for {name} does not match data size"
                )

                fiducial_model[name] = fiducial_model[name][self.data[name].data_mask]
        else:
            use_full_pk = self.main_config["control"].getboolean("use_full_pk_for_mc", False)

            # The metal matrices of the estimator convention are built at initialization from
            # the [parameters] exponents. If the MC input uses other exponents, the mock input
            # model needs matrices built with them, while the fits to the mocks keep the
            # [parameters] matrices. The temporary models exist only for this computation.
            original_models = self.models
            try:
                mc_models = interface_utils.build_models_for_mc_exponents(
                    self, mc_params, print_func
                )
                if mc_models is not None:
                    self.models = mc_models

                if use_full_pk:
                    fiducial_model = self.compute_model(
                        mc_params, run_init=False, direct_pk=self.fiducial["pk_full"]
                    )
                else:
                    fiducial_model = self.compute_model(mc_params, run_init=False)
            finally:
                self.models = original_models
                for corr_item in self.corr_items.values():
                    corr_item.parameters = self.params

            for name in self.corr_items.keys():
                fiducial_model[name] = fiducial_model[name][self.data[name].model_mask]

        return fiducial_model

    def initialize_monte_carlo(self, scale=None, print_func=print):
        """Prepare all data objects with Monte Carlo mocks and reset the minimizer.

        Parameters
        ----------
        scale : float, optional
            Covariance rescaling factor for the mocks. Read from config if None, by default None
        print_func : callable, optional
            Function used for log output, by default print

        Returns
        -------
        dict
            Dictionary of mock data vectors keyed by component name
        """
        # Get the fiducial model
        fiducial_model = self.get_fiducial_for_monte_carlo(print_func)

        # Reset the minimizer
        sample_params = self.mc_config["sample"]
        self.minimizer = Minimizer(self.fit_objective, sample_params, **self.minimizer_options)

        # Check if we need to run a forecast and get the seed
        forecast = self.main_config["control"].getboolean("forecast", False)
        seed = self.main_config["control"].getint("mc_seed", 0)

        if self._use_global_cov:
            if scale is None and "global_cov_rescale" in self.main_config["control"]:
                scale = self.main_config["control"].getfloat("global_cov_rescale")

            mocks = self.analysis.create_global_monte_carlo(
                fiducial_model, seed=seed, scale=scale, forecast=forecast
            )
        else:
            mocks = self.analysis.create_monte_carlo_sim(
                fiducial_model, seed=seed, scale=scale, forecast=forecast
            )

        # Activate monte carlo mode
        self.monte_carlo = True

        return mocks

    def compute_marg_coeff(self, model_cf, direct=False, linear_solution=None):
        """Compute the best-fit coefficients for the marginalization templates.

        Parameters
        ----------
        model_cf : dict
            Model correlation functions keyed by component name, computed with the
            marginalized coefficients set to zero
        direct : bool, optional
            True if the model was computed directly from the full power spectrum,
            by default False
        linear_solution : LinearSolution, optional
            Solution of the [analytic marginalization] parameters for this model, if
            already computed, by default None

        Returns
        -------
        dict
            Best-fit template coefficients keyed by component name (only for components
            that have marginalization configured), and those of the
            [analytic marginalization] parameters under ``"linear"``
        """
        return self.marginalization.compute_coefficients(model_cf, direct, linear_solution)

    def minimize(self):
        """Minimize the chi2 over the sampled parameters."""
        if self.minimizer is None:
            print("No sampled parameters. Skipping minimization.")
            return

        self.minimizer.minimize()

        base_params = self.marginalization.get_base_model_params(self.minimizer.values)
        self.bestfit_model = self.compute_model(base_params, run_init=False)

        # Best-fit marginalized coefficients, solved jointly for all components
        all_bestfit_marg_coeff = self.compute_marg_coeff(self.bestfit_model)
        all_marg_coeff_errors = self.marginalization.get_coefficient_errors()
        linear = self.marginalization.linear

        # The [analytic marginalization] parameters enter the model of each correlation;
        # the per-correlation templates are accounted for by the covariance.
        self.bestfit_marginalized_values = {}
        self.minimizer.linear_coefficient_table = None
        if linear is not None:
            linear_coefficients = all_bestfit_marg_coeff[LINEAR_PARAMETERS_KEY]
            linear.add_templates(self.bestfit_model, linear_coefficients)
            self.bestfit_marginalized_values |= dict(zip(linear.names, linear_coefficients))
            self.minimizer.linear_coefficient_table = {
                "names": linear.names,
                "values": linear_coefficients,
                "errors": all_marg_coeff_errors[LINEAR_PARAMETERS_KEY],
                "correlations": [
                    ",".join(
                        name
                        for name, parameters in linear.component_parameters.items()
                        if parameter in parameters
                    )
                    for parameter in linear.names
                ],
            }

        self.total_data_size = 0
        self.bestfit_corr_stats = {}

        # Degrees of freedom. Each small-scale mode removes the information of one
        # fitted bin, so these modes are subtracted from the number of data points.
        # Other analytically marginalized coefficients count as model parameters.
        num_fitted_params = len(self.sample_params["limits"])
        num_other_marginalized = self.marginalization.num_other_coefficients
        if linear is not None:
            for name, parameters in linear.component_parameters.items():
                num_other_marginalized[name] += len(parameters)
        total_other_marginalized = self.marginalization.num_marginalized_model_parameters
        num_small_scale_modes = sum(self.data[name].num_marg_modes for name in self.corr_items)
        self.dof_counts = {
            "num_data_points": sum(self.data[name].data_size for name in self.corr_items),
            "num_fitted_params": num_fitted_params,
            "num_small_scale_modes": num_small_scale_modes,
            "num_other_marginalized": total_other_marginalized,
            "num_marginalized": num_small_scale_modes + total_other_marginalized,
        }
        self.num_model_params = num_fitted_params + self.dof_counts["num_other_marginalized"]
        self.minimizer.dof_counts = self.dof_counts

        print("\n----------------------------------------------------")
        for name in self.corr_items:
            corr_data = self.data[name]
            data_size = corr_data.effective_data_size
            self.total_data_size += data_size
            num_pars = num_fitted_params + num_other_marginalized[name]

            if self.monte_carlo and self._use_global_cov:
                diff = (
                    self.analysis.unpacked_mc_mock[name]
                    - self.bestfit_model[name][corr_data.model_mask]
                )
                print(
                    "Do not trust individual chi^2 values when using"
                    " the global covariance in Monte Carlo mode."
                )
                chisq = diff.T.dot(corr_data.inv_masked_cov.dot(diff))
            elif self.monte_carlo:
                diff = corr_data.masked_mc_mock - self.bestfit_model[name][corr_data.model_mask]
                chisq = diff.T.dot(corr_data.scaled_inv_masked_cov.dot(diff))
            else:
                diff = corr_data.masked_data_vec - self.bestfit_model[name][corr_data.model_mask]
                chisq = diff.T.dot(corr_data.inv_masked_cov.dot(diff))

            bestfit_marg_coeff = all_bestfit_marg_coeff.get(name)

            reduced_chisq = chisq / (data_size - num_pars)
            p_value = 1 - scipy.stats.chi2.cdf(chisq, data_size - num_pars)

            print(
                f"{name} chi^2/(ndata-nparam): {chisq:.1f}/({data_size}-{num_pars}) "
                f"= {reduced_chisq:.3f}, PTE={p_value:.2f}"
            )
            print("----------------------------------------------------")

            self.bestfit_corr_stats[name] = {
                "masked_size": data_size,
                "chisq": chisq,
                "reduced_chisq": reduced_chisq,
                "p_value": p_value,
                "bestfit_marg_coeff": bestfit_marg_coeff,
                "num_small_scale_modes": corr_data.num_marg_modes,
                "num_other_marginalized": num_other_marginalized[name],
            }
            if bestfit_marg_coeff is not None:
                # The model is evaluated with zero coefficients: these are their values
                component = self.marginalization.components[name]
                self.bestfit_corr_stats[name]["marg_coeff_table"] = {
                    "names": component.coefficient_ids,
                    "values": bestfit_marg_coeff,
                    "errors": all_marg_coeff_errors[name],
                }
                for coefficient_id, value in zip(component.coefficient_ids, bestfit_marg_coeff):
                    if not coefficient_id.startswith("small-scale"):
                        self.bestfit_marginalized_values[coefficient_id] = value

        # The individual chi2 values above use the model without the contribution of the
        # per-correlation templates, as the covariance already accounts for it.
        per_correlation_coeff = {
            name: coeff
            for name, coeff in all_bestfit_marg_coeff.items()
            if name != LINEAR_PARAMETERS_KEY
        }
        self.marginalization.add_templates(self.bestfit_model, per_correlation_coeff)

        # Terms of the objective at the best fit. The chi2 (data and priors at the
        # best-fit linear coefficients) defines the goodness of fit; with the marginal
        # objective it differs from the minimized value by log det F.
        self.fit_statistics = self.compute_fit_statistics(self.minimizer.values)
        self.fit_statistics["num_migrad_restarts"] = self.minimizer.num_restarts
        self.minimizer.fit_statistics = self.fit_statistics

        num_pars = self.num_model_params
        self.chisq = self.fit_statistics["chi2"]
        self.reduced_chisq = self.chisq / (self.total_data_size - num_pars)
        self.p_value = 1 - scipy.stats.chi2.cdf(self.chisq, self.total_data_size - num_pars)
        self.minimizer.p_value = self.p_value
        print(
            f"Total chi^2/(ndata-nparam): {self.chisq:.1f}/({self.total_data_size}-{num_pars}) "
            f"= {self.reduced_chisq:.3f}, PTE={self.p_value:.2f}"
        )
        print(
            f"Data points: {self.dof_counts['num_data_points']}, "
            f"small-scale modes: {self.dof_counts['num_small_scale_modes']}, "
            f"fitted parameters: {num_fitted_params}, "
            f"other marginalized parameters: {self.dof_counts['num_other_marginalized']}"
        )
        if linear is not None:
            statistics = self.fit_statistics
            objective_name = "marginal" if self.marginalization_log_det else "profile"
            print(
                f"chi^2 data: {statistics['chi2_data']:.3f}, prior (linear): "
                f"{statistics['chi2_prior_linear']:.3f}, prior (non-linear): "
                f"{statistics['chi2_prior_nonlinear']:.3f}, log det F: "
                f"{statistics['log_det_fisher']:.3f}, N_eff (linear): "
                f"{statistics['num_effective_linear']:.2f}, {objective_name} objective: "
                f"{statistics['objective']:.3f}"
            )
            print(
                "Errors of the linear coefficients are conditional on the best-fit values "
                "of the sampled parameters."
            )
        print("----------------------------------------------------\n")

        if self.percival_correction != 1.0:
            print(f"Percival correction factor: {self.percival_correction:.3f}")
            print("Note that the Percival correction has to be manually applied.")

        if not self.minimizer.fmin.is_valid:
            print("Invalid fit!!! Check data, covariance, model and priors.")

    @property
    def percival_correction(self):
        """Percival correction for the estimated parameter covariance.
        Calculated only if using a global covariance with Hartlap correction.
        Otherwise it is one.

        Returns
        -------
        float
        """
        return self._percival_corr

    @property
    def bestfit(self):
        """Access the bestfit results from iminuit.

        Returns
        -------
        Minimizer
            Returns the Minimizer class which stores the bestfit values
        """
        return self.minimizer

    @staticmethod
    def read_linear_cosmology(fiducial_config, uses_eft=False):
        """Read the inputs of the fiducial linear cosmology from the [fiducial] section.

        The FITS template (``filename``) provides the columns ``K`` [h/Mpc], ``PK`` and the
        no-wiggle column selected with ``no-wiggle-column`` [(Mpc/h)^3]. Its default is
        ``PKNW`` (the discrete-sine-transform no-wiggle spectrum of the eftkernels templates)
        when any correlation uses the one-loop EFT model, and ``PKSB`` (the Kirkby et al. 2013
        sideband spectrum) otherwise. ``PKSB`` is negative below about 1e-3 h/Mpc, which the
        EFT backend does not accept. In runs mixing EFT and other correlations, the selected
        column is used by all of them.
        and the header keywords ``ZREF``, ``OM``, ``OL``, ``DM`` and ``DH`` [Mpc/h]. The
        optional keywords ``F_ZREF`` (growth rate at ZREF), ``SIGMA8_ZREF`` and ``RDRAG``
        [Mpc] (converted to Mpc/h with h = ``H0`` / 100) are read when present; templates
        without them remain valid, and the models that need them check that they are set.
        The options ``growth-rate``, ``sigma8`` and ``rd-mpc-h`` of [fiducial] override
        (or supply) these three values.

        Parameters
        ----------
        fiducial_config : configparser.SectionProxy
            [fiducial] section of the main config.
        uses_eft : bool, optional
            Whether any correlation of the run uses the one-loop EFT model
            (``power-spectrum = eft1loop``); sets the default no-wiggle column. Default False.

        Returns
        -------
        LinearCosmology
            The fiducial linear cosmology; install it with :meth:`set_linear_cosmology`.

        Raises
        ------
        ValueError
            If the selected no-wiggle column is not in the template, or if ``RDRAG`` is
            present without ``H0``.
        """
        # First check the path and replace with the right model if necessary
        path = fiducial_config.get("filename")
        path = utils.find_file(os.path.expandvars(path))
        print("INFO: reading input Pk {}".format(path))

        default_no_wiggle_column = "PKNW" if uses_eft else "PKSB"
        no_wiggle_column = fiducial_config.get("no-wiggle-column", default_no_wiggle_column)

        with fits.open(path) as hdul:
            header = hdul[1].header
            columns = hdul[1].columns.names
            if no_wiggle_column not in columns:
                raise ValueError(
                    f"no-wiggle-column = {no_wiggle_column} in [fiducial] (default "
                    f"{default_no_wiggle_column}), but the template {path} has the columns "
                    f"{columns}. Templates for the EFT model are made with eftkernels' "
                    "make_template."
                )

            k = hdul[1].data["K"]
            pk_linear = hdul[1].data["PK"]
            pk_no_wiggle = hdul[1].data[no_wiggle_column]

            # Optional keywords, needed only by the one-loop EFT backend
            growth_rate = header.get("F_ZREF")
            sigma8 = header.get("SIGMA8_ZREF")
            rd_mpc_h = None
            if "RDRAG" in header:
                if "H0" not in header:
                    raise ValueError(
                        f"The template {path} has RDRAG but no H0 to convert it to Mpc/h. "
                        "Give rd-mpc-h in [fiducial]."
                    )
                rd_mpc_h = header["RDRAG"] * header["H0"] / 100

            z_fid = header["ZREF"]
            Omega_m = header["OM"]
            Omega_de = header["OL"]
            DM = header["DM"]
            DH = header["DH"]

        # Overrides of the optional quantities from [fiducial]
        growth_rate = fiducial_config.getfloat("growth-rate", growth_rate)
        sigma8 = fiducial_config.getfloat("sigma8", sigma8)
        rd_mpc_h = fiducial_config.getfloat("rd-mpc-h", rd_mpc_h)

        return LinearCosmology(
            k=k,
            pk_linear=pk_linear,
            pk_no_wiggle=pk_no_wiggle,
            z_fid=z_fid,
            Omega_m=Omega_m,
            Omega_de=Omega_de,
            DM=DM,
            DH=DH,
            growth_rate=growth_rate,
            sigma8=sigma8,
            rd_mpc_h=rd_mpc_h,
        )

    @property
    def linear_cosmology(self):
        """LinearCosmology: the installed fiducial linear cosmology (read only)."""
        return get_linear_cosmology(self.fiducial)

    def set_linear_cosmology(self, linear_cosmology):
        """Install the fiducial linear cosmology and rebuild everything derived from it.

        This is the single entry point for the linear cosmology of a run. It is called once
        at initialization with the cosmology read from [fiducial]; it must be called again
        (with a new :class:`vega.linear_cosmology.LinearCosmology`, e.g. from
        ``dataclasses.replace``) whenever the cosmology changes, e.g. for direct sampling of
        cosmological parameters. Editing the ``fiducial`` dictionary directly is refused by
        the models.

        It sets:

        - the ``fiducial`` dictionary entries ``k``, ``pk_full``, ``pk_smooth``,
          ``z_fiducial``, ``Omega_m``, ``Omega_de``, ``DM``, ``DH``, ``growth_rate``,
          ``sigma8``, ``rd_mpc_h`` (absent if None) and ``linear_cosmology`` (the object),
          and ``linear_power_z_eff``, the
          :class:`vega.linear_cosmology.LinearPowerAtRedshift` at z_eff (P_lin, P_nw,
          sigma8 rescaled with Vega's growth function, the fiducial f anchored to the
          template f, and r_d), the input of models computed at z_eff;
        - in every existing model (``Model.set_linear_cosmology``), for the core and the
          metal correlations: the Einstein-de Sitter-rescaled P_lin(z_eff) of the Arinyo
          model (``PowerSpectrum._pk_fid``, with its cache of D_NL reset), the per-bin
          growth D^2(z) / D^2(z_norm) (``CorrelationFunction.xi_growth``), the data-template
          AP correction (``_ap_dt``, ``_at_dt``), the fiducial growth rate of the metal terms
          (``Metals.growth_rate``) and the frozen fast-metal shapes (caches emptied, so they
          are recomputed at the next evaluation); for ``power-spectrum = eft1loop``, the
          eftkernels loop templates, growth decomposition and IR displacements at z_eff
          (``EFTPowerSpectrum.set_linear_cosmology``).

        The ``growth_rate`` parameter is not changed: with ``use_template_growth_rate`` it
        keeps the fiducial f of the cosmology read at initialization.

        Models created later (``compute_model(run_init=True)``) take these quantities from
        the installed cosmology. Not rebuilt: the k grid of existing models (a different
        grid raises an error; recreate the models with ``compute_model(run_init=True)``)
        and the new-metal matrices, whose growth factor uses Omega_m and Omega_de (a
        different background raises an error in ``Metals.set_linear_cosmology``).

        Parameters
        ----------
        linear_cosmology : vega.linear_cosmology.LinearCosmology
            The fiducial linear cosmology.
        """
        # Mirror the inputs in the fiducial dictionary, removing stale entries first
        for key in FIDUCIAL_DICT_KEYS:
            self.fiducial.pop(key, None)
        self.fiducial.update(linear_cosmology.fiducial_entries())

        # Linear-theory quantities at the effective redshift (for models computed at z_eff)
        self.fiducial["linear_power_z_eff"] = linear_cosmology.at_redshift(self.fiducial["z_eff"])

        # Rebuild the derived state of the existing models
        for model in self.models.values():
            model.set_linear_cosmology(linear_cosmology)

    def _check_eft_linear_cosmology(self, linear_cosmology):
        """Check that the fiducial cosmology has the inputs of the EFT model.

        The one-loop EFT model needs the fiducial growth rate (loop templates and IR
        resummation) and the sound horizon (IR resummation). They must come from the
        template header (``F_ZREF``, ``RDRAG``) or from the ``[fiducial]`` options
        ``growth-rate`` and ``rd-mpc-h``; the ``[parameters]`` growth rate is never used as
        the fiducial f of the EFT model.

        Parameters
        ----------
        linear_cosmology : vega.linear_cosmology.LinearCosmology
            Fiducial linear cosmology read from ``[fiducial]``.

        Raises
        ------
        ValueError
            If the fiducial growth rate or the sound horizon is unknown.
        """
        missing = []
        if linear_cosmology.growth_rate is None:
            missing.append(
                "the growth rate (template keyword F_ZREF or [fiducial] growth-rate, f at the "
                "template redshift)"
            )
        if linear_cosmology.rd_mpc_h is None:
            missing.append(
                "the sound horizon (template keywords RDRAG and H0, or [fiducial] rd-mpc-h in "
                "Mpc/h)"
            )
        if missing:
            raise ValueError(
                f"The eft1loop correlations {self.eft_correlations} need {' and '.join(missing)}."
            )

    @staticmethod
    def _read_parameters(corr_items, parameters_config):
        """Read computation parameters.

        If a parameter is specified multiple times,
        the parameters in the main config file have priority.

        Parameters
        ----------
        corr_items : dict
            Dictionary of correlation items
        parameters_config : ConfigParser
            parameters section from main config

        Returns
        -------
        dict
            Computation parameters
        """
        params = {}

        # First get the parameters from each component config
        for corr_item in corr_items.values():
            if "parameters" in corr_item.config:
                for param, value in corr_item.config.items("parameters"):
                    params[param] = float(value)

        # Next get the parameters in the main config
        for param, value in parameters_config.items():
            params[param] = float(value)

        return params

    def _read_sample(self, sample_config):
        """Read sample parameters.

        These must be of the form:

        param = min max / for sampler only
        or
        param = min max val err / for both sampler and fitter.

        Fitter accepts None for min/max, but the sampler does not.

        Parameters
        ----------
        sample_config : ConfigParser
            sample section from main config

        Returns
        -------
        dict
            Config for the sampled parameters
        """
        # Initialize the dictionaries we need
        sample_params = {}
        sample_params["limits"] = {}
        sample_params["values"] = {}
        sample_params["errors"] = {}
        sample_params["fix"] = {}

        default_values = get_default_values()

        def check_param(param):
            if param not in default_values:
                raise ValueError(
                    "Default values not found for: %s. Please add"
                    " them to default_values.txt, or provide the"
                    " full sampling specification." % param
                )

        for param, values in sample_config.items():
            if param not in self.params:
                print(
                    "Warning: You tried sampling the parameter: %s."
                    " As this parameter was not specified under"
                    " [parameters], it will be skipped." % param
                )
                continue

            values_list = values.split()

            # Get the prior limits
            # ! Sampler needs actual values (no None)
            if len(values_list) > 1:
                lower_limit = None
                upper_limit = None
                if values_list[0] != "None":
                    lower_limit = float(values_list[0])
                if values_list[1] != "None":
                    upper_limit = float(values_list[1])
                sample_params["limits"][param] = (lower_limit, upper_limit)
            else:
                if values_list[0] not in ["True", "true", "t", "y", "yes"]:
                    continue
                check_param(param)
                sample_params["limits"][param] = default_values[param]["limits"]

            # Get the values and errors for the fitter
            if len(values_list) > 2:
                sample_params["values"][param] = float(values_list[2])
            else:
                check_param(param)
                sample_params["values"][param] = self.params[param]

            if len(values_list) > 3:
                assert len(values_list) == 4
                sample_params["errors"][param] = float(values_list[3])
            else:
                check_param(param)
                sample_params["errors"][param] = default_values[param]["error"]

            # Populate the fix values
            sample_params["fix"][param] = False

        return sample_params

    @staticmethod
    def _gaussian_chi2_prior(value, mean, sigma):
        return (value - mean) ** 2 / sigma**2

    @staticmethod
    def _gaussian_lik_prior(sigma):
        return -0.5 * np.log(2 * np.pi) - np.log(sigma)

    @staticmethod
    def _init_priors(prior_config):
        """Initialize the priors. Only gaussian priors are currently supported

        Parameters
        ----------
        prior_config : ConfigParser
            priors section from main config

        Returns
        -------
        dict
            Dictionary of priors (mean, sigma) with the keys as parameter names
        """
        prior_dict = {}
        for param, prior in prior_config.items():
            prior_list = prior.split()
            if len(prior_list) != 3:
                raise ValueError(
                    'Prior configuration must have the format: "<param> = gaussian <mean> <sigma>"'
                )
            if prior_list[0] not in ["gaussian", "Gaussian"]:
                raise ValueError("Only gaussian priors are supported.")

            prior_dict[param] = np.array(prior_list[1:]).astype(float)

        return prior_dict

    def _init_blinding(self):
        """Initialize parameter blinding for the active data strategy.

        Returns
        -------
        None
            Sets the blinding flag and requests offsets for protected sampled
            parameters. CIV BAO parameters are protected only by
            ``desi_dr3_civ``. Full-shape offsets (``phi_smooth``,
            ``growth_rate``, ``alpha_smooth`` and ``alpha_smooth_<tracer1>x<tracer2>``)
            are requested only for sampled parameters, so fixed parameters keep
            their configured values and the model is unchanged. Once offsets are
            loaded, the parameters in ``utils.BLIND_FIXED_PARS`` are evaluated at
            1 (see ``_get_lcl_prms``), so a fixed value other than 1 is rejected
            rather than silently replaced.

        Raises
        ------
        ValueError
            If active data strategies differ, protected parameters must be
            fixed (including ``phi``, ``aiso``, ``epsilon`` and ``aap`` under
            ``desi_dr3_civ``), BAO and full-shape parameters are blinded
            together, the RSD parametrisation of a discrete tracer bypasses
            the growth-rate offset (see ``_check_blind_rsd_parametrisation``),
            a parameter in ``utils.BLIND_FIXED_PARS`` is fixed to a value other
            than 1 while offsets are applied, or the required parameter-blinding
            file is unavailable.
        """
        blinding_strat = None
        for data_obj in self.data.values():
            if data_obj.blind:
                self._blind = True

                if blinding_strat is None:
                    blinding_strat = data_obj.blinding_strat
                elif blinding_strat != data_obj.blinding_strat:
                    raise ValueError("Different blinding strategies found in the data sets.")

        if not self._blind:
            return

        blind_pars = []
        for par in self.sample_params["limits"].keys():
            if par in utils.BLIND_FIXED_PARS:
                raise ValueError(f"Running on blind data, parameter {par} must be fixed.")

            # The CIV correlation is not blinded, so BAO parametrisations other
            # than ap/at/alpha would expose the BAO measurement
            if blinding_strat == "desi_dr3_civ" and par in utils.CIV_BLIND_FIXED_PARS:
                raise ValueError(
                    f"Running on desi_dr3_civ blind data, parameter {par} must be fixed. "
                    "Use the ap_at parametrisation."
                )

            # alpha_smooth_<tracer1>x<tracer2> parameters share the alpha_smooth offset
            blinding_key = utils.get_blinding_key(par)
            if blinding_key not in utils.VEGA_BLINDED_PARS:
                continue

            if blinding_key in utils.BAO_BLINDED_PARS and blinding_strat != "desi_dr3_civ":
                continue

            tracers = utils.VEGA_BLINDED_PARS[blinding_key]
            if any([corr.check_if_blind_corr(tracers) for corr in self.corr_items.values()]):
                blind_pars += [par]

        # Full-shape offsets are requested, so growth_rate must enter every discrete tracer
        is_full_shape_blind = any(
            utils.get_blinding_key(par) in utils.FULL_SHAPE_BLINDED_PARS for par in blind_pars
        )
        self._check_blind_rsd_parametrisation(is_full_shape_blind)

        if len(blind_pars) > 0:
            self._rnsps = utils.get_blinding(blind_pars, blinding_strat)

        # With offsets applied, _get_lcl_prms evaluates these parameters at 1
        if self._rnsps is not None:
            for par in utils.BLIND_FIXED_PARS:
                if par in self.params and self.params[par] != 1.0:
                    raise ValueError(
                        f"Running on blind data with {par} = {self.params[par]}. Blinded fits "
                        f"evaluate {par} at 1; set it to 1 or remove it from [parameters]."
                    )

    def _check_blind_rsd_parametrisation(self, is_full_shape_blind):
        """Reject RSD parametrisations of discrete tracers that bypass growth-rate blinding.

        For a discrete tracer with velocity bias b_eta = 1 the model uses
        beta = b_eta * f / b, so the cross-correlation constrains
        b * beta = b_eta * f. A sampled beta is used as given
        (``utils._tracer_bias_beta``), so ``growth_rate`` and its offset never
        enter the terms of that tracer, and b * beta is an unblinded measurement
        of f whether or not bias is also sampled. Sampling bias_eta together with
        growth_rate fixed likewise measures f without the offset. Sampling
        bias_eta is rejected even when growth_rate is sampled, since the fit then
        constrains b_eta * (f + offset) and a second run with b_eta fixed
        recovers the offset.

        In blind full-shape fits a fixed beta (set in ``[parameters]``) is also
        rejected: it is likewise used as given, so the blinded ``growth_rate``
        does not enter the terms of that tracer and its RSD amplitude b * beta
        follows the sampled bias instead of f.

        Discrete tracers are the tracers of the correlation items that are
        listed in ``utils.VELOCITY_BIAS_FIXED_TRACERS`` or have type
        ``discrete``; tracers absent from the fit are not checked.

        Parameters
        ----------
        is_full_shape_blind : bool
            Whether full-shape offsets are requested, i.e. whether ``growth_rate``,
            ``phi_smooth``, ``alpha_smooth`` or ``alpha_smooth_<tracer1>x<tracer2>``
            is sampled on blind data.

        Raises
        ------
        ValueError
            If beta or bias_eta of a discrete tracer is sampled, or, in blind
            full-shape fits, if beta of a discrete tracer is fixed.
        """
        discrete_tracers = set()
        for corr in self.corr_items.values():
            for tracer in (corr.tracer1, corr.tracer2):
                is_velocity_bias_fixed = tracer["name"] in utils.VELOCITY_BIAS_FIXED_TRACERS
                if is_velocity_bias_fixed or tracer.get("type") == "discrete":
                    discrete_tracers.add(tracer["name"])

        sampled_pars = self.sample_params["limits"]
        for tracer in sorted(discrete_tracers):
            if f"bias_eta_{tracer}" in sampled_pars:
                raise ValueError(
                    f"Running on blind data and sampling bias_eta_{tracer}. The velocity bias "
                    "of discrete tracers must be fixed; sample bias and growth_rate instead."
                )

            if f"beta_{tracer}" in sampled_pars:
                raise ValueError(
                    f"Running on blind data and sampling beta_{tracer}. The RSD parameter of "
                    "discrete tracers must follow from growth_rate; sample bias and fix "
                    "bias_eta instead."
                )

            if is_full_shape_blind and f"beta_{tracer}" in self.params:
                raise ValueError(
                    f"Running a blind full-shape fit with beta_{tracer} fixed. The RSD parameter "
                    "of discrete tracers must follow from growth_rate; remove beta_"
                    f"{tracer} from [parameters] and set bias_{tracer} and bias_eta_{tracer}."
                )

    def _check_blinded_priors(self):
        """Reject Gaussian priors on parameters that receive blinding offsets.

        Priors are evaluated on the shifted parameters (sampled value plus
        offset), so a prior centred at mu pulls the sampled posterior towards
        mu minus the offset. Comparing runs with and without such a prior, or a
        prior that dominates the data, would reveal the offset.

        Raises
        ------
        ValueError
            If a prior is set on any parameter with a blinding offset.
        """
        if self._rnsps is None:
            return

        blinded_priors = [par for par in self.priors if par in self._rnsps]
        if len(blinded_priors) > 0:
            raise ValueError(
                f"Running on blind data with priors on blinded parameters {blinded_priors}. "
                "Remove these priors from [priors]."
            )

    def read_global_cov(self, global_cov_file, scale=None):
        """Read the joint covariance matrix from file and prepare it for chi2 computation.

        Parameters
        ----------
        global_cov_file : str
            Path to the fits file containing the global covariance matrix
        scale : float, optional
            Rescaling factor applied to the covariance, by default None
        """
        print(f"INFO: Reading global covariance from {global_cov_file}")
        with fits.open(utils.find_file(global_cov_file)) as hdul:
            if self.apply_global_hartlap:
                nsamples = hdul[1].header["NSAMPLES"]
            self.global_cov = hdul[1].data["COV"]
            hdr = hdul[1].header

            # Validate direct-multipole components against provenance stored by
            # lyatools/scripts/build_global_cov3x2.py.  The header records NELL
            # (number of multipoles in the QSO auto block) and SMIN/SMAX
            # (separation cuts), so we can catch mismatches before reaching the
            # chi2 computation.
            nell_cov = hdr.get("NELL", None)
            if nell_cov is not None:
                for name, data_obj in self.data.items():
                    if not data_obj.is_direct_multipoles:
                        continue
                    if data_obj.nells > nell_cov:
                        raise ValueError(
                            f"Component '{name}' requests {data_obj.nells} "
                            f"multipoles (ells={data_obj.ells_to_model}) but the "
                            f"global covariance file only contains {nell_cov}. "
                            f"Re-run lyatools/scripts/build_global_cov3x2.py with "
                            f"--n-multipoles "
                            f"{data_obj.nells} or reduce model_multipoles in the "
                            f"component config."
                        )

        if scale is not None:
            print("Rescaling covariance by a factor of: ", scale)
            self.global_cov *= scale
        self._use_global_cov = True

        self.full_data_mask = []
        self.full_model_mask = []
        for name in self.corr_items:
            data_obj = self.data[name]
            self.full_model_mask.append(data_obj.model_mask)

            if data_obj.is_direct_multipoles and nell_cov is not None:
                # The external global covariance stores the FULL, uncut QSO auto
                # multipole block for this component: nell_cov ell-blocks, each
                # spanning the full set of s-bins (n_s_full).  The per-component data
                # vector, by contrast, is already restricted to the fitted ells
                # and the [s-min, s-max) cut.  Build a boolean mask over the full
                # block that selects exactly the fitted (ell, s) bins, in the
                # same ell-major / ascending-s order as masked_data_vec, so that
                # compute_masked_invcov picks the right global-cov rows/cols.
                if nell_cov != data_obj._mp_n_ells_file:
                    raise ValueError(
                        f"Component '{name}': global covariance NELL={nell_cov} "
                        f"does not match the {data_obj._mp_n_ells_file} multipoles "
                        f"in the data file. Rebuild the global covariance with "
                        f"lyatools/scripts/build_global_cov3x2.py and "
                        f"--n-multipoles {data_obj._mp_n_ells_file}."
                    )
                n_s_full = data_obj._mp_n_s_full
                s_cut = data_obj._mp_full_s_mask  # (n_s_full,) bool
                n_cov_block = nell_cov * n_s_full
                cov_block_mask = np.zeros(n_cov_block, dtype=bool)
                for ell_i in data_obj._mp_ell_file_indices:
                    cov_block_mask[ell_i * n_s_full : (ell_i + 1) * n_s_full] = s_cut
                self.full_data_mask.append(cov_block_mask)
            else:
                self.full_data_mask.append(data_obj.data_mask)

        # Convert to multipoles if any forest component uses the 2D-r,mu→multipoles path.
        # Components with is_direct_multipoles=True already have their covariance block
        # in multipole space (from a RascalC or mock-stack covariance), so no
        # transformation is needed for them.
        needs_transform = any(
            self.data[name].use_multipoles and not self.data[name].is_direct_multipoles
            for name in self.corr_items
        )
        if needs_transform:
            G = np.full((len(self.corr_items), len(self.corr_items)), None)
            for i, name in enumerate(self.corr_items):
                data_obj = self.data[name]
                if data_obj.use_multipoles and not data_obj.is_direct_multipoles:
                    G[i, i] = data_obj._multipole_matrix
                else:
                    G[i, i] = eye_array(data_obj.full_data_size)
            G = block_array(G, format="csr")
            self.global_cov = G.dot(G.dot(self.global_cov).T).T

        self.full_data_mask = np.concatenate(self.full_data_mask)
        self.full_model_mask = np.concatenate(self.full_model_mask)

        if self.full_data_mask.size != self.global_cov.shape[0]:
            raise ValueError(
                f"Global covariance dimension ({self.global_cov.shape[0]}) does "
                f"not match the total data layout ({self.full_data_mask.size}). "
                f"Check that the global-cov file was built with the same "
                f"components, multipoles (NELL), and full (uncut) s-grid as the "
                f"data files."
            )

        if self.apply_global_hartlap:
            ndata = np.sum(self.full_data_mask)
            hartlap = (nsamples - 1) / (nsamples - ndata - 2)
            # Analytically marginalized coefficients other than the small-scale
            # modes are fitted parameters of the model as well
            num_model_params = len(self.sample_params["limits"])
            if self.marginalization is not None:
                num_model_params += self.marginalization.num_marginalized_model_parameters
            self._percival_corr = utils.percival_correction(nsamples, ndata, num_model_params)
            print(
                f"Applying global Hartlap factor: C x {hartlap:.2f}. "
                f"Percival correction is {self._percival_corr:.2f}. "
                "This needs to be manually applied to the parameter cov.!"
            )

            if hartlap <= 0:
                raise ValueError("Hartlap factor is non-positive.")
            if hartlap > 1.1:
                print(f"Warning: Large Hartlap correction: {hartlap:.2f}")

            self.global_cov *= hartlap

        # Marginalize the linear templates that have a Gaussian prior. This only
        # updates the covariance matrix; a more stable inversion can be achieved
        # through Woodbury, but requires handling masked pixels without removing
        # them from cov.
        if self.marginalization is not None:
            self.marginalization.update_global_covariance()

        if self.low_mem_mode:
            masked_cov = self.global_cov[:, self.full_data_mask]
            masked_cov = masked_cov[self.full_data_mask, :]
            del self.global_cov

            self.masked_global_log_cov_det = np.linalg.slogdet(masked_cov)[1]
            self.masked_global_invcov = np.linalg.inv(masked_cov)
            del masked_cov
        else:
            self.masked_global_invcov = utils.compute_masked_invcov(
                self.global_cov, self.full_data_mask
            )
            self.masked_global_log_cov_det = utils.compute_log_cov_det(
                self.global_cov, self.full_data_mask
            )

        # Marginalize the linear templates that have a flat prior
        if self.marginalization is not None:
            self.marginalization.project_global_precision()

    def compute_sensitivity(self, nominal=None, frac=0.1, verbose=True):
        """Compute the model sensitivity to each floating parameter.

        Thin wrapper around ``vega.interface_utils.compute_sensitivity``, which describes the
        method in detail. The results are stored in ``self.sensitivity`` (keys ``nominal``,
        ``partials`` and ``fisher``).

        Parameters
        ----------
        nominal : dict or None
            Dictionary of (value, error) tuples for each floating parameter. Uses the results
            of the last call to minimize when None, or raises a RuntimeError when minimize
            has not yet been called.
        frac : float
            Estimate partial derivatives of the model using central finite differences
            at value +/- frac * error for each floating parameter.
        verbose : bool
            Print progress of the computation when True.
        """
        interface_utils.compute_sensitivity(self, nominal=nominal, frac=frac, verbose=verbose)
