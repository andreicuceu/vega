import copy
import time
from sys import stdout

import iminuit

# Default maximum number of MIGRAD + HESSE restarts (option migrad-max-restarts of [control])
# in runs with one-loop EFT correlations. A restart costs one HESSE call when the first
# minimum is already valid, and is repeated only while the minimum is invalid or the EDM of
# the HESSE covariance is above the goal. Runs without EFT correlations keep the single
# MIGRAD run of earlier versions (0) unless the option is set, so that their results and
# errors are unchanged.
DEFAULT_MAX_RESTARTS = 2

# Maximum number of function calls of one MIGRAD run
MIGRAD_MAX_CALLS = 100000


def read_minimizer_options(control_config, uses_eft=False):
    """Read the minimizer options of the ``[control]`` section.

    Parameters
    ----------
    control_config : configparser.SectionProxy or None
        ``[control]`` section of the main config.
    uses_eft : bool, optional
        Whether the run has one-loop EFT correlations, which sets the default number of
        restarts: ``DEFAULT_MAX_RESTARTS`` with EFT correlations, 0 otherwise. Default False.

    Returns
    -------
    dict
        Keyword arguments of :class:`Minimizer`: ``max_restarts`` from
        ``migrad-max-restarts`` (0 is the single MIGRAD run without HESSE of earlier
        versions).

    Raises
    ------
    ValueError
        If the number of restarts is negative.
    """
    default_restarts = DEFAULT_MAX_RESTARTS if uses_eft else 0
    max_restarts = default_restarts
    if control_config is not None:
        max_restarts = control_config.getint("migrad-max-restarts", default_restarts)
    if max_restarts < 0:
        raise ValueError(f"migrad-max-restarts must be >= 0, got {max_restarts}.")
    return {"max_restarts": max_restarts}


def needs_restart(fmin):
    """Whether a MIGRAD minimum should be refined by another MIGRAD + HESSE run.

    Parameters
    ----------
    fmin : iminuit.util.FMin
        State of the minimum, after HESSE.

    Returns
    -------
    bool
        True if the minimum is invalid or its estimated distance to the minimum (EDM,
        computed by HESSE from the full second-derivative matrix) is above the goal.
    """
    return (not fmin.is_valid) or fmin.edm > fmin.edm_goal


class Minimizer:
    """Class for handling the interface to the minimizer."""

    def __init__(self, chi2_func, sample_params, max_restarts=0, max_calls=MIGRAD_MAX_CALLS):
        """

        Parameters
        ----------
        chi2_func : function
            Function that takes dictionary of params and returns the objective to
            minimize (chi^2, or -2 ln L of the marginal likelihood)
        sample_params : dict
            Dictionary with the sample params config
        max_restarts : int, optional
            Maximum number of restarts of MIGRAD + HESSE (see :meth:`minimize`). With 0
            (default), one MIGRAD run and no HESSE, as in earlier versions. Vega reads it
            from ``migrad-max-restarts`` in ``[control]`` (:func:`read_minimizer_options`).
        max_calls : int, optional
            Maximum number of function calls of each MIGRAD run, by default
            ``MIGRAD_MAX_CALLS``.
        """
        self.chi2_func = chi2_func
        self._names = sample_params["limits"].keys()
        self._sample_params = sample_params
        self._config = {}
        self.max_restarts = int(max_restarts)
        self.max_calls = int(max_calls)
        self.num_restarts = 0

        self._run_flag = False
        self.p_value = -1.0

    def chi2(self, *pars):
        """Wrapper of chi2 function for iminuit.

        Returns
        -------
        float
            chi^2
        """
        sample_params = {par: pars[i] for i, par in enumerate(self._names)}
        return self.chi2_func(sample_params)

    def minimize(self, params=None):
        """Minimize the chi2.

        Parameters
        ----------
        params : dict, optional
            Dictionary of sample parameters, used to change starting value
            and/or fix parameters, by default None
        """
        t0 = time.time()

        params_init = copy.deepcopy(self._sample_params["values"])
        errors = copy.deepcopy(self._sample_params["errors"])
        limits = copy.deepcopy(self._sample_params["limits"])
        fixed = copy.deepcopy(self._sample_params["fix"])

        def write_settings(params, name, out_container):
            if name in params:
                for par, val in params[name].items():
                    out_container[par] = val

        if params is not None:
            write_settings(params, "values", params_init)
            write_settings(params, "errors", errors)
            write_settings(params, "limits", limits)
            write_settings(params, "fix", fixed)

        # Do an initial "fast" minimization over biases
        bias_flag = bool(len([par for par in self._names if "bias" in par]))
        if bias_flag:
            mig_init = iminuit.Minuit(self.chi2, name=self._names, **params_init)
            for name in self._names:
                mig_init.errors[name] = errors[name]
                mig_init.limits[name] = limits[name]
                mig_init.fixed[name] = fixed[name]

            for name in self._names:
                if "bias" not in name:
                    mig_init.fixed[name] = True

            mig_init.errordef = 1
            mig_init.print_level = 1
            mig_init.migrad(ncall=self.max_calls)
            print(mig_init.fmin)
            print(mig_init.params)

            for param, value in mig_init.values.to_dict().items():
                params_init[param] = value

        # Do the actual minimization
        self._minuit = iminuit.Minuit(self.chi2, name=self._names, **params_init)
        for name in self._names:
            self._minuit.errors[name] = errors[name]
            self._minuit.limits[name] = limits[name]
            self._minuit.fixed[name] = fixed[name]

        self._minuit.errordef = 1
        self._minuit.print_level = 1
        self._minuit.migrad(ncall=self.max_calls)
        self._restart_until_converged()
        print(self._minuit.fmin)
        print(self._minuit.params)

        print("INFO: minimized in {}".format(time.time() - t0))
        stdout.flush()
        self._run_flag = True

    def _restart_until_converged(self):
        """Rerun MIGRAD + HESSE from the end point until the minimum has converged.

        With ``max_restarts`` > 0, HESSE is run after the first MIGRAD. While the minimum
        is invalid or the EDM from the HESSE covariance is above the goal
        (:func:`needs_restart`), MIGRAD is restarted from the current point, followed by
        HESSE, at most ``max_restarts`` times. Each restart is logged; the number of
        restarts is stored in ``num_restarts``.
        """
        self.num_restarts = 0
        if self.max_restarts == 0:
            return

        self._minuit.hesse()
        while needs_restart(self._minuit.fmin) and self.num_restarts < self.max_restarts:
            self.num_restarts += 1
            fmin = self._minuit.fmin
            print(
                f"INFO: MIGRAD restart {self.num_restarts} of at most {self.max_restarts}: "
                f"valid = {fmin.is_valid}, EDM = {fmin.edm:.3g} (goal {fmin.edm_goal:.3g}), "
                f"fval = {fmin.fval:.6f}"
            )
            stdout.flush()
            self._minuit.migrad(ncall=self.max_calls)
            self._minuit.hesse()

        if needs_restart(self._minuit.fmin):
            print(
                f"WARNING: the minimum is still invalid or above the EDM goal after "
                f"{self.num_restarts} MIGRAD restarts."
            )

    @property
    def params(self):
        """iminuit parameter objects after minimization.

        Returns
        -------
        iminuit.util.Params
            Parameter objects with bestfit values and errors
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return self._minuit.params

    @property
    def values(self):
        """Best-fit parameter values after minimization.

        Returns
        -------
        dict
            Parameter name to best-fit value mapping
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return dict(self._minuit.values.to_dict())

    @property
    def errors(self):
        """Parameter errors (HESSE) after minimization.

        Returns
        -------
        dict
            Parameter name to error mapping
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return dict(self._minuit.errors.to_dict())

    @property
    def covariance(self):
        """Covariance matrix after minimization.

        Returns
        -------
        iminuit.util.Matrix
            Covariance matrix
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return self._minuit.covariance

    @property
    def fmin(self):
        """Minimum function value information after minimization.

        Returns
        -------
        iminuit.util.FMin
            Object containing bestfit chi2 and convergence flags
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return self._minuit.fmin

    @property
    def minuit(self):
        """The underlying iminuit.Minuit object after minimization.

        Returns
        -------
        iminuit.Minuit
            The iminuit minimizer object
        """
        if not self._run_flag:
            print("Run Minimizer.minimize() before asking for results")
            raise RuntimeError("Tried to access minimization results before minimization.")
        return self._minuit
