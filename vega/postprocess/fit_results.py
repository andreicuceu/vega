from dataclasses import dataclass
from typing import Union

import numpy as np
import scipy.stats as stats
from astropy.io import fits
from getdist import MCSamples
from numpy.typing import ArrayLike

from vega.parameters.param_utils import build_names
from vega.utils import find_file


@dataclass
class CorrelationOutputRtRp:
    model: ArrayLike
    model_mask: ArrayLike
    data: ArrayLike
    data_mask: ArrayLike
    variance: ArrayLike
    rp: ArrayLike
    rt: ArrayLike
    z: ArrayLike

    size: Union[int, None] = None
    chisq: Union[float, None] = None
    reduced_chisq: Union[float, None] = None
    p_value: Union[float, None] = None
    bestfit_marg_coeff: Union[ArrayLike, None] = None


@dataclass
class CorrelationOutputElls:
    model: ArrayLike
    model_mask: ArrayLike
    data: ArrayLike
    data_mask: ArrayLike
    variance: ArrayLike
    ells: ArrayLike
    r: ArrayLike
    z: ArrayLike
    nell: int

    size: Union[int, None] = None
    chisq: Union[float, None] = None
    reduced_chisq: Union[float, None] = None
    p_value: Union[float, None] = None
    bestfit_marg_coeff: Union[ArrayLike, None] = None


def readBestfitMargCoeff(hdu):
    bestfit_marg_coeff = []
    if "HIERARCH marg_coeff_0" in hdu.header:
        i = 0
        while f"HIERARCH marg_coeff_{i}" in hdu.header:
            bestfit_marg_coeff.append(hdu.header[f"HIERARCH marg_coeff_{i}"])
            i += 1
    return np.array(bestfit_marg_coeff)


def makeCorrelationOutputRtRp(corr_name, hdu):
    model = hdu.data[corr_name + "_MODEL"]
    model_mask = hdu.data[corr_name + "_MODEL_MASK"]
    data = hdu.data[corr_name + "_DATA"]
    data_mask = hdu.data[corr_name + "_MASK"]

    variance = hdu.data[corr_name + "_VAR"]
    rp = hdu.data[corr_name + "_RP"]
    rt = hdu.data[corr_name + "_RT"]
    z = hdu.data[corr_name + "_Z"]

    chisq = hdu.header.get("HIERARCH CHISQ", None)
    reduced_chisq = hdu.header.get("HIERARCH REDUCED_CHISQ", None)
    p_value = hdu.header.get("HIERARCH P_VALUE", None)
    size = hdu.header.get(f"HIERARCH {corr_name}_datasize", data.size)

    bestfit_marg_coeff = readBestfitMargCoeff(hdu)
    return CorrelationOutputRtRp(
        model,
        model_mask,
        data,
        data_mask,
        variance,
        rp,
        rt,
        z,
        size=size,
        chisq=chisq,
        reduced_chisq=reduced_chisq,
        p_value=p_value,
        bestfit_marg_coeff=bestfit_marg_coeff,
    )


def makeCorrelationOutputElls(corr_name, hdu):
    model = hdu.data[corr_name + "_MODEL"]
    model_mask = hdu.data[corr_name + "_MODEL_MASK"]
    data = hdu.data[corr_name + "_DATA"]
    data_mask = hdu.data[corr_name + "_MASK"]

    variance = hdu.data[corr_name + "_VAR"]
    ells = hdu.data[corr_name + "_ELL"]
    r = hdu.data[corr_name + "_R"]
    z = hdu.data[corr_name + "_Z"]

    chisq = hdu.header.get("HIERARCH CHISQ", None)
    reduced_chisq = hdu.header.get("HIERARCH REDUCED_CHISQ", None)
    p_value = hdu.header.get("HIERARCH P_VALUE", None)
    size = hdu.header.get(f"HIERARCH {corr_name}_datasize", data.size)
    nell = hdu.header.get(f"HIERARCH {corr_name}_nell", None)

    bestfit_marg_coeff = readBestfitMargCoeff(hdu)
    return CorrelationOutputElls(
        model,
        model_mask,
        data,
        data_mask,
        variance,
        ells,
        r,
        z,
        nell,
        size=size,
        chisq=chisq,
        reduced_chisq=reduced_chisq,
        p_value=p_value,
        bestfit_marg_coeff=bestfit_marg_coeff,
    )


class FitResults:
    def __init__(self, path, results_only=False, no_chain=False):
        """Read a Vega bestfit HDF5 output file and populate fit results.

        Parameters
        ----------
        path : str or Path
            Path to the Vega output FITS file
        results_only : bool, optional
            If True, skip reading correlation HDUs, by default False
        no_chain : bool, optional
            If True, skip building a Gaussian approximation chain, by default False
        """
        hdul = fits.open(find_file(path))

        self.chisq = hdul["BESTFIT"].header["FVAL"]

        # Terms of the objective at the best fit, in files written since they exist
        from vega.output import FIT_STATISTICS_CARDS

        self.fit_statistics = {
            key: hdul["BESTFIT"].header[card]
            for card, (key, _) in FIT_STATISTICS_CARDS.items()
            if card in hdul["BESTFIT"].header
        }
        if "OBJFVAL" in hdul["BESTFIT"].header:
            self.fit_statistics["objective"] = hdul["BESTFIT"].header["OBJFVAL"]
        self.valid = hdul["BESTFIT"].header["VALID"]
        self.accurate = hdul["BESTFIT"].header["ACCURATE"]
        self.names = hdul["BESTFIT"].data["names"]
        self.mean = hdul["BESTFIT"].data["values"]
        self.cov = hdul["BESTFIT"].data["covariance"]
        self.params = {name: value for name, value in zip(self.names, self.mean)}
        self.sigmas = {
            name: value for name, value in zip(self.names, hdul["BESTFIT"].data["errors"])
        }
        self.num_pars = len(self.names)

        # Analytically marginalized parameters. Small-scale modes are subtracted from
        # the number of data points; the others count as model parameters. Files
        # written before these counts existed have none of the latter recorded.
        bestfit_header = hdul["BESTFIT"].header
        self.num_small_scale_modes = bestfit_header.get("NSMALL", 0)
        self.num_other_marginalized = bestfit_header.get("NMARGOTH", 0)

        # Best-fit values of the analytically marginalized parameters (broadband and
        # [analytic marginalization] coefficients). Small-scale modes are not model
        # parameters and are left out.
        self.marginalized_params = {}
        self.marginalized_sigmas = {}
        if "MARGCOEFF" in hdul:
            marg_coeff_table = hdul["MARGCOEFF"].data
            for name, value, error in zip(
                marg_coeff_table["names"], marg_coeff_table["values"], marg_coeff_table["errors"]
            ):
                if not name.startswith("small-scale"):
                    self.marginalized_params[name] = value
                    self.marginalized_sigmas[name] = error

        self.marg_coeff = {}
        if not results_only:
            self.read_correlations(hdul)

        hdul.close()

        if not results_only and not no_chain:
            self.chain = self.make_chain(self.names, self.mean, self.cov)

    @staticmethod
    def make_chain(names, mean, cov):
        """Build a Gaussian approximation chain from the bestfit mean and covariance.

        Parameters
        ----------
        names : array-like of str
            Parameter names
        mean : 1D array
            Bestfit parameter values
        cov : 2D array
            Parameter covariance matrix

        Returns
        -------
        MCSamples
            GetDist samples object with 100 000 Gaussian draws
        """
        labels = build_names(names)
        gaussian_samples = np.random.multivariate_normal(mean, cov, size=100000)
        return MCSamples(samples=gaussian_samples, names=names, labels=list(labels.values()))

    def read_correlations(self, hdul):
        """Read per-correlation model and data arrays from a Vega output FITS file.

        Parameters
        ----------
        hdul : fits.HDUList
            Open FITS file from a Vega run
        """
        model_hdus = [hdu for hdu in hdul if hdu.name.startswith("MODEL")]
        if len(model_hdus) == 0:
            raise ValueError("No model HDUs found in the fit results file.")
        elif model_hdus[0].name == "MODEL":
            self.old_read_correlations(model_hdus[0])
            return

        self.correlations = {}
        self.num_data_points = 0
        for hdu in model_hdus:
            corr_name = hdu.name.split("_", 1)[1]
            lowercase_name = corr_name.lower()
            is_multipoles = hdu.header.get(f"HIERARCH {corr_name}_multipoles", None)

            this_corr = None
            if is_multipoles:
                this_corr = makeCorrelationOutputElls(corr_name, hdu)
            else:
                this_corr = makeCorrelationOutputRtRp(corr_name, hdu)

            self.num_data_points += len(this_corr.data[this_corr.data_mask])
            self.marg_coeff[lowercase_name] = this_corr.bestfit_marg_coeff
            self.correlations[lowercase_name] = this_corr

        self._compute_goodness_of_fit()

    def _compute_goodness_of_fit(self):
        """Compute the degrees of freedom, PTE and reduced chi2 of the fit.

        Small-scale modes are subtracted from the number of data points; the other
        analytically marginalized parameters count as model parameters, as in
        ``VegaInterface.minimize``. Sets ``num_dof``, ``p_value`` and ``reduced_chisq``.
        """
        self.num_dof = (
            self.num_data_points
            - self.num_small_scale_modes
            - self.num_pars
            - self.num_other_marginalized
        )
        self.p_value = 1 - stats.chi2.cdf(self.chisq, self.num_dof)
        self.reduced_chisq = self.chisq / self.num_dof

    def old_read_correlations(self, hdu):
        """Read correlations from the legacy single-HDU 'MODEL' format.

        Parameters
        ----------
        hdu : fits.BinTableHDU
            The single MODEL HDU from an older Vega output file
        """
        if len(hdu.data.columns) % 9 != 0:
            raise ValueError("Vega output format has changed. Please update fit reader.")

        self.correlations = {}
        self.num_data_points = 0
        for i in range(len(hdu.data.columns) // 9):
            model_name = hdu.data.columns[i * 9].name
            assert model_name[-6:] == "_MODEL"
            corr_name = model_name[:-6]
            size = hdu.header[corr_name + "_size"]
            hdu_data = hdu.data[:size]

            model = hdu_data[model_name]
            model_mask = hdu_data[corr_name + "_MODEL_MASK"]
            data = hdu_data[corr_name + "_DATA"]
            data_mask = hdu_data[corr_name + "_MASK"]
            self.num_data_points += len(data[data_mask])

            variance = hdu_data[corr_name + "_VAR"]
            rp = hdu_data[corr_name + "_RP"]
            rt = hdu_data[corr_name + "_RT"]
            z = hdu_data[corr_name + "_Z"]

            self.correlations[corr_name] = CorrelationOutputRtRp(
                model, model_mask, data, data_mask, variance, rp, rt, z
            )

        self._compute_goodness_of_fit()
