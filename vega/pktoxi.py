from functools import partial

import numpy as np
from cachetools import LRUCache, cached
from cachetools.keys import hashkey
from mcfit import P2xi
from numpy import fft
from scipy import interpolate, special

from vega.utils import VegaBoundsError, bin_averaged_legendre


class PktoXi:
    """Transform a 2D power spectrum to a correlation function"""

    cache = LRUCache(128)

    def __init__(self, k_grid, muk_grid, config, dmu_smooth_xiell=0):
        """Initialize the FFTLog and the Legendre polynomials

        Parameters
        ----------
        k_grid : 1D Array
            Wavenumber grid of power spectrum
        muk_grid : ND Array
            k_parallel / k grid for input power spectrum
        config : ConfigParser
            model section of the config file
        dmu_smooth_xiell: float
            Mu bin spacing that smooths Legendre polynomials. Might be useful
            in r,mu grid.
        """
        self.k_grid = k_grid
        self.muk_grid = muk_grid
        self.dmuk = 1 / len(muk_grid)

        self.ell_max = config.getint("ell_max", 6)
        self._old_fftlog = config.getboolean("old_fftlog", False)
        self._extrap = config.getboolean("fht_extrap", False)
        fht_lowring = config.getboolean("fht_lowring", True)
        self._fht_lowring = fht_lowring

        # Initialize the multipole values we will need (only even ells)
        self.ell_vals = tuple(np.arange(0, self.ell_max + 1, 2))

        # Initialize FFTLog objects and Legendre polynomials for each multipole
        self.fftlog_objects = {}
        self.legendre_pk = {}
        self.legendre_xi = {}
        for ell in self.ell_vals:
            if not self._old_fftlog:
                self.fftlog_objects[ell] = P2xi(k_grid, l=ell, lowring=fht_lowring)
            # Precompute the Legendre polynomials used to decompose Pk into Pk_ell
            self.legendre_pk[ell] = special.legendre(ell)(self.muk_grid)
            # We don't know the mu grid for Xi in advance, so just initialize
            if dmu_smooth_xiell > 0:
                self.legendre_xi[ell] = partial(
                    bin_averaged_legendre, ell=ell, dmu=dmu_smooth_xiell
                )
            else:
                self.legendre_xi[ell] = special.legendre(ell)

        self.cache_pars = None

        # FFTLog objects for transforms of the isotropic linear P(k), built on first use by the
        # relativistic and asymmetry terms; keyed by (ell, n)
        self._isotropic_fftlog_objects = {}
        # Interpolators of the transformed P(k), keyed by (ell, n, hash of P(k)). The input P_lin
        # is fixed for a given model component (peak or smooth), so the FFTLog only needs to run
        # once per component; only the interpolation to the AP-rescaled r grid is repeated.
        self._isotropic_xi_cache = {}
        self._isotropic_xi_cache_size = 16

        # Odd multipoles of the Doppler term with a non-separable kernel K(k, mu)
        # (pk_to_xi_relativistic). The Legendre polynomials on the mu_k grid are stacked so that
        # the projection of all multipoles is one matrix product.
        self.ell_max_relativistic = config.getint("relativistic kernel ell max", 9)
        if self.ell_max_relativistic < 3 or self.ell_max_relativistic % 2 == 0:
            raise ValueError("'relativistic kernel ell max' must be an odd integer >= 3")
        self.ell_vals_relativistic = tuple(range(1, self.ell_max_relativistic + 1, 2))
        muk_flat = np.ravel(self.muk_grid)
        self._legendre_pk_odd = np.array(
            [special.legendre(ell)(muk_flat) for ell in self.ell_vals_relativistic]
        )

    @classmethod
    def init_from_Pk(cls, pk, config, dmu_smooth_xiell=0):
        """Construct a PktoXi instance from a PowerSpectrum object.

        Parameters
        ----------
        pk : PowerSpectrum
        config : ConfigParser
            Power spectrum object supplying the k and muk grids and tracer names
            model section of the config file
        Returns

        PktoXi
        -------
            Initialized PktoXi instance
        """
        return cls(pk.k_grid, pk.muk_grid, config, dmu_smooth_xiell)

    def compute_pk_ells(self, pk):
        """Decompose the 2D power spectrum into Legendre multipoles.

        Parameters
        ----------
        pk : ND Array
            2D power spectrum over the (muk, k) grid

        Returns
        -------
        2D Array
            Array of shape (n_ells, n_k) with Pk multipoles Pk_ell(k)
        """
        pk_ell_arr = np.zeros([len(self.ell_vals), len(self.k_grid)])
        for i, ell in enumerate(self.ell_vals):
            # Compute the Pk_ell multipole
            pk_ell_arr[i] = np.sum(self.dmuk * self.legendre_pk[ell] * pk, axis=0) * (2 * ell + 1)

        return pk_ell_arr

    def compute(self, r_grid, mu_grid, pk, single_ell=-1):
        """Compute the correlation function from an input Pk
        over the r/mu coordinate grid.
        If valid single_ell is passed, returns the relevant multipole (Xi_ell) only

        Parameters
        ----------
        r_grid : 1D Array
            Grid of r coordinates for the output correlation
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation
        pk : ND Array
            Input power spectrum
        single_ell : int, optional
            If set to an integer >= 0, returns the relevant multipole, by default -1

        Returns
        -------
        1D Array
            Output correlation function
        """
        if self._old_fftlog:
            return self.pk_to_xi(r_grid, mu_grid, pk, single_ell)

        # Check if we need only one multipole
        ell_vals = self.ell_vals
        if not single_ell < 0:
            assert type(single_ell) is int, "You need to pass an integer"
            ell_vals = [single_ell]

        # If we have caching, use the cached functions
        if self.cache_pars is not None and single_ell < 0:
            xi_ell_interp = self.compute_xi_ell(pk, ell_vals, *self.cache_pars)
            return self.compute_xi(xi_ell_interp, r_grid, mu_grid)

        # Initialize the Xi_ell array
        xi_ell_arr = np.zeros([len(ell_vals), len(r_grid)])
        for i, ell in enumerate(ell_vals):
            # Compute the Pk_ell multipole
            pk_ell = np.sum(self.dmuk * self.legendre_pk[ell] * pk, axis=0) * (2 * ell + 1)

            # Compute the FFTLog to transform Pk_ell to Xi_ell
            r_fft, xi_fft = self.fftlog_objects[ell](pk_ell, extrap=self._extrap)

            # Interpolate to r grid
            xi_interp = interpolate.interp1d(np.log(r_fft), xi_fft, kind="cubic")

            # Check for nans and get the model correlation
            mask = r_grid != 0
            xi_ell = np.zeros(len(r_grid))
            try:
                xi_ell[mask] = xi_interp(np.log(r_grid[mask]))
            except ValueError as exc:
                raise VegaBoundsError from exc

            # If only one multipole was required we are done
            if not single_ell < 0:
                return xi_ell

            # Add the Legendre polynomials
            xi_ell_arr[i, :] = xi_ell * self.legendre_xi[ell](mu_grid)

        # Sum over the multipoles
        full_xi = np.sum(xi_ell_arr, axis=0)
        return full_xi

    @cached(cache=cache, key=lambda self, pk, ell_vals, *cache_pars: hashkey(ell_vals, *cache_pars))
    def compute_xi_ell(self, pk, ell_vals, *cache_pars):
        """Compute and cache interpolated Xi multipoles from a 2D power spectrum.

        Parameters
        ----------
        pk : ND Array
            2D power spectrum over the (muk, k) grid
        ell_vals : tuple
            Multipole values to compute
        *cache_pars : additional parameters used as cache key

        Returns
        -------
        dict
            Dictionary mapping each ell to a scipy interpolation object for Xi_ell(log r)
        """
        xi_ell_interp = {}
        for ell in ell_vals:
            # Compute the Pk_ell multipole
            pk_ell = np.sum(self.dmuk * self.legendre_pk[ell] * pk, axis=0) * (2 * ell + 1)

            # Compute the FFTLog to transform Pk_ell to Xi_ell
            r_fft, xi_fft = self.fftlog_objects[ell](pk_ell)

            # Interpolate to r grid
            xi_ell_interp[ell] = interpolate.interp1d(np.log(r_fft), xi_fft, kind="cubic")

        return xi_ell_interp

    def compute_xi(self, xi_ell_interp, r_grid, mu_grid):
        """Evaluate the full correlation function from cached multipole interpolations.

        Parameters
        ----------
        xi_ell_interp : dict
            Dictionary mapping each ell to a Xi_ell(log r) interpolation (from compute_xi_ell)
        r_grid : 1D Array
            Grid of r coordinates for the output correlation
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation

        Returns
        -------
        1D Array
            Output correlation function
        """
        # Initialize the Xi_ell array
        xi_ell_arr = np.zeros([len(self.ell_vals), len(r_grid)])
        for ell in self.ell_vals:
            # Check for nans and get the model correlation
            mask = r_grid != 0
            xi_ell = np.zeros(len(r_grid))
            try:
                xi_ell[mask] = xi_ell_interp[ell](np.log(r_grid[mask]))
            except ValueError as error:
                raise VegaBoundsError from error

            # Add the Legendre polynomials
            xi_ell_arr[ell // 2, :] = xi_ell * self.legendre_xi[ell](mu_grid)

        # Sum over the multipoles
        full_xi = np.sum(xi_ell_arr, axis=0)
        return full_xi

    def transform_isotropic(self, r_grid, pk, ell, n):
        """Hankel transform of an isotropic power spectrum with an extra power of k, using mcfit.

        Computes

            xi_ell^n(r) = 1 / (2 pi^2) int dk k^(2 + n) P(k) j_ell(kr),

        without the i^ell phase factor (mcfit ignores it when n is given), and interpolates it to
        r_grid (cubic in log r, as in compute). The interpolator is cached for each (ell, n, P(k)),
        so repeated calls with the same P(k) only repeat the interpolation.

        Parameters
        ----------
        r_grid : 1D Array
            Separations at which the transform is evaluated [Mpc/h]
        pk : 1D Array
            Isotropic power spectrum on self.k_grid
        ell : int
            Order of the spherical Bessel function
        n : int
            Extra power of k in the integrand (-1 for the Doppler terms, 0 for the standard kernel)

        Returns
        -------
        1D Array
            xi_ell^n on r_grid (0 where r = 0)

        Raises
        ------
        VegaBoundsError
            If r_grid is outside the range of the FFTLog output.
        """
        # The peak component is recomputed as pk_full - pk_smooth at each call, so the cache is
        # keyed on the content of P(k) rather than on the array identity
        pk = np.ascontiguousarray(pk)
        cache_key = (ell, n, hash(pk.tobytes()))
        xi_interp = self._isotropic_xi_cache.get(cache_key)

        if xi_interp is None:
            fftlog_key = (ell, n)
            if fftlog_key not in self._isotropic_fftlog_objects:
                self._isotropic_fftlog_objects[fftlog_key] = P2xi(
                    self.k_grid, l=ell, n=n, lowring=self._fht_lowring
                )
            r_fft, xi_fft = self._isotropic_fftlog_objects[fftlog_key](pk, extrap=self._extrap)
            xi_interp = interpolate.interp1d(np.log(r_fft), xi_fft, kind="cubic")

            # Bound the cache in case P(k) changes between calls (e.g. a direct input P(k))
            if len(self._isotropic_xi_cache) >= self._isotropic_xi_cache_size:
                self._isotropic_xi_cache.clear()
            self._isotropic_xi_cache[cache_key] = xi_interp

        mask = r_grid != 0
        xi = np.zeros(len(r_grid))
        try:
            xi[mask] = xi_interp(np.log(r_grid[mask]))
        except ValueError as exc:
            raise VegaBoundsError from exc
        return xi

    def compute_odd(self, r_grid, mu_grid, pk_odd, ell_max_odd=9):
        """Correlation function of the imaginary, odd-in-mu part of a power spectrum.

        For P(k, mu) = P_even(k, mu) + i P_odd(k, mu), with P_odd odd in mu (e.g. a power spectrum
        multiplied by the imaginary part of a line-of-sight convolution kernel), the odd part of

            xi(r) = int d^3k / (2 pi)^3 P(k) exp(i k.r)

        is

            xi_odd(r, mu) = sum_{ell odd} (-1)^((ell + 1) / 2) L_ell(mu) / (2 pi^2)
                            int dk k^2 P_odd,ell(k) j_ell(kr),
            P_odd,ell(k) = (2 ell + 1) / 2 int_{-1}^{1} dmu_k L_ell(mu_k) P_odd(k, mu_k),

        where (-1)^((ell + 1) / 2) = i^ell i is the phase of the plane-wave expansion times the i of
        the imaginary part. The multipoles are computed on the mu_k in (0, 1) grid of the power
        spectrum (P_odd L_ell is even in mu_k for odd ell) and transformed with mcfit (n = 0, no
        phase). The Legendre polynomials in mu are not bin-averaged.

        Parameters
        ----------
        r_grid : 1D Array
            Grid of r coordinates for the output correlation [Mpc/h]
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation
        pk_odd : ND Array
            P_odd(k, mu_k) on the (muk, k) grid of the power spectrum
        ell_max_odd : int, optional
            Highest odd multipole summed, by default 9

        Returns
        -------
        1D Array
            xi_odd on the (r, mu) grid
        """
        xi_odd = np.zeros(len(r_grid))
        for ell in range(1, ell_max_odd + 1, 2):
            legendre_pk = special.legendre(ell)(self.muk_grid)
            pk_ell = np.sum(self.dmuk * legendre_pk * pk_odd, axis=0) * (2 * ell + 1)
            xi_ell = self.transform_isotropic(r_grid, pk_ell, ell, n=0)
            phase = (-1) ** ((ell + 1) // 2)
            xi_odd += phase * xi_ell * special.legendre(ell)(mu_grid)
        return xi_odd

    @staticmethod
    def Pk2Mp(ar, k, pk, ell_vals, muk, dmuk, tform=None):
        """
        This function is outdated and will be removed. It is only used by the old_fftlog path
        (pk_to_xi); the relativistic and asymmetry terms use transform_isotropic. Known issues:
        tform="rel" does not lower the power of k (it returns int dk k^2 P j_ell, not
        int dk k P j_ell), and the output is offset by half a log-r bin (2-3% scale-dependent
        error).
        Implementation of FFTLog from A.J.S. Hamilton (2000)
        assumes log(k) are equally spaced
        """

        k0 = k[0]
        log_k_range = np.log(k.max() / k0)
        r0 = 1.0

        N = len(k)
        emm = N * fft.fftfreq(N)
        r = r0 * np.exp(-emm * log_k_range / N)
        dr = abs(np.log(r[1] / r[0]))
        s = np.argsort(r)
        r = r[s]

        xi = np.zeros([len(ell_vals), len(ar)])

        for ell in ell_vals:
            if tform == "rel":
                pk_ell = pk
                n = 1.0
            elif tform == "asy":
                pk_ell = pk
                n = 2.0
            else:
                pk_ell = np.sum(dmuk * special.legendre(ell)(muk) * pk, axis=0) * (2 * ell + 1)
                pk_ell *= (-1) ** (ell // 2) / 2 / np.pi**2
                n = 2.0
            mu = ell + 0.5
            q = 2 - n - 0.5
            x = q + 2 * np.pi * 1j * emm / log_k_range
            lg1 = special.loggamma((mu + 1 + x) / 2)
            lg2 = special.loggamma((mu + 1 - x) / 2)

            um = (k0 * r0) ** (-2 * np.pi * 1j * emm / log_k_range) * 2**x * np.exp(lg1 - lg2)
            um[0] = np.real(um[0])
            an = fft.fft(pk_ell * k**n * np.sqrt(np.pi / 2))
            an *= um
            xi_loc = fft.ifft(an)
            xi_loc = xi_loc[s]
            xi_loc /= r ** (3 - n)
            xi_loc[-1] = 0
            spline = interpolate.splrep(np.log(r) - dr / 2, np.real(xi_loc), k=3, s=0)
            xi[ell // 2, :] = interpolate.splev(np.log(ar), spline)

        return xi

    def pk_to_xi(self, r_grid, mu_grid, pk, multipole=-1):
        """This function is outdated and will be removed
        Compute the correlation function from an input power spectrum

        Parameters
        ----------
        r_grid : 1D Array
            Grid of r coordinates for the output correlation
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation
        pk : ND Array
            Input power spectrum
        ell_max : int
            Maximum multipole to sum over
        multipole : int
            If set, returns the single multipole

        Returns
        -------
        1D Array
            Output correlation function
        """
        ell_vals = self.ell_vals
        # Check what multipoles we need and compute them
        if not multipole < 0:
            assert type(multipole) is int
            ell_vals = [multipole]

        xi = self.Pk2Mp(r_grid, self.k_grid, pk, ell_vals, self.muk_grid, self.dmuk)

        # Add the Legendre polynomials and sum over the multipoles
        if multipole < 0:
            for ell in ell_vals:
                xi[ell // 2, :] *= self.legendre_xi[ell](mu_grid)
            full_xi = np.sum(xi, axis=0)
        else:
            full_xi = xi[multipole // 2]

        return full_xi

    def pk_to_xi_relativistic(self, r_grid, mu_grid, pk, params, kernel=None):
        """Calculate the cross-correlation contribution from the Doppler (velocity) terms
        (Bonvin et al. 2014; Irsic, Di Dio & Viel 2016).

        A term proportional to the line-of-sight velocity in either tracer gives an odd power
        spectrum P_odd(k, mu) = i (H f / k) [X1 L1(mu) + X3 L3(mu)] P_lin(k), whose correlation
        function is

            xi_rel(r, mu) = Arel1 nu_1(r) L1(mu) + Arel3 nu_3(r) L3(mu),
            nu_ell(r) = 1 / (2 pi^2) int dk k P_lin(k) j_ell(kr),

        with Arel1 = -H f X1 and Arel3 = H f X3, for xi(r) = <delta_1(x + r) delta_2(x)> and r_par
        along tracer 1 minus tracer 2 (picca: r_par = chi_forest - chi_QSO).

        With a kernel K(k, mu) (e.g. the velocity dispersion of the quasars or the non-linear BAO
        damping, PowerSpectrum.compute_doppler_kernel) the odd spectrum is
        i (1 / k) [-Arel1 L1(mu) + Arel3 L3(mu)] K(k, mu) P_lin(k), which is no longer separable.
        Its odd multipoles

            Q_ell(k) = (2 ell + 1) int_0^1 dmu_k L_ell(mu_k) [-Arel1 L1 + Arel3 L3] K(k, mu_k)

        (the integrand is even in mu_k) are transformed as in compute_odd, with the phase
        i^ell i = (-1)^((ell + 1) / 2) and the 1/k kept in the transform (n = -1):

            xi_rel(r, mu) = sum_{ell = 1, 3, ..., ell_max} (-1)^((ell + 1) / 2) L_ell(mu)
                            1 / (2 pi^2) int dk k Q_ell(k) P_lin(k) j_ell(kr).

        For K = 1, Q_1 = -Arel1, Q_3 = Arel3 and the higher multipoles vanish, which recovers the
        separable expression above (up to the midpoint-rule error of the mu_k projection).

        Parameters
        ----------
        r_grid : 1D Array
            Grid of r coordinates for the output correlation [Mpc/h]
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation
        pk : 1D Array
            Isotropic linear power spectrum (the template, without bias, growth or damping)
        params : dict
            Computation parameters (Arel1, Arel3)
        kernel : ND Array, optional
            K(k, mu_k) on the (muk, k) grid, by default None (K = 1, separable model)

        Returns
        -------
        1D Array
            Output xi relativistic
        """
        if kernel is None:
            nu_1 = self.transform_isotropic(r_grid, pk, ell=1, n=-1)
            nu_3 = self.transform_isotropic(r_grid, pk, ell=3, n=-1)

            xi_rel = params["Arel1"] * nu_1 * special.legendre(1)(mu_grid)
            xi_rel += params["Arel3"] * nu_3 * special.legendre(3)(mu_grid)
            return xi_rel

        # Angular structure of the Doppler term times the kernel, on the (muk, k) grid
        doppler_angular = -params["Arel1"] * self._legendre_pk_odd[0][:, None]
        doppler_angular = doppler_angular + params["Arel3"] * self._legendre_pk_odd[1][:, None]
        doppler_angular = doppler_angular * kernel

        # Odd multipoles Q_ell(k) of all orders at once, shape (n_ell, n_k)
        ell_array = np.array(self.ell_vals_relativistic)
        multipole_k = self._legendre_pk_odd @ doppler_angular
        multipole_k *= ((2 * ell_array + 1) * self.dmuk)[:, None]

        xi_rel = np.zeros(len(r_grid))
        for i, ell in enumerate(self.ell_vals_relativistic):
            xi_ell = self.transform_isotropic(r_grid, multipole_k[i] * pk, ell=ell, n=-1)
            phase = (-1) ** ((ell + 1) // 2)
            xi_rel += phase * xi_ell * special.legendre(ell)(mu_grid)
        return xi_rel

    def pk_to_xi_asymmetry(self, r_grid, mu_grid, pk, params):
        """Calculate the cross-correlation contribution from
        standard asymmetry (Bonvin et al. 2014).

        Parameters
        ----------
        r_grid : 1D Array
            Grid of r coordinates for the output correlation
        mu_grid : 1D Array
            Grid of mu coordinates for the output correlation
        pk : ND Array
            Input power spectrum
        params : dict
            Computation parameters

        Returns
        -------
        1D Array
            Output xi asymmetry
        """
        # Monopole and quadrupole kernels, int dk k^2 P(k) j_ell(kr) without the 1/(2 pi^2) and
        # (-1)^(ell/2) factors, which keeps the normalisation and sign of the Aasy parameters of the
        # previous (Pk2Mp) code
        xi = np.array(
            [2 * np.pi**2 * self.transform_isotropic(r_grid, pk, ell=ell, n=0) for ell in (0, 2)]
        )

        # Get the asymmetry parameters and sum over the monopoles
        A_asy_0 = params["Aasy0"]
        A_asy_2 = params["Aasy2"]
        A_asy_3 = params["Aasy3"]
        xi_asy = (A_asy_0 * xi[0, :] - A_asy_2 * xi[1, :]) * r_grid * special.legendre(1)(mu_grid)
        xi_asy += A_asy_3 * xi[1, :] * r_grid * special.legendre(3)(mu_grid)
        return xi_asy
