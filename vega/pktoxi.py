from functools import partial

import numpy as np
from mcfit import P2xi
from numpy import fft
from scipy import interpolate, special

from vega.utils import VegaBoundsError, bin_averaged_legendre


class PktoXi:
    """Transform a 2D power spectrum to a correlation function"""

    def __init__(self, k_grid, muk_grid, config, dmu_smooth_xiell=0, mu_weights=None, ell_max=None):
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
        mu_weights : array_like or None, shape (n_mu,), optional
            Quadrature weights of the mu_k nodes on [0, 1] (e.g. Gauss-Legendre weights
            mapped to [0, 1], summing to 1). When given, the multipoles are
            P_ell(k) = (2 ell + 1) sum_i w_i L_ell(mu_i) P(k, mu_i), for spectra even in mu.
            Default is None: the midpoint rule with weight 1 / n_mu on a midpoint grid,
            the established path (unchanged).
        ell_max : int or None, optional
            Maximum even multipole. Default is None, which reads ``ell_max`` from the
            config with default 6.

        Raises
        ------
        ValueError
            If the quadrature weights do not match the mu_k nodes, or if they are
            combined with ``old_fftlog``.
        """
        self.k_grid = k_grid
        self.muk_grid = muk_grid
        self.dmuk = 1 / len(muk_grid)

        self.ell_max = config.getint("ell_max", 6) if ell_max is None else int(ell_max)
        self._old_fftlog = config.getboolean("old_fftlog", False)
        self._extrap = config.getboolean("fht_extrap", False)
        fht_lowring = config.getboolean("fht_lowring", True)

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

        # Quadrature weights for the separate (weighted) projection path
        self.mu_weights = None
        if mu_weights is not None:
            mu_weights = np.asarray(mu_weights, dtype=float).ravel()
            if mu_weights.size != np.size(muk_grid):
                raise ValueError(
                    f"Got {mu_weights.size} mu quadrature weights for {np.size(muk_grid)} nodes."
                )
            if self._old_fftlog:
                raise ValueError("mu quadrature weights are not supported with old_fftlog.")
            self.mu_weights = mu_weights

        # Projection matrix (n_ells, n_mu) of the stacked transform, (2 ell + 1) w_i L_ell(mu_i).
        # Without explicit weights it uses the midpoint weight 1 / n_mu.
        mu_nodes = np.ravel(self.muk_grid)
        stack_weights = np.full(mu_nodes.size, self.dmuk) if mu_weights is None else mu_weights
        self.projection_matrix = np.array(
            [
                (2 * ell + 1) * stack_weights * special.legendre(ell)(mu_nodes)
                for ell in self.ell_vals
            ]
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

        # Explicit quadrature weights use a separate path; the midpoint path below is unchanged
        if self.mu_weights is not None:
            return self._compute_weighted(r_grid, mu_grid, pk, single_ell)

        # Check if we need only one multipole
        ell_vals = self.ell_vals
        if not single_ell < 0:
            assert type(single_ell) is int, "You need to pass an integer"
            ell_vals = [single_ell]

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

    def _compute_weighted(self, r_grid, mu_grid, pk, single_ell=-1):
        """Compute the correlation function of one P(k, mu) with explicit mu weights.

        Same operations as :meth:`compute`, with the multipoles projected with the
        quadrature weights ``mu_weights`` (one row of ``projection_matrix`` per
        multipole) instead of the midpoint rule. This is the single-spectrum reference
        of :meth:`compute_stack`.

        Parameters
        ----------
        r_grid : 1D Array
            Separations r of the output correlation, in Mpc/h, shape (n_r,)
        mu_grid : 1D Array
            Cosines mu = r_par / r of the output correlation, shape (n_r,)
        pk : 2D Array
            Power spectrum on the (mu_k, k) nodes, shape (n_mu, n_k), in (Mpc/h)^3
        single_ell : int, optional
            If >= 0, return the multipole xi_ell(r) of this order only, by default -1

        Returns
        -------
        1D Array
            Correlation function at (r, mu), shape (n_r,)

        Raises
        ------
        VegaBoundsError
            If an r value lies outside the range of the FFTLog output grid.
        """
        ell_vals = self.ell_vals
        if not single_ell < 0:
            if type(single_ell) is not int or single_ell not in self.ell_vals:
                raise ValueError(f"single_ell must be one of {self.ell_vals}, got {single_ell}.")
            ell_vals = (single_ell,)

        mask = r_grid != 0
        full_xi = np.zeros(len(r_grid))
        for ell in ell_vals:
            # Quadrature projection, P_ell(k) = (2 ell + 1) sum_i w_i L_ell(mu_i) P(k, mu_i)
            pk_ell = self.projection_matrix[self.ell_vals.index(ell)] @ pk

            # Hankel transform and cubic interpolation in log r
            r_fft, xi_fft = self.fftlog_objects[ell](pk_ell, extrap=self._extrap)
            xi_interp = interpolate.interp1d(np.log(r_fft), xi_fft, kind="cubic")

            xi_ell = np.zeros(len(r_grid))
            try:
                xi_ell[mask] = xi_interp(np.log(r_grid[mask]))
            except ValueError as exc:
                raise VegaBoundsError from exc

            if not single_ell < 0:
                return xi_ell

            full_xi += xi_ell * self.legendre_xi[ell](mu_grid)

        return full_xi

    def compute_pk_ells_stack(self, pk_stack):
        """Project a stack of P(k, mu) onto Legendre multipoles with one matrix product.

        Parameters
        ----------
        pk_stack : 3D Array
            Stack of power spectra on the (mu_k, k) nodes, shape (n_stack, n_mu, n_k),
            in (Mpc/h)^3 (or per unit coefficient for templates)

        Returns
        -------
        3D Array
            Multipoles P_ell(k), shape (n_stack, n_ells, n_k), for ell in ``ell_vals``,
            with the weights of ``projection_matrix`` (quadrature or midpoint)
        """
        return np.matmul(self.projection_matrix, pk_stack)

    def compute_xi_ells_stack(self, pk_stack):
        """Hankel-transform the multipoles of a stack of P(k, mu).

        Parameters
        ----------
        pk_stack : 3D Array
            Stack of power spectra on the (mu_k, k) nodes, shape (n_stack, n_mu, n_k)

        Returns
        -------
        list of (1D Array, 2D Array)
            For each ell in ``ell_vals``, the FFTLog output separations r_fft (n_fft,),
            in Mpc/h, and the multipoles xi_ell(r_fft) of all members, (n_stack, n_fft).
        """
        pk_ell_stack = self.compute_pk_ells_stack(pk_stack)

        # mcfit transforms the whole stack along the last axis (one batched FFT per ell)
        return [
            self.fftlog_objects[ell](pk_ell_stack[:, i], axis=-1, extrap=self._extrap)
            for i, ell in enumerate(self.ell_vals)
        ]

    def compute_stack(self, r_grid, mu_grid, pk_stack):
        """Compute the correlation functions of a stack of P(k, mu).

        The transform is linear, so every member of the stack (e.g. the EFT core
        spectrum and its additive templates) goes through the same operations in one
        pass: Legendre projection to ell = 0, 2, ..., ell_max with the weights of
        ``projection_matrix`` (one matrix product), mcfit ``P2xi`` of the whole stack,
        cubic interpolation in log r of all members at once (``interp1d(kind='cubic')``
        as in :meth:`compute`) and the Legendre sum at the given (r, mu). Member i equals
        :meth:`compute` (midpoint weights) or the weighted single-spectrum path
        applied to ``pk_stack[i]``, up to roundoff.

        Parameters
        ----------
        r_grid : 1D Array
            Separations r of the output correlation, in Mpc/h, shape (n_r,)
        mu_grid : 1D Array
            Cosines mu = r_par / r of the output correlation, shape (n_r,)
        pk_stack : 3D Array
            Stack of power spectra on the (mu_k, k) nodes, shape (n_stack, n_mu, n_k)

        Returns
        -------
        2D Array
            Correlation functions, shape (n_stack, n_r). Points with r = 0 are zero.

        Raises
        ------
        ValueError
            If used with ``old_fftlog``.
        VegaBoundsError
            If an r value lies outside the range of the FFTLog output grid.
        """
        if self._old_fftlog:
            raise ValueError("The stacked transform is not available with old_fftlog.")

        pk_stack = np.asarray(pk_stack)
        xi_ells_fft = self.compute_xi_ells_stack(pk_stack)

        mask = r_grid != 0
        log_r = np.log(r_grid[mask])
        mu_masked = mu_grid[mask]

        xi_masked = np.zeros((pk_stack.shape[0], log_r.size))
        for ell, (r_fft, xi_fft) in zip(self.ell_vals, xi_ells_fft):
            # One cubic spline in log r for all members of the stack
            xi_interp = interpolate.interp1d(np.log(r_fft), xi_fft, kind="cubic", axis=-1)
            try:
                xi_ell = xi_interp(log_r)
            except ValueError as exc:
                raise VegaBoundsError from exc

            # Legendre sum at the (AP-rescaled) mu of each point (in place, no temporary)
            xi_ell *= self.legendre_xi[ell](mu_masked)
            xi_masked += xi_ell

        xi_stack = np.zeros((pk_stack.shape[0], len(r_grid)))
        xi_stack[:, mask] = xi_masked
        return xi_stack

    @staticmethod
    def Pk2Mp(ar, k, pk, ell_vals, muk, dmuk, tform=None):
        """
        This function is outdated and will be removed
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

    def pk_to_xi_relativistic(self, r_grid, mu_grid, pk, params):
        """Calculate the cross-correlation contribution from
        relativistic effects (Bonvin et al. 2014).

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
            Output xi relativistic
        """
        # Compute the dipole and octupole terms
        ell_vals = [1, 3]
        xi = self.Pk2Mp(r_grid, self.k_grid, pk, ell_vals, self.muk_grid, self.dmuk, tform="rel")

        # Get the relativistic parameters and sum over the monopoles
        A_rel_1 = params["Arel1"]
        A_rel_3 = params["Arel3"]
        xi_rel = A_rel_1 * xi[1 // 2, :] * special.legendre(1)(mu_grid)
        xi_rel += A_rel_3 * xi[3 // 2, :] * special.legendre(3)(mu_grid)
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
        # Compute the monopole and quadrupole terms
        ell_vals = [0, 2]
        xi = self.Pk2Mp(r_grid, self.k_grid, pk, ell_vals, self.muk_grid, self.dmuk, tform="asy")

        # Get the asymmetry parameters and sum over the monopoles
        A_asy_0 = params["Aasy0"]
        A_asy_2 = params["Aasy2"]
        A_asy_3 = params["Aasy3"]
        xi_asy = (A_asy_0 * xi[0, :] - A_asy_2 * xi[1, :]) * r_grid * special.legendre(1)(mu_grid)
        xi_asy += A_asy_3 * xi[1, :] * r_grid * special.legendre(3)(mu_grid)
        return xi_asy
