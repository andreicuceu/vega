"""Fiducial linear cosmology of a Vega run.

All the quantities Vega derives from the fiducial (template) cosmology are built from one
:class:`LinearCosmology`: the linear and no-wiggle power spectra at the template redshift
``z_fid``, the background parameters entering the growth factor and the data-template
Alcock-Paczynski correction, and the fiducial growth rate, sigma8 and sound horizon. The
FITS template loader (``VegaInterface.read_linear_cosmology``) only supplies these inputs,
and ``VegaInterface.set_linear_cosmology`` installs them for the whole run.

The growth factor is always the one of :func:`vega.utils.growth_function` (eq. 7.77 of
Dodelson's Modern Cosmology, matter + dark energy + curvature, no radiation or massive
neutrinos), or the Einstein-de Sitter solution if ``Omega_de`` is None, so that every
rescaling in redshift made by Vega uses the same D(z).
"""

from dataclasses import dataclass

import numpy as np

from . import utils

# Keys of the ``fiducial`` dictionary filled from a LinearCosmology, with the attribute
# they mirror. They are kept for the code that reads the fiducial dictionary directly.
FIDUCIAL_DICT_KEYS = {
    "k": "k",
    "pk_full": "pk_linear",
    "pk_smooth": "pk_no_wiggle",
    "z_fiducial": "z_fid",
    "Omega_m": "Omega_m",
    "Omega_de": "Omega_de",
    "DM": "DM",
    "DH": "DH",
    "growth_rate": "growth_rate",
    "sigma8": "sigma8",
    "rd_mpc_h": "rd_mpc_h",
}

# Key of the LinearCosmology object in the ``fiducial`` dictionary
LINEAR_COSMOLOGY_KEY = "linear_cosmology"


@dataclass(frozen=True, eq=False)
class LinearPowerAtRedshift:
    """Linear-theory quantities of the fiducial cosmology at one redshift.

    Returned by :meth:`LinearCosmology.at_redshift`. This is the input of a model that
    computes P(k) at the effective redshift of the data, e.g. the one-loop EFT backend.

    Attributes
    ----------
    z : float
        Redshift of the quantities.
    k : ndarray, shape (n_k,)
        Wavenumbers, in h/Mpc (those of the template).
    pk_linear : ndarray, shape (n_k,)
        Linear matter power spectrum at ``z``, in (Mpc/h)^3.
    pk_no_wiggle : ndarray, shape (n_k,)
        No-wiggle (smooth) linear power spectrum at ``z``, in (Mpc/h)^3.
    growth_factor_ratio : float
        D(z) / D(z_fid), with the growth factor of :func:`vega.utils.growth_function`.
    growth_rate : float or None
        Fiducial linear growth rate at ``z``, anchored to the template:
        f_fid(z) = f_fid(z_fid) f_V(z) / f_V(z_fid), with f_V = dlnD/dlna of Vega's growth
        function (:meth:`LinearCosmology.template_growth_rate_at`). It equals the template
        f (``F_ZREF``) at z = z_fid. None if the fiducial f is not known.
    sigma8 : float or None
        sigma8(z), or None if the fiducial sigma8 is not known.
    rd_mpc_h : float or None
        Sound horizon at the drag epoch, in Mpc/h (redshift independent), or None.
    """

    z: float
    k: np.ndarray
    pk_linear: np.ndarray
    pk_no_wiggle: np.ndarray
    growth_factor_ratio: float
    growth_rate: float | None
    sigma8: float | None
    rd_mpc_h: float | None


@dataclass(frozen=True, eq=False)
class LinearCosmology:
    """Fiducial linear cosmology: the explicit inputs of everything Vega derives from it.

    Instances are immutable; use ``dataclasses.replace`` to build a modified cosmology and
    install it with ``VegaInterface.set_linear_cosmology``. The arrays are stored as given
    (no copy) and must not be modified in place.

    Attributes
    ----------
    k : ndarray, shape (n_k,)
        Wavenumbers of the template, in h/Mpc, strictly increasing.
    pk_linear : ndarray, shape (n_k,)
        Linear matter power spectrum at ``z_fid``, in (Mpc/h)^3 (FITS column ``PK``).
    pk_no_wiggle : ndarray, shape (n_k,)
        No-wiggle (smooth) linear power spectrum at ``z_fid``, in (Mpc/h)^3 (FITS column
        selected with ``no-wiggle-column`` in ``[fiducial]``, by default ``PKNW`` in runs
        with one-loop EFT correlations and ``PKSB`` otherwise).
    z_fid : float
        Redshift of the template (FITS keyword ``ZREF``).
    Omega_m : float or None, optional
        Matter density parameter at z = 0 (``OM``). None (default) only for hand-made
        fiducials without a background, which then use Einstein-de Sitter growth.
    Omega_de : float or None, optional
        Dark-energy density parameter at z = 0 (``OL``). None (default) selects
        Einstein-de Sitter growth, D proportional to 1 / (1 + z).
    DM : float or None
        Comoving transverse distance to ``z_fid``, in Mpc/h (``DM``). Needed only for the
        data-template AP correction.
    DH : float or None
        Hubble distance c / H(z_fid), in Mpc/h (``DH``). Needed only for the data-template
        AP correction.
    growth_rate : float or None, optional
        Linear growth rate f at ``z_fid`` (``F_ZREF``), by default None (unknown).
    sigma8 : float or None, optional
        sigma8 at ``z_fid`` (``SIGMA8_ZREF``), by default None (unknown).
    rd_mpc_h : float or None, optional
        Sound horizon at the drag epoch in Mpc/h (``RDRAG`` [Mpc] times h = H0 / 100), by
        default None (unknown).

    Notes
    -----
    ``growth_rate``, ``sigma8`` and ``rd_mpc_h`` are optional because older templates lack
    them; the models that need them (the one-loop EFT backend) must check that they are
    set. With dark energy, ``Omega_m`` must be given.
    """

    k: np.ndarray
    pk_linear: np.ndarray
    pk_no_wiggle: np.ndarray
    z_fid: float
    Omega_m: float | None = None
    Omega_de: float | None = None
    DM: float | None = None
    DH: float | None = None
    growth_rate: float | None = None
    sigma8: float | None = None
    rd_mpc_h: float | None = None

    def __post_init__(self):
        """Check the shapes of the power spectra and the background parameters.

        Raises
        ------
        ValueError
            If the arrays are not one-dimensional with the same length, or if
            ``Omega_de`` is given without ``Omega_m``.
        """
        k_size = np.shape(self.k)
        if len(k_size) != 1:
            raise ValueError(f"LinearCosmology.k must be one-dimensional, got shape {k_size}.")
        for name in ("pk_linear", "pk_no_wiggle"):
            if np.shape(getattr(self, name)) != k_size:
                raise ValueError(
                    f"LinearCosmology.{name} has shape {np.shape(getattr(self, name))}, "
                    f"but k has shape {k_size}."
                )
        if self.Omega_de is not None and self.Omega_m is None:
            raise ValueError("LinearCosmology needs Omega_m when Omega_de is given.")

    def growth_factor_ratio(self, z, z_ref=None):
        """Compute the ratio of linear growth factors D(z) / D(z_ref).

        Parameters
        ----------
        z : float or array_like
            Redshift(s) at which the growth factor is evaluated.
        z_ref : float, optional
            Normalization redshift, by default ``z_fid``.

        Returns
        -------
        float or ndarray
            Dimensionless D(z) / D(z_ref) from :func:`vega.utils.normalized_growth_factor`,
            with the shape of ``z``.
        """
        if z_ref is None:
            z_ref = self.z_fid
        return utils.normalized_growth_factor(z, z_ref, self.Omega_m, self.Omega_de)

    def growth_rate_at(self, z):
        """Compute the linear growth rate f = dlnD/dlna of Vega's growth function.

        For the growth factor of :func:`vega.utils.growth_function`,
        D(a) = (5/2) Omega_m E(a) I(a) with I(a) = int_0^a da' / (a' E(a'))^3, the
        logarithmic derivative is exact:

            f = dlnE/dlna + 5 Omega_m / (2 a^2 E(a)^2 D(a)),
            dlnE/dlna = -(3 Omega_m a^-3 + 2 Omega_k a^-2) / (2 E^2),

        with Omega_k = 1 - Omega_m - Omega_de and D the unnormalized growth function. This
        is therefore the growth rate consistent with every growth-factor rescaling made in
        Vega. It neglects radiation and the scale dependence due to massive neutrinos, so
        it differs from a Boltzmann-code f (e.g. ``F_ZREF`` = fsigma8 / sigma8 from CAMB) at
        the 1e-3 level (-1.16e-3 for the DESI 2024 Planck18 template at z = 2.33). Without
        dark energy (Einstein-de Sitter) f = 1.

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        float
            Dimensionless growth rate f(z).
        """
        if self.Omega_de is None:
            return 1.0

        scale_factor = 1.0 / (1.0 + z)
        hubble_ratio = utils.hubble(z, self.Omega_m, self.Omega_de)
        omega_k = 1.0 - self.Omega_m - self.Omega_de

        # Logarithmic derivative of E(a) = H(a) / H0
        dlnE_dlna = -(3 * self.Omega_m * scale_factor**-3 + 2 * omega_k * scale_factor**-2) / (
            2 * hubble_ratio**2
        )

        # Growth integral term, written with the (unnormalized) interpolated growth factor
        growth_factor = float(utils.growth_function(z, self.Omega_m, self.Omega_de))
        integral_term = 5 * self.Omega_m / (2 * scale_factor**2 * hubble_ratio**2 * growth_factor)

        return float(dlnE_dlna + integral_term)

    def template_growth_rate_at(self, z):
        """Fiducial growth rate at redshift z, anchored to the template growth rate.

        The template f (``growth_rate``, e.g. ``F_ZREF`` = fsigma8 / sigma8 from CAMB, with
        massive neutrinos) is carried to z with the redshift dependence of the growth rate
        f_V of Vega's growth function (:meth:`growth_rate_at`):

            f_fid(z) = f_fid(z_fid) f_V(z) / f_V(z_fid).

        It therefore equals the template f exactly at z = z_fid, whereas f_V(z_fid) differs
        from it at the 1e-3 level. This is the fiducial f of the models evaluated at z_eff
        (one-loop EFT backend, and ``growth_rate`` with ``use_template_growth_rate``).

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        float or None
            Dimensionless fiducial growth rate at z, or None if ``growth_rate`` is not set.
        """
        if self.growth_rate is None:
            return None
        if z == self.z_fid:
            return float(self.growth_rate)
        return float(self.growth_rate * self.growth_rate_at(z) / self.growth_rate_at(self.z_fid))

    def sigma8_at(self, z):
        """Rescale the fiducial sigma8 to redshift z with the growth factor.

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        float or None
            sigma8(z) = sigma8(z_fid) D(z) / D(z_fid), or None if ``sigma8`` is not set.
        """
        if self.sigma8 is None:
            return None
        return float(self.sigma8 * self.growth_factor_ratio(z))

    def pk_linear_eds_rescaled(self, z):
        """Linear power spectrum rescaled to z with the Einstein-de Sitter growth factor.

        This is the P_lin(k, z_eff) of the Arinyo et al. (2015) non-linear model, kept with
        its historical EdS factor ((1 + z_fid) / (1 + z))^2, which differs from the growth
        factor of Vega by ~1e-3 for z - z_fid ~ 0.1. Models at z_eff that need the
        consistent growth use :meth:`at_redshift`.

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        ndarray, shape (n_k,)
            Rescaled linear power spectrum, in (Mpc/h)^3.
        """
        return self.pk_linear * ((1 + self.z_fid) / (1.0 + z)) ** 2

    def at_redshift(self, z):
        """Compute the linear-theory inputs of a model evaluated at redshift z.

        P_lin and P_nw are rescaled by [D(z) / D(z_fid)]^2 and sigma8 by D(z) / D(z_fid)
        with Vega's growth function. The growth rate is the fiducial f anchored to the
        template (:meth:`template_growth_rate_at`): the template f at z_fid, carried to z
        with the z dependence of Vega's growth rate f_V. It is None if the fiducial f is
        not known. The unanchored f_V(z) is available from :meth:`growth_rate_at`.

        Parameters
        ----------
        z : float
            Redshift, e.g. the effective redshift of the data.

        Returns
        -------
        LinearPowerAtRedshift
            The rescaled linear power spectra, growth rate, sigma8 and sound horizon.
        """
        growth_ratio = float(self.growth_factor_ratio(z))
        power_ratio = growth_ratio**2

        return LinearPowerAtRedshift(
            z=float(z),
            k=self.k,
            pk_linear=self.pk_linear * power_ratio,
            pk_no_wiggle=self.pk_no_wiggle * power_ratio,
            growth_factor_ratio=growth_ratio,
            growth_rate=self.template_growth_rate_at(z),
            sigma8=self.sigma8_at(z),
            rd_mpc_h=self.rd_mpc_h,
        )

    def fiducial_entries(self):
        """Return the ``fiducial`` dictionary entries mirrored from this cosmology.

        Entries whose attribute is None are omitted, so that the existing tests of the form
        ``"growth_rate" in fiducial`` keep their meaning.

        Returns
        -------
        dict
            Keys of :data:`FIDUCIAL_DICT_KEYS` mapped to the corresponding attributes, and
            :data:`LINEAR_COSMOLOGY_KEY` mapped to this object.
        """
        entries = {
            key: getattr(self, attribute)
            for key, attribute in FIDUCIAL_DICT_KEYS.items()
            if getattr(self, attribute) is not None
        }
        entries[LINEAR_COSMOLOGY_KEY] = self
        return entries

    @classmethod
    def from_fiducial_dict(cls, fiducial):
        """Build a LinearCosmology from the entries of a hand-made fiducial dictionary.

        Compatibility path for objects (``PowerSpectrum``, ``CorrelationFunction``) built
        directly from a dictionary with the legacy keys (``k``, ``pk_full``, ``pk_smooth``,
        ``z_fiducial`` and optionally the others of :data:`FIDUCIAL_DICT_KEYS`), as in some
        tests. ``VegaInterface`` always stores the object itself in the dictionary.

        Parameters
        ----------
        fiducial : dict
            Fiducial dictionary with at least ``k``, ``pk_full``, ``pk_smooth`` and
            ``z_fiducial``.

        Returns
        -------
        LinearCosmology
        """
        attributes = {
            attribute: fiducial.get(key)
            for key, attribute in FIDUCIAL_DICT_KEYS.items()
            if key in fiducial
        }
        return cls(**attributes)


def get_linear_cosmology(fiducial):
    """Return the LinearCosmology of a fiducial dictionary.

    If the dictionary holds a LinearCosmology (set by ``VegaInterface.set_linear_cosmology``),
    it is returned after checking that the mirrored legacy entries were not modified
    independently: a changed ``fiducial['Omega_de']`` or ``fiducial['pk_full']`` would
    otherwise be silently ignored by the models. Otherwise one is built from the legacy
    entries (:meth:`LinearCosmology.from_fiducial_dict`).

    Parameters
    ----------
    fiducial : dict
        Fiducial dictionary of the run.

    Returns
    -------
    LinearCosmology

    Raises
    ------
    ValueError
        If a mirrored entry differs from the stored LinearCosmology.
    """
    linear_cosmology = fiducial.get(LINEAR_COSMOLOGY_KEY)
    if linear_cosmology is None:
        return LinearCosmology.from_fiducial_dict(fiducial)

    for key, attribute in FIDUCIAL_DICT_KEYS.items():
        stored_value = getattr(linear_cosmology, attribute)
        dict_value = fiducial.get(key)
        if isinstance(stored_value, np.ndarray):
            is_consistent = dict_value is stored_value
        else:
            is_consistent = dict_value == stored_value or (
                dict_value is None and stored_value is None
            )
        if not is_consistent:
            raise ValueError(
                f"fiducial['{key}'] differs from the installed linear cosmology "
                f"(LinearCosmology.{attribute}). Change the fiducial cosmology with "
                "VegaInterface.set_linear_cosmology instead of editing the fiducial dictionary."
            )
    return linear_cosmology
