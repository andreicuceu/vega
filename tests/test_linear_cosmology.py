"""Tests of the fiducial linear cosmology (``vega.linear_cosmology``) and its entry point.

Covered:

- the redshift rescaling of ``LinearCosmology`` against an independent quadrature of the
  growth factor (D-ratio of P_lin, P_nw and sigma8; f = dlnD/dlna against a finite
  difference) and the growth rate at z_fid against the Boltzmann-code ``F_ZREF``;
- the [fiducial] loader: optional keywords, unit conversion of RDRAG, config overrides,
  selection of the no-wiggle column, templates without the optional keywords;
- the growth normalization redshift of ``CorrelationFunction``;
- ``VegaInterface.set_linear_cosmology``: reinstalling a cosmology reproduces the model
  bit for bit, a changed cosmology changes it, the fast-metal caches are reset, and direct
  edits of the fiducial dictionary are refused.
"""

import configparser
import dataclasses

import numpy as np
import pytest
from astropy.io import fits
from scipy.integrate import quad

from vega import VegaInterface
from vega.linear_cosmology import get_linear_cosmology
from vega.utils import find_file

from .test_metals import FAST, build_interface, full_configs_main

DESI_TEMPLATE = "Planck18/DESI-2024_z_2.33.fits"


def fiducial_section(**options):
    """Build a [fiducial] config section.

    Parameters
    ----------
    **options : str
        Options of the section; ``filename`` defaults to the DESI 2024 template.

    Returns
    -------
    configparser.SectionProxy
        The [fiducial] section.
    """
    config = configparser.ConfigParser()
    config.optionxform = lambda option: option
    config["fiducial"] = {"filename": DESI_TEMPLATE} | options
    return config["fiducial"]


def independent_growth_factor(z, Omega_m, Omega_de):
    """Unnormalized linear growth factor by direct quadrature (Dodelson eq. 7.77).

    Independent of ``vega.utils`` (no interpolation): D(a) = (5/2) Omega_m E(a)
    int_0^a da' / (a' E(a'))^3, with E^2 = Omega_m a^-3 + Omega_k a^-2 + Omega_de.

    Parameters
    ----------
    z : float
        Redshift.
    Omega_m, Omega_de : float
        Density parameters at z = 0.

    Returns
    -------
    float
        Growth factor (arbitrary normalization, common to all redshifts).
    """
    Omega_k = 1 - Omega_m - Omega_de

    def hubble_ratio(scale_factor):
        return np.sqrt(Omega_m * scale_factor**-3 + Omega_k * scale_factor**-2 + Omega_de)

    scale_factor = 1 / (1 + z)
    integral = quad(
        lambda a: 1 / (a * hubble_ratio(a)) ** 3, 0, scale_factor, epsabs=0, epsrel=1e-12
    )[0]
    return 2.5 * Omega_m * hubble_ratio(scale_factor) * integral


@pytest.fixture(scope="module")
def desi_cosmology():
    """LinearCosmology read from the DESI 2024 Planck18 template (z_fid = 2.33)."""
    return VegaInterface.read_linear_cosmology(fiducial_section())


# ----------------------------------------------------------------------------------------------
# Redshift rescaling
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("z", [2.0, 2.33, 2.5, 3.2])
def test_rescaling_matches_independent_growth_factor(desi_cosmology, z):
    """P_lin, P_nw and sigma8 at z scale with the quadrature growth factor D(z) / D(z_fid)."""
    cosmo = desi_cosmology
    expected_ratio = independent_growth_factor(
        z, cosmo.Omega_m, cosmo.Omega_de
    ) / independent_growth_factor(cosmo.z_fid, cosmo.Omega_m, cosmo.Omega_de)

    rescaled = cosmo.at_redshift(z)

    # The interpolated growth function of vega.utils agrees with the quadrature to ~1e-8
    assert rescaled.growth_factor_ratio == pytest.approx(expected_ratio, rel=1e-7)
    np.testing.assert_allclose(
        rescaled.pk_linear, cosmo.pk_linear * expected_ratio**2, rtol=2e-7, atol=0
    )
    np.testing.assert_allclose(
        rescaled.pk_no_wiggle, cosmo.pk_no_wiggle * expected_ratio**2, rtol=2e-7, atol=0
    )
    assert rescaled.sigma8 == pytest.approx(cosmo.sigma8 * expected_ratio, rel=1e-7)
    assert rescaled.rd_mpc_h == cosmo.rd_mpc_h
    np.testing.assert_array_equal(rescaled.k, cosmo.k)


def test_rescaling_at_z_fid_is_identity(desi_cosmology):
    """At z_fid the rescaled spectra equal the template ones bit for bit."""
    rescaled = desi_cosmology.at_redshift(desi_cosmology.z_fid)

    assert rescaled.growth_factor_ratio == 1.0
    np.testing.assert_array_equal(rescaled.pk_linear, desi_cosmology.pk_linear)
    np.testing.assert_array_equal(rescaled.pk_no_wiggle, desi_cosmology.pk_no_wiggle)
    assert rescaled.sigma8 == desi_cosmology.sigma8


@pytest.mark.parametrize("z", [0.5, 2.0, 2.33, 3.2])
def test_growth_rate_matches_finite_difference(desi_cosmology, z):
    """f(z) = dlnD/dlna matches a central difference of the quadrature growth factor."""
    cosmo = desi_cosmology
    step = 1e-4
    ln_a = -np.log1p(z)
    ln_growth_plus = np.log(
        independent_growth_factor(np.exp(-(ln_a + step)) - 1, cosmo.Omega_m, cosmo.Omega_de)
    )
    ln_growth_minus = np.log(
        independent_growth_factor(np.exp(-(ln_a - step)) - 1, cosmo.Omega_m, cosmo.Omega_de)
    )
    expected_growth_rate = (ln_growth_plus - ln_growth_minus) / (2 * step)

    assert cosmo.growth_rate_at(z) == pytest.approx(expected_growth_rate, rel=1e-8)


def test_growth_rate_at_z_fid_close_to_template(desi_cosmology):
    """At z_fid the f of Vega's growth function agrees with the CAMB F_ZREF to < 2e-3.

    For the DESI 2024 template the relative difference is -1.16e-3. CAMB's F_ZREF is
    fsigma8 / sigma8, with massive neutrinos and radiation, neither of which is in the
    growth function of Vega (matter + Lambda + curvature, Dodelson eq. 7.77).
    """
    growth_rate = desi_cosmology.growth_rate_at(desi_cosmology.z_fid)
    assert growth_rate == pytest.approx(desi_cosmology.growth_rate, rel=2e-3)


@pytest.mark.parametrize("z", [2.0, 2.33, 2.5, 3.2])
def test_template_growth_rate_is_anchored_to_the_template(desi_cosmology, z):
    """f_fid(z) = F_ZREF f_V(z) / f_V(z_fid): exactly F_ZREF at z_fid, f_V's z dependence."""
    cosmo = desi_cosmology
    expected = cosmo.growth_rate * cosmo.growth_rate_at(z) / cosmo.growth_rate_at(cosmo.z_fid)

    assert cosmo.template_growth_rate_at(z) == pytest.approx(expected, rel=1e-14)
    assert cosmo.at_redshift(z).growth_rate == cosmo.template_growth_rate_at(z)
    if z == cosmo.z_fid:
        assert cosmo.at_redshift(z).growth_rate == cosmo.growth_rate


def test_einstein_de_sitter_rescaling(desi_cosmology):
    """Without dark energy, D is proportional to 1 / (1 + z) and f = 1."""
    eds_cosmology = dataclasses.replace(desi_cosmology, Omega_de=None)
    rescaled = eds_cosmology.at_redshift(2.5)

    expected_ratio = (1 + eds_cosmology.z_fid) / (1 + 2.5)
    assert rescaled.growth_factor_ratio == pytest.approx(expected_ratio, rel=1e-15)
    assert eds_cosmology.growth_rate_at(2.5) == 1.0

    # f_V = 1 at all z, so the anchored fiducial f is the template one
    assert rescaled.growth_rate == eds_cosmology.growth_rate


def test_unknown_optional_quantities_stay_unknown(desi_cosmology):
    """Without fiducial f, sigma8 and r_d, the rescaled quantities are None as well."""
    bare_cosmology = dataclasses.replace(
        desi_cosmology, growth_rate=None, sigma8=None, rd_mpc_h=None
    )
    rescaled = bare_cosmology.at_redshift(2.5)

    assert rescaled.growth_rate is None
    assert rescaled.sigma8 is None
    assert rescaled.rd_mpc_h is None


def test_inconsistent_shapes_raise(desi_cosmology):
    """Power spectra with a length different from k are refused."""
    with pytest.raises(ValueError, match="pk_no_wiggle"):
        dataclasses.replace(desi_cosmology, pk_no_wiggle=desi_cosmology.pk_no_wiggle[:-1])


# ----------------------------------------------------------------------------------------------
# [fiducial] loader
# ----------------------------------------------------------------------------------------------


def test_loader_reads_optional_keywords(desi_cosmology):
    """F_ZREF, SIGMA8_ZREF and RDRAG (converted from Mpc to Mpc/h) are read."""
    with fits.open(find_file(DESI_TEMPLATE)) as hdul:
        header = hdul[1].header
        expected_rd = header["RDRAG"] * header["H0"] / 100
        np.testing.assert_array_equal(desi_cosmology.pk_no_wiggle, hdul[1].data["PKSB"])
        np.testing.assert_array_equal(desi_cosmology.pk_linear, hdul[1].data["PK"])

        assert desi_cosmology.growth_rate == header["F_ZREF"]
        assert desi_cosmology.sigma8 == header["SIGMA8_ZREF"]
        assert desi_cosmology.z_fid == header["ZREF"]
        assert desi_cosmology.DM == header["DM"]
        assert desi_cosmology.DH == header["DH"]

    # The sound horizon in Mpc/h is consistent with the DH / r_d of the header
    assert desi_cosmology.rd_mpc_h == expected_rd
    assert desi_cosmology.DH / desi_cosmology.rd_mpc_h == pytest.approx(header["DHORD"], rel=1e-10)


def test_loader_overrides():
    """growth-rate, sigma8 and rd-mpc-h in [fiducial] override the template keywords."""
    cosmology = VegaInterface.read_linear_cosmology(
        fiducial_section(**{"growth-rate": "0.9", "sigma8": "0.3", "rd-mpc-h": "100.0"})
    )
    assert cosmology.growth_rate == 0.9
    assert cosmology.sigma8 == 0.3
    assert cosmology.rd_mpc_h == 100.0


def test_loader_no_wiggle_column(tmp_path):
    """no-wiggle-column selects the column of pk_smooth; a missing column raises."""
    # Template with an extra no-wiggle column (PKNW = 2 PKSB) and no optional keywords
    with fits.open(find_file(DESI_TEMPLATE)) as hdul:
        columns = [
            fits.Column(name=name, format="D", array=hdul[1].data[name])
            for name in ("K", "PK", "PKSB")
        ]
        columns.append(fits.Column(name="PKNW", format="D", array=2 * hdul[1].data["PKSB"]))
        table = fits.BinTableHDU.from_columns(columns)
        for keyword in ("ZREF", "OM", "OL", "DM", "DH"):
            table.header[keyword] = hdul[1].header[keyword]
        pksb = np.array(hdul[1].data["PKSB"])

    template_path = tmp_path / "template_without_optional_keywords.fits"
    table.writeto(template_path)

    cosmology = VegaInterface.read_linear_cosmology(
        fiducial_section(filename=str(template_path), **{"no-wiggle-column": "PKNW"})
    )
    np.testing.assert_array_equal(cosmology.pk_no_wiggle, 2 * pksb)

    # Templates without F_ZREF, SIGMA8_ZREF and RDRAG are valid
    assert cosmology.growth_rate is None
    assert cosmology.sigma8 is None
    assert cosmology.rd_mpc_h is None

    with pytest.raises(ValueError, match="no-wiggle-column"):
        VegaInterface.read_linear_cosmology(
            fiducial_section(filename=str(template_path), **{"no-wiggle-column": "PKSBR"})
        )


def test_loader_default_no_wiggle_column(tmp_path):
    """The default no-wiggle column is PKNW with EFT correlations and PKSB otherwise."""
    with fits.open(find_file(DESI_TEMPLATE)) as hdul:
        columns = [
            fits.Column(name=name, format="D", array=hdul[1].data[name])
            for name in ("K", "PK", "PKSB")
        ]
        columns.append(fits.Column(name="PKNW", format="D", array=2 * hdul[1].data["PKSB"]))
        table = fits.BinTableHDU.from_columns(columns)
        for keyword in ("ZREF", "OM", "OL", "DM", "DH"):
            table.header[keyword] = hdul[1].header[keyword]
        pksb = np.array(hdul[1].data["PKSB"])

    template_path = tmp_path / "template_with_pknw.fits"
    table.writeto(template_path)

    standard_cosmology = VegaInterface.read_linear_cosmology(
        fiducial_section(filename=str(template_path))
    )
    np.testing.assert_array_equal(standard_cosmology.pk_no_wiggle, pksb)

    eft_cosmology = VegaInterface.read_linear_cosmology(
        fiducial_section(filename=str(template_path)), uses_eft=True
    )
    np.testing.assert_array_equal(eft_cosmology.pk_no_wiggle, 2 * pksb)

    # An explicit option overrides the default
    eft_sideband_cosmology = VegaInterface.read_linear_cosmology(
        fiducial_section(filename=str(template_path), **{"no-wiggle-column": "PKSB"}),
        uses_eft=True,
    )
    np.testing.assert_array_equal(eft_sideband_cosmology.pk_no_wiggle, pksb)

    # A template without PKNW (e.g. the DESI 2024 one) fails with the EFT default
    with pytest.raises(ValueError, match="default PKNW"):
        VegaInterface.read_linear_cosmology(fiducial_section(), uses_eft=True)


# ----------------------------------------------------------------------------------------------
# Entry point and growth normalization (lightweight Lya x Lya configuration without metals)
# ----------------------------------------------------------------------------------------------


@pytest.fixture
def lya_interface():
    """VegaInterface of the small Lya x Lya test configuration (PlanckDR16 template)."""
    return VegaInterface(find_file("configs/main.ini"))


def test_fiducial_dictionary_mirrors_linear_cosmology(lya_interface):
    """The legacy fiducial keys are the arrays and values of the installed cosmology."""
    cosmology = lya_interface.linear_cosmology
    fiducial = lya_interface.fiducial

    assert fiducial["pk_full"] is cosmology.pk_linear
    assert fiducial["pk_smooth"] is cosmology.pk_no_wiggle
    assert fiducial["k"] is cosmology.k
    assert fiducial["z_fiducial"] == cosmology.z_fid

    # PlanckDR16.fits has no F_ZREF: the [parameters] growth rate is the fiducial f
    assert cosmology.growth_rate == lya_interface.params["growth_rate"]

    # Quantities at z_eff for the models computed there
    linear_power = fiducial["linear_power_z_eff"]
    assert linear_power.z == fiducial["z_eff"]
    np.testing.assert_array_equal(
        linear_power.pk_linear, cosmology.at_redshift(fiducial["z_eff"]).pk_linear
    )


def test_reinstalling_the_cosmology_is_bitwise_neutral(lya_interface):
    """A changed cosmology changes the model; the original one restores it bit for bit."""
    reference_model = lya_interface.compute_model(run_init=False)
    original_cosmology = lya_interface.linear_cosmology

    # A different background changes the growth scaling and the Arinyo P_lin(z_eff)
    lya_interface.set_linear_cosmology(dataclasses.replace(original_cosmology, Omega_m=0.25))
    changed_model = lya_interface.compute_model(run_init=False)
    assert not np.array_equal(changed_model["lyaxlya"], reference_model["lyaxlya"])

    # Recreating the models from the installed cosmology gives the same result
    recreated_model = lya_interface.compute_model(run_init=True)
    np.testing.assert_array_equal(recreated_model["lyaxlya"], changed_model["lyaxlya"])

    lya_interface.set_linear_cosmology(original_cosmology)
    restored_model = lya_interface.compute_model(run_init=False)
    np.testing.assert_array_equal(restored_model["lyaxlya"], reference_model["lyaxlya"])


def test_edited_fiducial_dictionary_raises(lya_interface):
    """Editing a mirrored fiducial entry instead of calling set_linear_cosmology is refused."""
    Omega_de = lya_interface.linear_cosmology.Omega_de
    lya_interface.fiducial["Omega_de"] = None
    with pytest.raises(ValueError, match="set_linear_cosmology"):
        lya_interface.compute_model(run_init=True)

    lya_interface.fiducial["Omega_de"] = Omega_de
    lya_interface.fiducial["pk_full"] = lya_interface.fiducial["pk_full"].copy()
    with pytest.raises(ValueError, match="pk_full"):
        get_linear_cosmology(lya_interface.fiducial)


def test_growth_normalization_redshift(lya_interface):
    """The per-bin growth D^2(z) / D^2(z_norm) is normalized at the chosen redshift."""
    correlation = lya_interface.models["lyaxlya"].Xi_core
    cosmology = lya_interface.linear_cosmology
    z_grid = correlation._z
    z_eff = lya_interface.fiducial["z_eff"]
    default_growth = correlation.xi_growth.copy()

    # Default: normalized at the template redshift
    assert correlation.growth_normalization_redshift == cosmology.z_fid
    np.testing.assert_array_equal(
        default_growth, cosmology.growth_factor_ratio(z_grid, cosmology.z_fid) ** 2
    )

    # Normalized at z_eff: equal to one at z_eff, and differs from the default by the
    # constant factor [D(z_fid) / D(z_eff)]^2
    correlation.set_growth_normalization(z_eff)
    assert correlation.growth_normalization_redshift == z_eff
    np.testing.assert_allclose(
        correlation.xi_growth, cosmology.growth_factor_ratio(z_grid, z_eff) ** 2, rtol=1e-14
    )
    constant_factor = cosmology.growth_factor_ratio(cosmology.z_fid, z_eff) ** 2
    np.testing.assert_allclose(correlation.xi_growth, default_growth * constant_factor, rtol=1e-12)

    # Kept through a reinstallation of the cosmology; None restores the default
    lya_interface.set_linear_cosmology(cosmology)
    assert correlation.growth_normalization_redshift == z_eff
    correlation.set_growth_normalization(None)
    np.testing.assert_array_equal(correlation.xi_growth, default_growth)


def test_growth_normalization_constructor_argument(lya_interface):
    """The growth normalization redshift can be given when the correlation is built."""
    model = lya_interface.models["lyaxlya"]
    corr_item = lya_interface.corr_items["lyaxlya"]
    z_norm = 2.5

    from vega.correlation_func import CorrelationFunction

    correlation = CorrelationFunction(
        corr_item.config["model"],
        lya_interface.fiducial,
        corr_item.model_coordinates,
        lya_interface.scale_params,
        corr_item.tracer1,
        corr_item.tracer2,
        cosmo=corr_item.cosmo,
        full_config=corr_item.config,
        growth_normalization_redshift=z_norm,
    )

    expected_growth = (
        lya_interface.linear_cosmology.growth_factor_ratio(
            corr_item.model_coordinates.z_grid, z_norm
        )
        ** 2
    )
    np.testing.assert_array_equal(correlation.xi_growth, expected_growth)
    assert not np.array_equal(correlation.xi_growth, model.Xi_core.xi_growth)


# ----------------------------------------------------------------------------------------------
# Fast metals
# ----------------------------------------------------------------------------------------------


def test_set_linear_cosmology_resets_fast_metal_shapes(tmp_path):
    """The frozen fast-metal shapes are recomputed after a change of the linear cosmology."""
    vega, _ = build_interface(full_configs_main(tmp_path, corr_edits=FAST))
    metals = vega.models["lyalya_lyalya"].metals
    assert metals.fast_metals

    reference_model = vega.compute_model(run_init=False)
    assert metals.cache_xi_metal_metal
    original_cosmology = vega.linear_cosmology

    # Fiducial f of the metal terms and shapes follow the new cosmology
    scaled_cosmology = dataclasses.replace(
        original_cosmology,
        pk_linear=1.1 * original_cosmology.pk_linear,
        growth_rate=0.9,
    )
    vega.set_linear_cosmology(scaled_cosmology)
    assert metals.growth_rate == 0.9
    assert not metals.cache_xi_metal_metal

    changed_model = vega.compute_model(run_init=False)
    assert not np.array_equal(changed_model["lyalya_lyalya"], reference_model["lyalya_lyalya"])

    # Back to the original cosmology: bitwise the reference model
    vega.set_linear_cosmology(original_cosmology)
    restored_model = vega.compute_model(run_init=False)
    np.testing.assert_array_equal(restored_model["lyalya_lyalya"], reference_model["lyalya_lyalya"])
