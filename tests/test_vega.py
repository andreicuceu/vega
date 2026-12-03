from math import isclose

import numpy as np
from astropy.io import fits

from vega import VegaInterface
from vega.utils import find_file


def test_vega_new():
    vega = VegaInterface("full_configs/main.ini")

    loglik = vega.log_lik()
    assert isclose(loglik, -8766.997108462287)

    vega.minimize()

    assert isclose(vega.bestfit.fmin.fval, 0.6409716347033996)


def test_vega_old():
    hdul = fits.open(find_file("data/picca_bench_data.fits"))
    names = ["test_" + str(i) for i in range(8)]
    names.remove("test_3")
    # cross_test_2 and cross_test_7 use the relativistic correction. The picca reference contains
    # the kernel of picca's old fitter, int dk k^2 P j_ell (the old FFTLog did not lower the power
    # of k), with Arel in that normalisation; Vega now uses the Doppler kernel
    # int dk k P j_ell / (2 pi^2), tested in test_xi_relativistic.py. The auto-correlations of these
    # datasets have no relativistic term and are still compared.
    cross_names_relativistic = ("test_2", "test_7")

    vega_auto = VegaInterface("picca_benchmarks/main.ini")

    vega_auto.fiducial["Omega_de"] = None
    xi_vega_auto = vega_auto.compute_model(run_init=True)

    vega_cross = VegaInterface("picca_benchmarks/main_cross.ini")
    vega_cross.fiducial["Omega_de"] = None
    xi_vega_cross = vega_cross.compute_model(run_init=True)

    for name in names:
        xi_picca_auto = np.array(hdul[1].data["auto_" + name])
        assert np.allclose(xi_vega_auto[name], xi_picca_auto)

        if name in cross_names_relativistic:
            continue
        xi_picca_cross = np.array(hdul[2].data["cross_" + name])
        assert np.allclose(xi_vega_cross[name], xi_picca_cross)

    hdul.close()
