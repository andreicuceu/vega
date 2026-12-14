import dataclasses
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

    vega_auto = VegaInterface("picca_benchmarks/main.ini")

    # Einstein-de Sitter growth, as in picca
    vega_auto.set_linear_cosmology(dataclasses.replace(vega_auto.linear_cosmology, Omega_de=None))
    xi_vega_auto = vega_auto.compute_model(run_init=True)

    vega_cross = VegaInterface("picca_benchmarks/main_cross.ini")
    # Einstein-de Sitter growth, as in picca
    vega_cross.set_linear_cosmology(dataclasses.replace(vega_cross.linear_cosmology, Omega_de=None))
    xi_vega_cross = vega_cross.compute_model(run_init=True)

    for name in names:
        xi_picca_auto = np.array(hdul[1].data["auto_" + name])
        xi_picca_cross = np.array(hdul[2].data["cross_" + name])

        assert np.allclose(xi_vega_auto[name], xi_picca_auto)
        assert np.allclose(xi_vega_cross[name], xi_picca_cross)

    hdul.close()
