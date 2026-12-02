"""Plane-wave predictions and plot limits."""

import numpy as np
import pytest

from seisnn.analysis.analytic import PREDICTION_COEFFICIENTS, analytical_mode, plane_wave_predictions, plot_limits


def test_analytical_mode_aliases():
    assert [analytical_mode(v) for v in ("auto", "on", "off", True, False, "yes", "No")] == \
        ["auto", "on", "off", "on", "off", "on", "off"]
    with pytest.raises(ValueError):
        analytical_mode("sometimes")


def test_prediction_coefficients():
    xi = np.array([1.0, -2.0])
    predictions = plane_wave_predictions(xi, 3.0)
    assert PREDICTION_COEFFICIENTS["bulk"] == pytest.approx(4.0 * np.pi)
    assert np.allclose(predictions["bulk+cavern"], 8.0 * np.pi / 3.0 * 3.0 * xi)
    assert np.allclose(predictions["bulk"] - predictions["bulk+cavern"], -predictions["cavern"])


def test_plot_limits_from_p_arrival():
    times = np.linspace(0.0, 12.0, 121)
    sources = [(np.array([0.0, 0.0, 0.0]), 1.0)]
    tmin, tmax = plot_limits(plot_cfg={"p_arrival_lead_s": 1.0}, times=times, location=np.array([3000.0, 0.0, 0.0]),
                             sources=sources, homogeneous_vp=3000.0)
    assert (tmin, tmax) == (1.0, 12.0)                      # 1 s shift + 1 s travel - 1 s lead
    tmin, tmax = plot_limits(plot_cfg={"tmin_s": 2.0, "tmax_s": 5.0}, times=times, location=np.zeros(3),
                             sources=sources, homogeneous_vp=None)
    assert (tmin, tmax) == (2.0, 5.0)
