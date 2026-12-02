"""Material helpers."""

import pytest

from seisnn.mesh.materials import material_properties, qp_qs_to_qkappa_qmu, target_element_size


def test_material_helpers():
    assert target_element_size(vs_m_s=1700.0, frequency_hz=5.0, elements_per_wavelength=1.5) == pytest.approx(226.6667, rel=1e-6)
    qkappa, qmu = qp_qs_to_qkappa_qmu(vp=3000.0, vs=1700.0, qp=300.0, qs=150.0)
    assert qmu == 150.0 and qkappa > 300.0
    with pytest.raises(ValueError):
        qp_qs_to_qkappa_qmu(vp=3000.0, vs=1700.0, qp=1000.0, qs=10.0)   # implies a negative Qkappa


def test_material_properties_from_dicts():
    material = {"name": "crust", "vp": 3000.0, "vs": 1700.0, "rho": 2700.0, "qp": 300.0, "qs": 150.0}
    assert material_properties(material, attenuation=False) == (3000.0, 1700.0, 2700.0, None, None)
    assert material_properties(material)[3:] == qp_qs_to_qkappa_qmu(vp=3000.0, vs=1700.0, qp=300.0, qs=150.0)
    with pytest.raises(ValueError):
        material_properties({"name": "x", "vp": 3000.0, "vs": 1700.0, "rho": 2700.0})
