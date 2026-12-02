"""Material parameters for Salvus: velocities, density and Qp/Qs -> Qkappa/Qmu."""

from __future__ import annotations



def qp_qs_to_qkappa_qmu(
    *, vp: float, vs: float, qp: float, qs: float
) -> tuple[float, float]:
    """Convert isotropic Qp/Qs to the bulk/shear Q values used by Salvus."""
    if min(vp, vs, qp, qs) <= 0.0:
        raise ValueError("VP, VS, QP, and QS must all be positive")
    shear_fraction = (4.0 / 3.0) * (vs / vp) ** 2
    if not 0.0 < shear_fraction < 1.0:
        raise ValueError(
            "QP/QS conversion requires 0 < (4/3)*(VS/VP)^2 < 1"
        )
    inverse_qkappa = (
        1.0 / qp - shear_fraction / qs
    ) / (1.0 - shear_fraction)
    if inverse_qkappa <= 0.0:
        raise ValueError(
            "Configured QP/QS imply a non-positive QKAPPA; check VP, VS, "
            "QP, and QS"
        )
    return 1.0 / inverse_qkappa, qs


def material_properties(
    material: dict, *, attenuation: bool = True
) -> tuple[float, float, float, float | None, float | None]:
    """``(vp, vs, rho, qkappa, qmu)`` of one material ``{name, vp, vs, rho, qp, qs}``

    Without ``attenuation`` the Q values are not needed and returned as None.
    """
    vp = float(material["vp"])
    vs = float(material["vs"])
    rho = float(material["rho"])
    if not attenuation:
        return vp, vs, rho, None, None
    if material.get("qp") is None or material.get("qs") is None:
        raise ValueError(f"material {material.get('name')!r} needs qp and qs for attenuation")
    qkappa, qmu = qp_qs_to_qkappa_qmu(vp=vp, vs=vs, qp=float(material["qp"]), qs=float(material["qs"]))
    return vp, vs, rho, qkappa, qmu


def target_element_size(*, vs_m_s: float, frequency_hz: float, elements_per_wavelength: float) -> float:
    """Element edge [m] = Vs / (f * elements per wavelength)."""
    return vs_m_s / (frequency_hz * elements_per_wavelength)
