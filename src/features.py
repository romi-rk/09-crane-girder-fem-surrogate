"""Physics based input features for the surrogate models (kept in its own module so the
saved models can be loaded from any script)."""
import numpy as np

from girder_model import E_MOD, G_ACC, RHO, GirderDesign


def physics_features(X: np.ndarray) -> np.ndarray:
    """Engineering features from the raw inputs (columns of INPUTS), returned in log space.

    Besides the seven inputs: web and flange slenderness, wheel load per web thickness
    squared (patch loading), bay aspect ratio and the four Timoshenko beam theory results.
    The GP then only has to learn the correction to classical theory.
    """
    L, h, b, tw, tf, cap, a = X.T
    d = GirderDesign()
    Iy = 2 * b * tf * (h / 2) ** 2 + 2 * b * tf ** 3 / 12 + 2 * tw * h ** 3 / 12
    Iz = 2 * tf * b ** 3 / 12 + 2 * h * tw * (b / 2) ** 2
    G = E_MOD / 2.6
    As = 2 * h * tw
    nb = np.maximum(1, np.round(L / a))
    mass = (2 * L * h * tw + 2 * L * b * tf + (nb + 1) * b * h * d.t_diaphragm) * RHO
    m_line = mass / L
    q = m_line * G_ACC
    F = cap * (1 + d.trolley_mass_ratio) * G_ACC * d.dynamic_factor
    P = F / 2
    s = L / 2 - d.wheelbase / 2
    defl = (P * s * (3 * L ** 2 - 4 * s ** 2) / (24 * E_MOD * Iy) + P * s / (G * As)
            + 5 * q * L ** 4 / (384 * E_MOD * Iy) + q * L ** 2 / (8 * G * As))
    sig = (P * s + q * L ** 2 / 8) * (h / 2 + tf / 2) / Iy
    fv = np.pi / (2 * L ** 2) * np.sqrt(E_MOD * Iy / m_line)
    fl = np.pi / (2 * L ** 2) * np.sqrt(E_MOD * Iz / m_line)
    feats = np.column_stack([X, h / tw, b / tf, F / 4 / tw ** 2, (L / nb) / h, defl, sig, fv, fl])
    return np.log(feats)


def outside_design_space(X: np.ndarray) -> list[str]:
    """Messages for every design that lies outside the sampled training domain.

    The surrogates are only valid inside the bounds of generate_dataset.BOUNDS
    (REQUIREMENTS.md, section 4). An empty list means all designs are inside.
    """
    from generate_dataset import BOUNDS, INPUTS
    X = np.atleast_2d(np.asarray(X, dtype=float))
    msgs = []
    for i, x in enumerate(X):
        v = dict(zip(INPUTS, x))
        derived = dict(span=v["span"], span_to_height=v["span"] / v["web_height"],
                       width_to_height=v["flange_width"] / v["web_height"], t_web=v["t_web"],
                       t_flange=v["t_flange"], capacity_t=v["capacity_t"], diaphragm_spacing=v["diaphragm_spacing"])
        for k, (lo, hi) in BOUNDS.items():
            if not (lo * (1 - 1e-9) <= derived[k] <= hi * (1 + 1e-9)):
                msgs.append(f"design {i}: {k} = {derived[k]:.4g} outside [{lo:g}, {hi:g}]")
    return msgs
