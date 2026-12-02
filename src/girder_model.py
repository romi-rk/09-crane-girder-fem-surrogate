"""Parametric shell model of a single girder overhead crane box girder for CalculiX.

Units: mm, N, t (tonne), s  ->  stress in MPa, frequency in Hz.

Geometry (midsurface model):
    x  along the span, 0 ... L
    y  lateral, webs at y = +/- b/2
    z  vertical, bottom flange at z = 0, top flange at z = h
The cross section is a closed rectangular box (two webs, top and bottom flange).
Transverse diaphragms stiffen the box at a regular spacing a, end plates close it.

Load case: trolley with four wheels running on rails above the two webs,
two axles centred at midspan, plus self weight. Static, linear buckling and
modal analyses are run in one CalculiX input deck.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

E_MOD = 210000.0      # MPa
NU = 0.3
RHO = 7.85e-9         # t/mm^3
G_ACC = 9810.0        # mm/s^2


@dataclass
class GirderDesign:
    span: float = 16000.0          # L, mm
    web_height: float = 1000.0     # h, mm (midsurface distance between flanges)
    flange_width: float = 500.0    # b, mm (midsurface distance between webs)
    t_web: float = 8.0             # mm
    t_flange: float = 16.0         # mm
    capacity_t: float = 10.0       # rated hoist capacity in tonnes
    diaphragm_spacing: float = 2000.0  # target spacing, mm
    # fixed assumptions (documented in README)
    t_diaphragm: float = 8.0
    trolley_mass_ratio: float = 0.25   # trolley mass as share of capacity
    dynamic_factor: float = 1.20       # hoist load dynamic factor (phi2 style)
    wheelbase: float = 1500.0          # trolley axle distance, mm
    load_length: float = 400.0         # effective loaded length per wheel on the flange, mm

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Reject physically impossible or unsupported inputs before any FEM run.

        Raises ValueError with every problem found, so the user sees all of them at once.
        The limits are listed in REQUIREMENTS.md (section 2).
        """
        problems = []
        for name in ("span", "web_height", "flange_width", "t_web", "t_flange", "capacity_t",
                     "diaphragm_spacing", "t_diaphragm", "wheelbase", "load_length"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                problems.append(f"{name} must be a positive number, got {v!r}")
        if problems:
            raise ValueError("; ".join(problems))
        if self.web_height < 100 or self.flange_width < 100:
            problems.append("web_height and flange_width must be at least 100 mm")
        thin = min(self.web_height, self.flange_width) / 4
        for name in ("t_web", "t_flange", "t_diaphragm"):
            if getattr(self, name) > thin:
                problems.append(f"{name} = {getattr(self, name)} mm is too thick for a shell model "
                                f"(limit min(h, b) / 4 = {thin:.1f} mm)")
        if self.span < self.wheelbase + self.load_length + 1000:
            problems.append("span must exceed wheelbase + load_length + 1000 mm so the trolley fits between the supports")
        if self.diaphragm_spacing > self.span:
            problems.append("diaphragm_spacing must not exceed the span")
        if self.trolley_mass_ratio < 0:
            problems.append("trolley_mass_ratio must not be negative")
        if self.dynamic_factor < 1.0:
            problems.append("dynamic_factor must be at least 1.0")
        if problems:
            raise ValueError("; ".join(problems))

    def wheel_load_total(self) -> float:
        """Total vertical trolley load in N (capacity + trolley, times dynamic factor)."""
        m = self.capacity_t * (1.0 + self.trolley_mass_ratio)  # tonnes
        return m * G_ACC * self.dynamic_factor  # t*mm/s^2 = N

    def n_bays(self) -> int:
        return max(1, round(self.span / self.diaphragm_spacing))

    def mass_t(self) -> float:
        """Steel mass of the girder in tonnes (plates plus diaphragms)."""
        L, h, b = self.span, self.web_height, self.flange_width
        plates = 2 * L * h * self.t_web + 2 * L * b * self.t_flange
        diaph = (self.n_bays() + 1) * b * h * self.t_diaphragm
        return (plates + diaph) * RHO


@dataclass
class Mesh:
    nodes: dict = field(default_factory=dict)      # id -> (x, y, z)
    elsets: dict = field(default_factory=dict)     # name -> list of (eid, n1..n8)


def _x_stations(d: GirderDesign, es: float):
    """x coordinates of the fine node stations (corner and midside nodes of S8R elements).

    Diaphragms always coincide with corner stations.
    """
    nb = d.n_bays()
    bay = d.span / nb
    m = max(2, math.ceil(bay / es))          # elements per bay
    xs = [i * bay / (2 * m) for i in range(2 * nb * m + 1)]
    diaph_idx = [2 * k * m for k in range(nb + 1)]
    return xs, diaph_idx


def build_mesh(d: GirderDesign, es: float = 150.0) -> tuple[Mesh, dict]:
    """Structured mesh of 8 node shell elements (S8R).

    Node indices refer to a fine grid with twice the element count in every
    direction: even indices are corner nodes, odd indices are midside nodes.
    """
    L, h, b = d.span, d.web_height, d.flange_width
    ny = max(3, math.ceil(b / es))           # elements across a flange
    nz = max(4, math.ceil(h / es))           # elements over the web height
    xs, diaph_idx = _x_stations(d, es)
    NY, NZ = 2 * ny, 2 * nz                  # fine grid counts

    # fine perimeter ring (closed loop): bottom flange, right web, top flange, left web
    ring = []
    for j in range(NY):
        ring.append((-b / 2 + b * j / NY, 0.0, "BOTF"))
    for k in range(NZ):
        ring.append((b / 2, h * k / NZ, "WEBR"))
    for j in range(NY):
        ring.append((b / 2 - b * j / NY, h, "TOPF"))
    for k in range(NZ):
        ring.append((-b / 2, h - h * k / NZ, "WEBL"))
    nper = len(ring)

    mesh = Mesh()
    nid = lambda i, k: i * nper + (k % nper) + 1

    def node(i, k):
        n = nid(i, k)
        if n not in mesh.nodes:
            y, z, _ = ring[k % nper]
            mesh.nodes[n] = (xs[i], y, z)
        return n

    for g in ("BOTF", "WEBR", "TOPF", "WEBL", "DIAPH"):
        mesh.elsets[g] = []
    eid = 1
    for i in range(0, len(xs) - 1, 2):
        for k in range(0, nper, 2):
            g = ring[k][2]
            mesh.elsets[g].append((eid,
                                   node(i, k), node(i + 2, k), node(i + 2, k + 2), node(i, k + 2),
                                   node(i + 1, k), node(i + 2, k + 1), node(i + 1, k + 2), node(i, k + 1)))
            eid += 1

    # diaphragm plates: structured grid in the y-z plane, boundary shared with the ring
    next_node = len(xs) * nper + 1

    def ring_index(j, k):
        if k == 0:
            return j
        if j == NY:
            return NY + k
        if k == NZ:
            return NY + NZ + (NY - j)
        if j == 0:
            return 2 * NY + NZ + (NZ - k)
        return None

    for i in diaph_idx:
        grid = {}

        def gnode(j, k):
            nonlocal next_node
            if (j, k) not in grid:
                r = ring_index(j, k)
                if r is not None:
                    grid[j, k] = node(i, r)
                else:
                    mesh.nodes[next_node] = (xs[i], -b / 2 + b * j / NY, h * k / NZ)
                    grid[j, k] = next_node
                    next_node += 1
            return grid[j, k]

        for j in range(0, NY, 2):
            for k in range(0, NZ, 2):
                mesh.elsets["DIAPH"].append((eid,
                                             gnode(j, k), gnode(j + 2, k), gnode(j + 2, k + 2), gnode(j, k + 2),
                                             gnode(j + 1, k), gnode(j + 2, k + 1), gnode(j + 1, k + 2), gnode(j, k + 1)))
                eid += 1

    info = dict(ny=NY, nz=NZ, nper=nper, xs=xs, diaph_idx=diaph_idx, ring=ring, nid=nid)
    return mesh, info


def element_size(d: GirderDesign, es_max: float = 150.0) -> float:
    """Element size rule from the mesh study: at most 150 mm and at least 7 elements over the web."""
    return min(es_max, d.web_height / 7.0)


def write_inp(d: GirderDesign, path: str, es: float | None = None, n_modes: int = 6) -> dict:
    es = element_size(d) if es is None else es
    mesh, info = build_mesh(d, es)
    xs, ring, nid = info["xs"], info["ring"], info["nid"]
    ny, nz, nper = info["ny"], info["nz"], info["nper"]
    L = d.span
    lines = ["** Crane box girder, generated by girder_model.py", "*NODE"]
    for n, (x, y, z) in mesh.nodes.items():
        lines.append(f"{n}, {x:.4f}, {y:.4f}, {z:.4f}")
    for g, els in mesh.elsets.items():
        lines.append(f"*ELEMENT, TYPE=S8R, ELSET={g}")
        for e in els:
            lines.append(", ".join(str(v) for v in e))
    lines.append("*ELSET, ELSET=EALL")
    lines += [g for g in mesh.elsets]

    # bottom flange elements in the middle third of the span (global bending stress).
    # Elements touching a diaphragm are excluded: the shell T junction gives a local
    # peak that belongs to a detail check, not to the global girder stress.
    x_diaph = [xs[i] for i in info["diaph_idx"]]
    bot_mid = []
    for e in mesh.elsets["BOTF"]:
        x0, x1 = sorted((mesh.nodes[e[1]][0], mesh.nodes[e[2]][0]))
        touches = any(x0 - 1e-6 <= xd <= x1 + 1e-6 for xd in x_diaph)
        if L / 3 <= 0.5 * (x0 + x1) <= 2 * L / 3 and not touches:
            bot_mid.append(e[0])
    lines.append("*ELSET, ELSET=EBOTMID")
    lines += [", ".join(str(v) for v in bot_mid[i:i + 16]) for i in range(0, len(bot_mid), 16)]

    # node sets: supports (whole bottom edge of the end plates), midspan bottom flange
    i_end = len(xs) - 1
    i_mid = min(range(0, len(xs), 2), key=lambda i: abs(xs[i] - L / 2))
    sup_a = [nid(0, k) for k in range(ny + 1)]
    sup_b = [nid(i_end, k) for k in range(ny + 1)]
    mid = [nid(i_mid, k) for k in range(ny + 1)]
    chunk = lambda ids: [", ".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]
    lines += ["*NSET, NSET=SUPA"] + chunk(sup_a) + ["*NSET, NSET=SUPB"] + chunk(sup_b) + ["*NSET, NSET=NMID"] + chunk(mid)
    # one node fixed laterally and longitudinally to remove rigid body motion
    fix_node = nid(0, ny // 2)

    lines += ["*MATERIAL, NAME=S355", "*ELASTIC", f"{E_MOD}, {NU}", "*DENSITY", f"{RHO:.4e}"]
    for g, t in (("BOTF", d.t_flange), ("TOPF", d.t_flange), ("WEBR", d.t_web), ("WEBL", d.t_web), ("DIAPH", d.t_diaphragm)):
        lines += [f"*SHELL SECTION, ELSET={g}, MATERIAL=S355", f"{t}"]
    lines += ["*BOUNDARY", "SUPA, 3, 3", "SUPB, 3, 3", f"{fix_node}, 1, 2", f"{nid(i_end, ny // 2)}, 2, 2"]

    # wheel loads: 4 wheels on top flange at the web lines. Each wheel load is spread
    # uniformly over a fixed effective loaded length (rail load dispersion), so the
    # load introduction does not change with the element size.
    F_wheel = d.wheel_load_total() / 4.0
    k_top_right = ny + nz          # ring index of top flange / right web corner
    k_top_left = 2 * ny + nz       # top flange / left web corner
    c = d.load_length
    cload = []
    for xa in (L / 2 - d.wheelbase / 2, L / 2 + d.wheelbase / 2):
        lo, hi = xa - c / 2, xa + c / 2
        for ii in range(len(xs)):
            left = xs[ii] if ii == 0 else 0.5 * (xs[ii - 1] + xs[ii])
            right = xs[ii] if ii == len(xs) - 1 else 0.5 * (xs[ii] + xs[ii + 1])
            w = max(0.0, min(right, hi) - max(left, lo)) / c
            if w > 0:
                for kc in (k_top_right, k_top_left):
                    cload.append(f"{nid(ii, kc)}, 3, {-w * F_wheel:.3f}")

    # step 1: static (self weight + wheel loads)
    lines += ["*STEP", "*STATIC", "*CLOAD"] + cload + [
        "*DLOAD", "EALL, GRAV, 9810., 0., 0., -1.",
        "*NODE PRINT, NSET=NMID", "U",
        "*EL PRINT, ELSET=EBOTMID", "S",
        "*NODE FILE, OUTPUT=2D", "U", "*EL FILE, OUTPUT=2D", "S",
        "*END STEP"]
    # step 2: linear buckling under the same (total) loads
    lines += ["*STEP", "*BUCKLE", "2", "*CLOAD"] + cload + [
        "*DLOAD", "EALL, GRAV, 9810., 0., 0., -1.", "*END STEP"]
    # step 3: natural frequencies of the unloaded structure
    lines += ["*STEP", "*FREQUENCY", f"{n_modes}", "*NODE PRINT, NSET=NMID", "U", "*END STEP"]

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return dict(n_nodes=len(mesh.nodes), n_elems=sum(len(v) for v in mesh.elsets.values()), element_size_mm=es,
                **{k: info[k] for k in ("ny", "nz")})


if __name__ == "__main__":
    import sys
    d = GirderDesign()
    stats = write_inp(d, sys.argv[1] if len(sys.argv) > 1 else "test.inp")
    print(asdict(d), stats, "mass t:", round(d.mass_t(), 3))
