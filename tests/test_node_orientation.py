from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read
from pymatgen.core import Structure
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from coflandscaper._internal import build_cof_2d as build
from coflandscaper._internal.ild_ils_utils import default_shift_from_cif

FIXTURES = Path(__file__).parent / "fixtures"
LINKER = FIXTURES / "cof-lzu-1/0_linker/example_linker.xyz"
SQUARE = np.array([[-1.0, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0]])


def _fragment(path, directions, element="C", decorated=False):
    """One real arm atom per marker, with explicit bonds to the centre."""
    directions = np.array(directions)
    count = len(directions)
    arms = ["N", "O", "F", "S"][:count] if decorated else ["C"] * count
    atoms = [(element, np.zeros(3)), *zip(arms, 1.4 * directions, strict=True)]
    atoms.extend(("X", 2 * ray) for ray in directions)
    bonds = [(0, i) for i in range(1, count + 1)]
    bonds.extend((i, i + count) for i in range(1, count + 1))
    path.write_text(
        f"{len(atoms)}\n{path.stem}\n"
        + "".join(f"{s} {x} {y} {z}\n" for s, (x, y, z) in atoms)
        + "".join(f"{i} {j} S\n" for i, j in bonds),
        encoding="utf-8",
    )
    return build.BuildingBlock(str(path))


def _slot(rays, cell):
    from pormake.local_structure import LocalStructure

    return SimpleNamespace(
        atoms=SimpleNamespace(cell=cell),
        neighbor_list=[[SimpleNamespace(distance_vector=v) for v in rays]],
        local_structure=lambda _: LocalStructure(rays, np.arange(len(rays))),
    )


@pytest.mark.integration
def test_ilcof_node_in_signed_sql_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    node = FIXTURES / "ilcof-1/ILCOF-1_node.xyz"
    [cif] = build.BuildCOF2D().build(
        "sql", "ILCOF-1", input_nodes=[node], input_linkers=[LINKER]
    )
    layer = Structure.from_file(cif)
    a, b, _ = layer.lattice.matrix
    # The CIF groups atoms by species, retaining node carbons in input order.
    source = read(node)
    assert isinstance(source, Atoms)
    carbons = source.positions[source.numbers == 6]
    frac = layer.frac_coords[[s.specie.symbol == "C" for s in layer]][
        : len(carbons)
    ].copy()
    frac[:, :2] -= np.rint(frac[:, :2])
    placed = frac @ layer.lattice.matrix
    rot, error = Rotation.align_vectors(
        placed - placed.mean(0), carbons - carbons.mean(0)
    )
    assert error / np.sqrt(len(carbons)) < 0.0004
    sites = source.positions[source.numbers == 2]
    rays = rot.apply(sites - sites.mean(0))
    expected = np.array([-a, b, a, -b])
    cosine = np.sum(rays * expected, axis=1) / (
        np.linalg.norm(rays, axis=1) * np.linalg.norm(expected, axis=1)
    )
    assert np.all(cosine > 0.99)
    length, angle = default_shift_from_cif(cif, "sql")
    slip = length * np.array(
        [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]
    )
    np.testing.assert_allclose(slip, (a + b)[:2] / 2, atol=1e-10)
    np.testing.assert_array_equal(np.sign(rays[:, :2] @ slip), [-1, 1, 1, -1])


@pytest.mark.unit
def test_node_ties_in_lattice_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = _fragment(tmp_path / "square.xyz", SQUARE)
    orders = ([2, 0, 3, 1], [3, 1, 0, 2])
    rotate = Rotation.from_rotvec([0.8, -1.2, 0.35])
    original = node.atoms.positions.copy()
    enum = build.permutations
    for reverse in (False, True):
        if reverse:
            monkeypatch.setattr(
                build, "permutations", lambda seq: reversed(list(enum(seq)))
            )
        for shuffle in orders:
            for noise in (-1e-13, 1e-13):
                # A ray immediately either side of -a must remain first.
                rays = SQUARE.copy()
                rays[0, 1] += noise
                for frame in (Rotation.identity(), rotate):
                    node.atoms.positions[:] = frame.apply(original) + np.array(
                        [11, -5, 3]
                    )
                    topo = _slot(
                        frame.apply(rays[shuffle]), frame.apply(np.eye(3))
                    )
                    assert build._node_permutation(topo, 0, node) == shuffle


@pytest.mark.unit
@pytest.mark.parametrize(
    ("distortion", "expected"), [(1e-13, [0, 1, 2, 3]), (1e-9, [2, 1, 0, 3])]
)
def test_node_fit_precedes_marker_order(
    tmp_path: Path, distortion: float, expected: list[int]
) -> None:
    # The geometric optimum has a nonlexical assignment. Only the smaller
    # perturbation puts the lexical assignment within the RMSD tie band.
    rays = SQUARE.copy()
    rays[:, 1] += distortion * np.array([1.0, 2.0, 5.0, 4.0])
    rays[:, 0] += distortion * np.array([2.0, 3.0, -1.0, 1.0])
    node = _fragment(tmp_path / "distorted.xyz", rays[[2, 1, 0, 3]])
    assert build._node_permutation(_slot(rays, np.eye(3)), 0, node) == expected


@pytest.mark.unit
def test_unresolved_node_fit(tmp_path: Path) -> None:
    axial = _fragment(
        tmp_path / "axial.xyz",
        [[-2.0, 0, 0], [-1, 0, 0], [1, 0, 0], [2, 0, 0]],
    )
    square = _slot(SQUARE, np.eye(3))
    for supplied in (None, [0, 1, 2, 3]):
        with pytest.raises(ValueError, match=r"Rank-deficient.*slot 0"):
            build._node_permutation(square, 0, axial, supplied)
    node = _fragment(tmp_path / "square.xyz", SQUARE)
    with pytest.raises(ValueError, match="explicit permutation"):
        build._node_permutation(square, 0, node, [0, 0, 2, 3])
    coincident = _fragment(tmp_path / "duplicate.xyz", SQUARE[[0, 1, 2, 1]])
    with pytest.raises(ValueError, match="Indistinguishable marker"):
        build._node_permutation(square, 0, coincident)
    with pytest.raises(ValueError, match="Indistinguishable outgoing"):
        build._node_permutation(
            _slot(SQUARE[[0, 1, 2, 1]], np.eye(3)), 0, node
        )


@pytest.mark.integration
def test_decorated_chiral_node_and_explicit_assignment(tmp_path: Path) -> None:
    topo = build.Topology(build._package_topology_dir() / "sql.cgd")
    rays = SQUARE.copy()
    rays[:, 2] = [0.30, -0.15, 0.20, -0.24]
    node = _fragment(tmp_path / "chiral.xyz", rays, decorated=True)
    # An improper fit could superpose this reflected target exactly with
    # the identity assignment. A proper fit favours a different pairing.
    reflected = _slot(rays * [1, 1, -1], np.eye(3))
    chosen = build._node_permutation(reflected, 0, node)
    target = reflected.local_structure(0).positions
    markers = node.local_structure().positions
    _, fitted_error = Rotation.align_vectors(target, markers[chosen])
    _, identity_error = Rotation.align_vectors(target, markers)
    assert fitted_error < identity_error - 1e-3
    automatic = build._node_permutation(topo, 0, node)
    explicit = [(marker + 2) % 4 for marker in automatic]
    original = node.atoms[node.atoms.numbers != 0]
    for supplied, expected in (({}, automatic), ({0: explicit}, explicit)):
        result = build.CofLandscaperBuilder().build(
            topo, [node, None, None], permutations=supplied
        )
        np.testing.assert_array_equal(result.info["permutations"][0], expected)
        placed = result.atoms
        assert placed.get_chemical_symbols() == original.get_chemical_symbols()
        # The framework can wrap individual atoms. Use the unwrapped node.
        placed = result.info["located_bbs"][0].atoms
        placed = placed[placed.numbers != 0]
        np.testing.assert_allclose(
            pdist(placed.positions), pdist(original.positions), atol=1e-10
        )

        def handedness(points):
            return np.linalg.det(points[1:4] - points[4])

        assert abs(handedness(node.atoms.positions)) > 0.1
        assert handedness(placed.positions) == pytest.approx(
            handedness(node.atoms.positions)
        )


@pytest.mark.integration
def test_kgm_three_node_slots(tmp_path: Path) -> None:
    topo = build.Topology(build._package_topology_dir() / "kgm.cgd")
    a = np.array([1.0, 0, 0])
    b = np.array([-0.5, np.sqrt(3) / 2, 0])
    node = _fragment(tmp_path / "kgm.xyz", [a, b, -a, -b])
    build._prepare_xyz_files([str(LINKER)], str(tmp_path))
    linker = build.BuildingBlock(str(tmp_path / LINKER.name))
    bbs = [
        node if i in topo.node_indices else linker for i in range(topo.n_slots)
    ]
    result = build.CofLandscaperBuilder().build(topo, bbs)
    # In native lattice fractions, independently derived from kgm.cgd.
    # For each slot these are the directions of input markers 0, 1, 2, 3.
    directions = [
        [(-1, 0), (0, -1), (1, 0), (0, 1)],
        [(-1, 0), (1, 1), (1, 0), (-1, -1)],
        [(0, 1), (-1, -1), (0, -1), (1, 1)],
    ]
    for slot, expected in enumerate(directions):
        native = np.array(
            [n.distance_vector for n in topo.neighbor_list[slot]]
        ) @ np.linalg.inv(topo.atoms.cell)
        assignment = result.info["permutations"][slot]
        np.testing.assert_allclose(
            4 * native[np.argsort(assignment), :2],
            expected,
            atol=1e-7,
        )
        placed = result.info["located_bbs"][slot]
        markers = placed.connection_points - placed.centroid
        cell = result.info["topology"].atoms.cell
        target = np.array(expected) @ cell[:2]
        cosine = np.sum(target * markers, axis=1) / (
            np.linalg.norm(target, axis=1) * np.linalg.norm(markers, axis=1)
        )
        assert np.all(cosine > 0.99)


@pytest.mark.integration
@pytest.mark.parametrize(("name", "coord"), [("hcb_ab", 3), ("sql_ab", 4)])
def test_binary_node_identities_and_periodic_bonds(
    tmp_path: Path, name: str, coord: int
) -> None:
    topo = build.Topology(build._package_topology_dir() / f"{name}.cgd")
    angles = np.arange(coord) * 2 * np.pi / coord
    rays = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(coord)))
    nodes = [_fragment(tmp_path / f"{s}.xyz", rays, s) for s in ("B", "N")]
    builder = build.CofLandscaperBuilder()
    if name == "sql_ab":
        build._sanitize_edge_types_inplace(topo.edge_types)
        result = builder.build_by_type(topo, dict(enumerate(nodes)))
    else:
        result = builder.build(
            topo, [*nodes, *([None] * len(topo.edge_indices))]
        )
    assert result.atoms.get_chemical_symbols() == [
        "B",
        *(["C"] * coord),
        "N",
        *(["C"] * coord),
    ]
    placed = result.info["located_bbs"]
    scaled = result.info["topology"]
    bonds = {tuple(sorted(bond)) for bond in result.bonds}
    # Each edge bonds the real arms facing that periodic B→N neighbour.
    # Match physically by direction, independently of PORMAKE's permutations.
    cell = scaled.atoms.cell
    observed_images = set()
    for edge in scaled.edge_indices:
        ends = sorted(scaled.neighbor_list[edge], key=lambda n: n.index)
        direction = ends[1].distance_vector - ends[0].distance_vector
        offset = direction - (placed[1].centroid - placed[0].centroid)
        observed_images.add(
            tuple(np.rint(offset @ np.linalg.inv(cell)).astype(int))
        )
        arms = [
            bb.atoms.positions[1 : coord + 1] - bb.atoms.positions[0]
            for bb in placed[:2]
        ]
        left = 1 + np.argmax(arms[0] @ direction)
        right = coord + 2 + np.argmax(arms[1] @ -direction)
        assert (left, right) in bonds
    assert len(observed_images) == coord
    assert len(bonds) == 3 * coord
