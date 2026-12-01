import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import find_mic
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

import coflandscaper as cl


@pytest.mark.unit
def test_buildcof2d_rejects_invalid_topology() -> None:
    """This test ensures unsupported topologies fail fast."""
    with pytest.raises(
        ValueError,
        match="topo must be 'hcb', 'sql', 'sql_ab', 'hcb_ab', or 'kgm'",
    ):
        cl.BuildCOF2D().build(topo="bad", cof_name="cof")


@pytest.mark.unit
@pytest.mark.parametrize("extra_folder", ["0_node", "0_linker"])
def test_buildcof2d_requires_exactly_one_node_and_linker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_folder: str
) -> None:
    """Report ambiguous inputs before attempting to read any of their contents."""
    monkeypatch.chdir(tmp_path)
    node_dir = tmp_path / "0_node"
    linker_dir = tmp_path / "0_linker"
    node_dir.mkdir()
    linker_dir.mkdir()

    (node_dir / "node_a.xyz").write_text(
        "2\nnode\nC 0 0 0\nH 0 0 1\n",
        encoding="utf-8",
    )
    (tmp_path / extra_folder / "extra.xyz").write_text("invalid XYZ")
    (linker_dir / "linker.xyz").write_text(
        "2\nlinker\nC 0 0 0\nH 0 0 1\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Topology 'hcb' requires exactly 1 node file\(s\) and 1 linker "
            r"file\(s\)"
        ),
    ):
        cl.BuildCOF2D().build(
            topo="hcb",
            cof_name="cof",
        )


@pytest.mark.unit
def test_buildcof2d_rejects_missing_input_paths(tmp_path: Path) -> None:
    """This test ensures missing explicit input files fail early."""
    with pytest.raises(FileNotFoundError, match=r"missing\.xyz"):
        cl.BuildCOF2D().build(
            topo="hcb",
            cof_name="cof",
            input_nodes=[tmp_path / "missing.xyz"],
            input_linkers=[tmp_path / "missing.xyz"],
        )


@pytest.mark.unit
@pytest.mark.parametrize("topo", ["hcb_ab", "sql_ab"])
def test_buildcof2d_binary_accepts_two_nodes_no_linkers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, topo: str
) -> None:
    """This test ensures binary topologies accept two node files and zero linkers."""
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(cl.BuildCOF2D.__module__)

    def fake_prepare_xyz_files(
        xyz_files: list[str],
        output_folder: str,
        **_kwargs: object,
    ) -> list[str]:
        for path in xyz_files:
            shutil.copy(path, output_folder)
        return xyz_files

    def fake_build_cof(
        _topo: str,
        _node_paths: list[str],
        _linker_paths: list[str],
        output_folder: str,
        cof_name: str | None = None,
    ) -> str:
        _ = (_topo, _node_paths, _linker_paths, cof_name)
        out = Path(output_folder) / "out.cif"
        out.write_text("data_test\n", encoding="utf-8")
        return str(out)

    def fake_change_ild(
        _self: object,
        input_file: str,
        output_file: str,
        new_z: float,
    ) -> None:
        _ = input_file
        _ = output_file
        _ = new_z

    monkeypatch.setattr(module, "_prepare_xyz_files", fake_prepare_xyz_files)
    monkeypatch.setattr(module, "_build_cof", fake_build_cof)
    monkeypatch.setattr(
        module.ChangeIld,
        "_change_interlayer_distance",
        fake_change_ild,
    )

    node_a = tmp_path / "node_a.xyz"
    node_b = tmp_path / "node_b.xyz"
    node_a.write_text("2\nnode\nC 0 0 0\nH 0 0 1\n", encoding="utf-8")
    node_b.write_text("2\nnode\nC 0 0 0\nH 0 0 1\n", encoding="utf-8")

    cl.BuildCOF2D().build(
        topo=topo,
        cof_name="cof",
        input_nodes=[node_a, node_b],
        input_linkers=[],
    )


@pytest.mark.unit
@pytest.mark.parametrize("topo", ["hcb_ab", "sql_ab"])
def test_buildcof2d_binary_rejects_wrong_node_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, topo: str
) -> None:
    """This test ensures binary topologies enforce node counts."""
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(cl.BuildCOF2D.__module__)

    def fake_prepare_xyz_files(
        xyz_files: list[str],
        output_folder: str,
        **_kwargs: object,
    ) -> list[str]:
        for path in xyz_files:
            shutil.copy(path, output_folder)
        return xyz_files

    monkeypatch.setattr(module, "_prepare_xyz_files", fake_prepare_xyz_files)

    node_a = tmp_path / "node_a.xyz"
    node_a.write_text("2\nnode\nC 0 0 0\nH 0 0 1\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=(
            rf"Topology '{topo}' requires exactly 2 node file\(s\) and 0 linker "
            r"file\(s\)"
        ),
    ):
        cl.BuildCOF2D().build(
            topo=topo,
            cof_name="cof",
            input_nodes=[node_a],
            input_linkers=[],
        )


@pytest.mark.unit
@pytest.mark.parametrize("topo", ["hcb_ab", "sql_ab"])
def test_buildcof2d_binary_warns_on_linkers_in_default_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, topo: str
) -> None:
    """This test ensures binary topologies ignore default linkers with a warning."""
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(cl.BuildCOF2D.__module__)

    def fake_prepare_xyz_files(
        xyz_files: list[str],
        output_folder: str,
        **_kwargs: object,
    ) -> list[str]:
        for path in xyz_files:
            shutil.copy(path, output_folder)
        return xyz_files

    def fake_build_cof(
        _topo: str,
        _node_paths: list[str],
        _linker_paths: list[str],
        output_folder: str,
        cof_name: str | None = None,
    ) -> str:
        _ = (_topo, _node_paths, _linker_paths, cof_name)
        out = Path(output_folder) / "out.cif"
        out.write_text("data_test\n", encoding="utf-8")
        return str(out)

    def fake_change_ild(
        _self: object,
        input_file: str,
        output_file: str,
        new_z: float,
    ) -> None:
        _ = input_file
        _ = output_file
        _ = new_z

    monkeypatch.setattr(module, "_prepare_xyz_files", fake_prepare_xyz_files)
    monkeypatch.setattr(module, "_build_cof", fake_build_cof)
    monkeypatch.setattr(
        module.ChangeIld,
        "_change_interlayer_distance",
        fake_change_ild,
    )

    node_dir = tmp_path / "0_node"
    linker_dir = tmp_path / "0_linker"
    node_dir.mkdir()
    linker_dir.mkdir()
    (node_dir / "node_a.xyz").write_text(
        "2\nnode\nC 0 0 0\nH 0 0 1\n",
        encoding="utf-8",
    )
    (node_dir / "node_b.xyz").write_text(
        "2\nnode\nC 0 0 0\nH 0 0 1\n",
        encoding="utf-8",
    )
    (linker_dir / "linker.xyz").write_text(
        "2\nlinker\nC 0 0 0\nH 0 0 1\n",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match=f"Topology '{topo}' ignores linker"):
        cl.BuildCOF2D().build(
            topo=topo,
            cof_name="cof",
        )


def _write_sql_ab_node(path: Path, symbol: str, marker_count: int = 4) -> None:
    """Write a minimal molecular fragment with square connection directions."""
    markers = ["He 0.95 0 0", "He -0.95 0 0", "He 0 0.95 0", "He 0 -0.95 0"]
    path.write_text(
        f"{marker_count + 1}\n{symbol}\n{symbol} 0 0 0\n"
        + "\n".join(markers[:marker_count])
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.unit
def test_sql_ab_scaffold() -> None:
    """The binary square scaffold has four distinct periodic A-B connections."""
    import numpy as np
    from pormake.topology import Topology

    module = importlib.import_module(cl.BuildCOF2D.__module__)
    topology = Topology(module._package_topology_dir() / "sql_ab.cgd")
    assert len(topology.node_indices) == 2
    assert len(topology.edge_indices) == 4
    assert set(topology.node_types[topology.node_indices]) == {0, 1}
    assert np.all(np.asarray(topology.cn)[topology.node_indices] == 4)
    assert topology.check_validity()
    for edge in topology.edge_indices:
        neighbours = topology.neighbor_list[edge]
        assert {topology.node_types[n.index] for n in neighbours} == {0, 1}
    for node in topology.node_indices:
        directions = np.array(
            [n.distance_vector for n in topology.neighbor_list[node]]
        )
        assert len(np.unique(np.round(directions, 5), axis=0)) == 4
        assert directions[:, 2] == pytest.approx(np.zeros(4), abs=1e-7)


@pytest.mark.unit
def test_sql_ab_assigns_nodes_by_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Input order sets A/B by node type while direct edges remain empty."""
    module = importlib.import_module(cl.BuildCOF2D.__module__)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    build_calls: list[dict[int, str]] = []
    ild_calls: list[float] = []

    class FakeFramework:
        def write_cif(self, filename: str) -> None:
            Path(filename).write_text("data_test\n", encoding="utf-8")

    def fake_build(self, topology, bbs, **kwargs) -> FakeFramework:
        _ = self, kwargs
        build_calls.append(
            {
                int(topology.node_types[node]): bbs[node].atoms[0].symbol
                for node in topology.node_indices
            }
        )
        assert all(bbs[edge] is None for edge in topology.edge_indices)
        return FakeFramework()

    def fake_change_ild(
        _self: object, input_file: str, output_file: str, new_z: float
    ) -> None:
        assert input_file == output_file
        ild_calls.append(new_z)

    monkeypatch.setattr(module.CofLandscaperBuilder, "build", fake_build)
    monkeypatch.setattr(
        module.ChangeIld, "_change_interlayer_distance", fake_change_ild
    )
    # Opposite alphabetical order catches unintended sorting of explicit inputs.
    nodes = [tmp_path / symbol / "node.xyz" for symbol in ("N", "C")]
    for path in nodes:
        path.parent.mkdir()
        _write_sql_ab_node(path, path.parent.name)
    outputs = cl.BuildCOF2D().build(
        topo="sql_ab", cof_name="binary", input_nodes=nodes, input_linkers=[]
    )
    assert build_calls == [{0: "N", 1: "C"}]
    assert ild_calls == [15.0]
    assert outputs == [
        str(Path("binary") / "1_binary_single_layer" / "binary_unopt.cif")
    ]
    assert Path(outputs[0]).read_text(encoding="utf-8") == "data_test\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("node_count", "linker_count", "slot", "expected"),
    [
        (3, 2, "node 1", 4),
        (4, 1, "linker", 2),
    ],
)
def test_sql_rejects_wrong_connectivity_before_assembly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    node_count: int,
    linker_count: int,
    slot: str,
    expected: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    for folder, count in (("0_node", node_count), ("0_linker", linker_count)):
        path = Path(folder) / "block.xyz"
        path.parent.mkdir()
        _write_sql_ab_node(path, "C", count)
    with pytest.raises(
        ValueError,
        match=f"{slot} requires exactly {expected} connection markers",
    ):
        cl.BuildCOF2D().build("sql", "sample")


@pytest.mark.unit
@pytest.mark.parametrize("invalid_node", [0, 1])
def test_sql_ab_rejects_marker_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_node: int
) -> None:
    """Each binary square node needs four connection markers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    nodes = []
    for index, name in enumerate(("A", "B")):
        path = tmp_path / f"{name}.xyz"
        _write_sql_ab_node(path, "C", 3 if index == invalid_node else 4)
        nodes.append(path)
    with pytest.raises(
        ValueError,
        match=f"node {invalid_node + 1} requires exactly 4 connection markers",
    ):
        cl.BuildCOF2D().build(
            topo="sql_ab",
            cof_name="binary",
            input_nodes=nodes,
            input_linkers=[],
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("node_count", "linker_count"), [(0, 0), (3, 0), (2, 1)]
)
def test_sql_ab_rejects_input_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    node_count: int,
    linker_count: int,
) -> None:
    """Extra or missing fragments cannot change the intended binary net."""
    monkeypatch.chdir(tmp_path)
    nodes = [tmp_path / f"node_{index}.xyz" for index in range(node_count)]
    linkers = [
        tmp_path / f"linker_{index}.xyz" for index in range(linker_count)
    ]
    for path in nodes + linkers:
        _write_sql_ab_node(path, "C")
    with pytest.raises(
        ValueError, match=r"exactly 2 node file\(s\) and 0 linker file\(s\)"
    ):
        cl.BuildCOF2D().build(
            topo="sql_ab",
            cof_name="binary",
            input_nodes=nodes,
            input_linkers=linkers,
        )


@pytest.mark.unit
def test_import_preserves_working_directory(tmp_path: Path) -> None:
    sentinel = tmp_path / "runtime.log"
    sentinel.write_bytes(b"unrelated prior calculation\n")
    stamp = sentinel.stat().st_mtime_ns
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import sys; sys.modules.update(stk=None, rdkit=None); "
            "import coflandscaper as cl; assert not hasattr(cl, 'PrepareBuildingBlock')",
        ],
        cwd=tmp_path,
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
    )
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"unrelated prior calculation\n"
    assert sentinel.stat().st_mtime_ns == stamp


@pytest.mark.integration
def test_manual_hcb_matches_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The original He-marked LZU-1 inputs still reproduce the archived reference cell."""
    from pymatgen.core import Structure

    fixtures = Path(__file__).resolve().parent / "fixtures/cof-lzu-1"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "stk", None)
    monkeypatch.setitem(sys.modules, "rdkit", None)
    for folder, filename in (
        ("0_node", "example_node.xyz"),
        ("0_linker", "example_linker.xyz"),
    ):
        target = Path(folder) / filename
        target.parent.mkdir()
        shutil.copyfile(fixtures / target, target)
        nested = target.parent / "old" / "ignored.xyz"
        nested.parent.mkdir()
        nested.write_text("old run")
    [output] = cl.BuildCOF2D().build("hcb", "manual")
    reference = Structure.from_file(fixtures / "COF-LZU-1_unopt.cif")
    assert reference.matches(
        Structure.from_file(output),
        ltol=0.001,
        stol=0.01,
        angle_tol=0.1,
        scale=False,
        primitive_cell=False,
    )


@pytest.mark.unit
@pytest.mark.parametrize("shape", ["planar", "puckered", "twofold"])
def test_linker_face_is_independent_of_roll_and_svd_sign(
    shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = importlib.import_module(
        cl.BuildCOF2D.__module__
    ).CofLandscaperBuilder
    points = np.array(
        [
            [-2, 0, 0],
            [-1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [2, 0, 0],
        ],
        dtype=float,
    )
    if shape != "twofold":
        points[4, 1] = 1.35
        points[2, 1] = 1e-10  # First real triangle is ill-conditioned.
    if shape == "puckered":
        points[5, 0] = 0.4
        points[5, 2] = 0.45
    block = SimpleNamespace(
        atoms=Atoms("XCCCNNX", positions=points),
        connection_point_indices=[0, 6],
    )
    triangle = builder._linker_triangle(block)
    assert triangle == (1, 2, 4)
    target = np.array([0.2, 0.0, 1.0])
    target /= np.linalg.norm(target)
    expected = builder._align_edge_to_plane(
        points, points[0], points[-1], target, triangle
    )
    # Both normals project onto z in the plane perpendicular to the x axis.
    _, _, vt = np.linalg.svd(expected - expected.mean(axis=0))
    np.testing.assert_allclose(vt[-1, 1], 0, atol=1e-12)
    assert abs(vt[-1, 2]) > 0.9
    if shape == "puckered":
        assert abs(vt[-1, 0]) > 1e-3
    i, j, k = triangle
    assert (
        np.cross(expected[j] - expected[i], expected[k] - expected[i]) @ target
        < 0
    )
    np.testing.assert_allclose(pdist(expected), pdist(points), atol=1e-12)
    # A proper rotation preserves the signed volume of the puckered fragment.
    tetra = [1, 4, 5]
    assert np.linalg.det(expected[tetra] - expected[0]) == pytest.approx(
        np.linalg.det(points[tetra] - points[0]), abs=1e-12
    )

    svd = np.linalg.svd

    def opposite_svd(points: np.ndarray, *, full_matrices: bool):
        left, values, right = svd(points, full_matrices=full_matrices)
        left[:, -1] *= -1
        right[-1] *= -1
        return left, values, right

    frame = Rotation.from_rotvec([0.3, -1.2, 0.5])
    origin = np.array([7.0, -3.0, 11.0])
    for fit in (svd, opposite_svd):
        monkeypatch.setattr(np.linalg, "svd", fit)
        assert builder._linker_triangle(block) == triangle
        for angle in (0, 90, 180, -47.3):
            rolled = Rotation.from_euler("x", angle, degrees=True).apply(
                points
            )
            placed = frame.apply(rolled) + origin
            aligned = builder._align_edge_to_plane(
                placed, placed[0], placed[-1], frame.apply(target), triangle
            )
            np.testing.assert_allclose(
                aligned, frame.apply(expected) + origin, atol=1e-11, rtol=0
            )


@pytest.mark.unit
def test_linker_alignment_degeneracies() -> None:
    builder = importlib.import_module(
        cl.BuildCOF2D.__module__
    ).CofLandscaperBuilder

    def block(real):
        return SimpleNamespace(
            atoms=Atoms(
                ["X", "X", *(["C"] * len(real))],
                positions=[[-2, 0, 0], [2, 0, 0], *real],
            ),
            connection_point_indices=[0, 1],
        )

    assert builder._linker_triangle(block([[1, 0, 0], [-1, 0, 0]])) is None
    with pytest.raises(ValueError, match="triangle of real atoms"):
        builder._linker_triangle(block([[0, 1, 0], [1, -1, 0]]))
    with pytest.raises(ValueError, match="best-fit molecular plane"):
        builder._linker_triangle(
            block([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.00000001]])
        )
    fragment = block([[0, 1, 0], [1, -1, 0], [0, -1, 0]])
    points = fragment.atoms.positions
    with pytest.raises(ValueError, match="parallel"):
        builder._align_edge_to_plane(
            points,
            points[0],
            points[1],
            np.array([1, 0, 0]),
            builder._linker_triangle(fragment),
        )


@pytest.mark.integration
@pytest.mark.parametrize("permutation", [(0, 1), (1, 0)])
def test_linker_endpoints_on_periodic_edges(
    tmp_path: Path, permutation: tuple[int, int]
) -> None:
    """Use actual PORMAKE assignments and an independent minimum-image check."""
    module = importlib.import_module(cl.BuildCOF2D.__module__)
    fixture = Path(__file__).parent / "fixtures/cof-lzu-1"
    blocks = []
    for role in ("node", "linker"):
        xyz = fixture / f"0_{role}" / f"example_{role}.xyz"
        module._prepare_xyz_files([str(xyz)], str(tmp_path))
        blocks.append(module.pm.BuildingBlock(str(tmp_path / xyz.name)))
    node, linker = blocks
    topology = module.pm.Topology(module._package_topology_dir() / "hcb.cgd")
    module._sanitize_edge_types_inplace(topology.edge_types)
    builder = module.CofLandscaperBuilder()
    result = builder.build_by_type(
        topology,
        {0: node},
        {(0, 0): linker},
        permutations=dict.fromkeys(topology.edge_indices, permutation),
    )
    placed = result.info["located_bbs"]
    assignments = result.info["permutations"]
    baseline = module.pm.Builder().build_by_type(
        topology,
        {0: node},
        {(0, 0): linker},
        permutations=dict(enumerate(assignments)),
    )
    np.testing.assert_array_equal(result.bonds, baseline.bonds)
    np.testing.assert_array_equal(result.bond_types, baseline.bond_types)
    scaled = result.info["topology"]
    cell = scaled.atoms.cell
    periodic_edges = 0
    for edge in scaled.edge_indices:
        np.testing.assert_array_equal(assignments[edge], permutation)
        left, right = scaled.neighbor_list[edge]
        i, j = builder._find_matched_atom_indices(
            scaled, placed, assignments, edge
        )
        start = placed[left.index].atoms.positions[i]
        end = placed[right.index].atoms.positions[j]
        displacement, length = find_mic(end - start, cell)
        if not np.allclose(displacement, end - start):
            periodic_edges += 1
        markers = placed[edge].connection_points[list(permutation)]
        np.testing.assert_allclose(
            markers.mean(axis=0), start + displacement / 2, atol=1e-7
        )
        marker_axis = markers[1] - markers[0]
        np.testing.assert_allclose(
            marker_axis / np.linalg.norm(marker_axis),
            displacement / length,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            pdist(placed[edge].atoms.positions),
            pdist(linker.atoms.positions),
            atol=1e-8,
        )
    assert periodic_edges > 0
