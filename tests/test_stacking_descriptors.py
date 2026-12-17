import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.spatial.transform import Rotation

from coflandscaper._internal.site_identity import (
    SITE_ID,
    identified_supercell,
    read_sites,
    read_structure_sites,
    site_label,
    site_map,
    write_sites,
    write_structure_sites,
)
from coflandscaper._internal.stacking_descriptors import stacking_metrics


def bilayer(first, second, *, basal=None, heights=(3.0, 4.0)) -> Atoms:
    ab = (
        np.array([[10.0, 0.0, 0.0], [0.0, 9.0, 0.0]])
        if basal is None
        else np.asarray(basal)
    )
    d = np.r_[first, heights[0]]
    cell = np.vstack([ab, d + np.r_[second, heights[1]]])
    sites = np.array(
        [
            [0.22, 0.31, 0.13],
            [2.0, 1.9, -0.19],
            [4.7, 0.82, 0.26],
            [4.6, 0.21, -0.1],
        ]
    )
    elements = ["C", "C", "N", "H"]
    atoms = Atoms(
        [e for e in elements for _ in range(2)],
        cell=cell,
        pbc=True,
        positions=np.stack([sites, sites + d], axis=1).reshape(-1, 3),
    )
    atoms.new_array(
        SITE_ID,
        np.array(
            [
                site_label(e, i, layer, 4, 2)
                for i, e in enumerate(elements)
                for layer in range(2)
            ]
        ),
    )
    return atoms


@pytest.mark.parametrize(
    ("first", "second", "physical", "internal"),
    [
        ((0, 0), (0, 0), 0.0, 0.0),
        ((1, 0), (1, 0), 1.0, 0.0),
        ((2, 0), (-2, 0), 2.0, 2.0),
        ((2, 0), (0, 1), 1.5, np.sqrt(1.25)),
        ((5.02, 0), (4.98, 0), 4.98, 0.02),
    ],
)
def test_closure_and_physical_descriptors(
    first, second, physical, internal
) -> None:
    atoms = bilayer(first, second)
    q = stacking_metrics(atoms)
    assert q["ILS"] == pytest.approx(physical)
    assert q["mean_internal"] == pytest.approx(internal)
    assert q["ILD"] == pytest.approx(3.5)
    np.testing.assert_allclose(json.loads(str(q["interface_ILD"])), [3.0, 4.0])
    stored = np.array(json.loads(str(q["stored_xy"])))
    np.testing.assert_allclose(stored, [first, second], atol=1e-13)
    np.testing.assert_allclose(
        stored.sum(axis=0), atoms.cell[2, :2], atol=1e-13
    )
    np.testing.assert_allclose(
        np.sum(json.loads(str(q["internal_xy"])), axis=0), 0, atol=1e-13
    )
    np.testing.assert_allclose(
        json.loads(str(q["translation_rms"])), 0, atol=1e-13
    )


def test_fit_before_shortening_and_conversions(tmp_path: Path) -> None:
    a = bilayer([5.01, 0], [4.99, 0])
    a.positions[1::2, 0] += [-0.02, 0.02, 0.0, 2.0]  # H moves independently.
    a.positions[1::2, 2] += [0.15, -0.15, 0.0, -0.9]
    Q = Rotation.from_rotvec([0.61, -0.27, 0.9]).as_matrix()
    a.set_cell(a.cell.array @ Q.T)
    a.positions = a.positions @ Q.T + [9.0, 7.0, 12.0]
    a.wrap()
    a = a[[4, 7, 2, 0, 6, 3, 1, 5]]
    path = tmp_path / "stack.cif"
    write_sites(path, a)
    s = read_structure_sites(path, p1=True)
    adapted = AseAtomsAdaptor.get_atoms(s)
    assert adapted.arrays[SITE_ID].tolist() == a.arrays[SITE_ID].tolist()
    write_structure_sites(path, AseAtomsAdaptor.get_structure(adapted))
    b = read_sites(path, required=True)
    q = stacking_metrics(b)
    assert q["ILS"] == pytest.approx(4.99, abs=2e-7)
    assert q["mean_internal"] == pytest.approx(0.01, abs=2e-7)
    np.testing.assert_allclose(
        json.loads(str(q["translation_rms"])),
        np.sqrt(2 * (0.02**2 + 0.15**2) / 3),
        atol=2e-7,
    )
    assert dict(
        zip(b.arrays[SITE_ID], b.get_chemical_symbols(), strict=True)
    ) == dict(zip(a.arrays[SITE_ID], a.get_chemical_symbols(), strict=True))
    assert len(identified_supercell(s, (2, 1, 3))) == 48
    sup = identified_supercell(s, (2, 1, 3))
    ids = site_map(sup.labels, [x.species_string for x in sup])
    assert ids.shape == (8, 6)
    with pytest.raises(ValueError, match="one or two"):
        stacking_metrics(AseAtomsAdaptor.get_atoms(sup))


def test_oblique_metric_and_changed_repeat() -> None:
    ab = [[10, 0, 0], [5, np.sqrt(75), 0]]
    xy = np.array([0.49, 0.48]) @ np.array(ab)[:, :2]
    a = bilayer(xy, xy, basal=ab)
    q = stacking_metrics(a)
    assert q["ILS"] == pytest.approx(np.linalg.norm(xy - [10, 0]))
    assert q["inclined_magnitude"] == pytest.approx(np.linalg.norm(xy))
    a = bilayer([1.2, 0], [0.8, 0])
    m = a.cell.array.copy()
    m[2] += m[0]
    a.set_cell(m)
    q = stacking_metrics(a)
    assert q["ILS"] == pytest.approx(1)
    assert q["inclined_magnitude"] == pytest.approx(6)
    assert q["mean_internal"] == pytest.approx(4.8)


@pytest.mark.parametrize(
    ("dx", "status", "sign"),
    [
        (-1e-4, "unique", 1),
        (-1e-8, "near-boundary", 1),
        (-8e-15, "tie", 1),
        (0, "tie", 1),
        (8e-15, "tie", 1),
        (1e-8, "near-boundary", -1),
        (1e-4, "unique", -1),
    ],
)
def test_ab_boundary(dx, status, sign) -> None:
    a = bilayer([5 + dx, 0], [-5 - dx, 0])
    q = stacking_metrics(a)
    assert json.loads(str(q["physical_image_status"])) == [status, status]
    assert q["internal_image_status"] == status
    phys = np.array(json.loads(str(q["physical_xy"])))
    assert phys[0, 0] == pytest.approx(sign * (5 - abs(dx)), abs=1e-13)
    np.testing.assert_allclose(
        np.sum(json.loads(str(q["stored_xy"])), axis=0), 0, atol=1e-14
    )


def test_identity_failure_modes(tmp_path: Path) -> None:
    a = bilayer([1, 0], [-1, 0])
    p = tmp_path / "x.cif"
    write_sites(p, a)
    src = p.read_text()
    for bad in (
        src.replace("CCL1L0P4N2", "CCL0L0P4N2"),
        src.replace("CCL1L0P4N2", "C3"),
        src.replace("CCL1L0P4N2", "NCL1L0P4N2"),
    ):
        p.write_text(bad)
        with pytest.raises(ValueError, match="identit"):
            read_sites(p, required=True)
    write(p, a)
    with pytest.raises(ValueError, match="identity"):
        read_sites(p, required=True)
    with pytest.raises(ValueError, match="Incomplete"):
        stacking_metrics(a[:-1])
    for new, old, msg in [
        ("P -1", "P 1", "P1"),
        ("0.5", "1.0000", "occupancy"),
    ]:
        assert old in src
        p.write_text(src.replace(old, new))
        with pytest.raises(ValueError, match=msg):
            read_sites(p, required=True)
    a.positions[1, 0] += 5
    with pytest.raises(ValueError, match="Ambiguous"):
        stacking_metrics(a)
    a.set_cell([[1, 0, 0], [2, 0, 0], [0, 0, 3]])
    with pytest.raises(ValueError, match="noncollinear"):
        stacking_metrics(a)


def test_summary_uses_layer_lineage_and_reports_rounding(
    tmp_path: Path,
) -> None:
    import csv

    from coflandscaper import AnalyzeStacking

    folder = tmp_path / "opt" / "incl"
    folder.mkdir(parents=True)
    a = bilayer([5.00000001, 0], [-5.00000001, 0])
    write_sites(folder / "sample.cif", a)
    with pytest.warns(UserWarning, match="sensitive to CIF rounding"):
        summary = AnalyzeStacking().run(
            "demo",
            mode="incl",
            input_base=folder.parent,
            output_base=tmp_path / "analysis",
            print_values=False,
        )
    assert summary.ILD.tolist() == ["3.50"]
    with (tmp_path / "analysis/final_structures.csv").open() as handle:
        (row,) = csv.DictReader(handle)
    assert row["Stacking"] == "incl"
    assert row["layers"] == "2"
    assert json.loads(row["interface_ILD"]) == pytest.approx([3.0, 4.0])
    assert json.loads(row["physical_image_status"]) == ["near-boundary"] * 2


def test_square_diagonal_four_way_tie_and_primitive_repeat(
    tmp_path: Path,
) -> None:
    cell = np.array([[10, 0, 0], [0, 10, 0], [5, 5, 3]])
    a = Atoms("C", cell=cell, scaled_positions=[[0.87, 0.53, 0.92]], pbc=True)
    a.new_array(SITE_ID, np.array(["CCL0L0P1N1"]))
    q = stacking_metrics(a)
    assert json.loads(str(q["physical_image_status"])) == ["tie"]
    np.testing.assert_allclose(json.loads(str(q["physical_xy"])), [[5.0, 5.0]])
    path = tmp_path / "p.cif"
    write_sites(path, a)
    sup = identified_supercell(read_structure_sites(path), (1, 1, 2))
    q = stacking_metrics(AseAtomsAdaptor.get_atoms(sup))
    assert q["ILS"] == pytest.approx(np.sqrt(50))
    assert q["mean_internal"] == pytest.approx(0, abs=1e-13)


def test_multilayer_analysis_view_and_pxrd(tmp_path, monkeypatch) -> None:
    import csv
    from unittest.mock import Mock

    import coflandscaper as cl
    from coflandscaper._internal.site_identity import prepare_opt_layers

    monkeypatch.chdir(tmp_path)
    base = Path("demo/4_demo_optimization")
    folder = base / "incl"
    folder.mkdir(parents=True)
    cif = folder / "sample.cif"
    a = bilayer((1, 0), (-1, 0))
    write_sites(cif, a)
    (base / "optimization_provenance.json").write_text(
        '{"route":"CRYSTAL23","calculator":"CRYSTAL23","settings":{"post_block":"fixture"}}'
    )
    table = base / "demo_opt_energies.csv"
    header = (
        "structure,stacking_mode,n_atoms,energy_eV,energy_eV_per_atom,energy_rel_eV_per_atom,"
        "optimization_status,stop_reason,program_status\n"
    )
    table.write_text(
        header + "sample,incl,8,-16,-2,0,converged,four_tests,completed\n"
    )
    analyze = cl.AnalyzeStacking().analyze
    assert analyze("demo", "incl").ILD.tolist() == ["3.50"]
    write_sites(cif, prepare_opt_layers(a, 4))
    table.write_text(
        header
        + "sample,incl,16,-32,-2,0,unconverged,max_geometry_cycles,failed\n"
    )
    with pytest.warns(UserWarning, match="sample.cif: 4 layers"):
        result = analyze("demo", "incl", print_values=True)
    assert result.ILD.tolist() == result.ILS.tolist() == [""]
    with Path("demo/5_demo_analysis/final_structures.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["stop_reason"] == "max_geometry_cycles"
    assert (row["Stacking"], row["filename"], row["layers"]) == (
        "incl",
        "sample.cif",
        "4",
    )
    assert int(row["n_atoms"]) == 16
    assert float(row["energy_eV_per_atom"]) == -2.0
    assert all(
        not row[k]
        for k in ("ILD", "ILS", "interface_ILD", "internal_xy", "stored_xy")
    )
    view = Mock()
    viewer = cl.VisualizeCOF()
    monkeypatch.setattr(viewer, "_view_single", lambda **_kwargs: view)
    with pytest.warns(UserWarning, match="4 layers"):
        assert viewer.visualize_cof("demo", "incl") == [view]
    view.show.assert_called_once()
    pxrd = cl.PXRD()
    assert (
        pxrd._load_stacking_values(
            Path("demo/5_demo_analysis"), "incl", "sample.cif"
        )
        is None
    )
    xy = Path(pxrd.run("demo", "incl")["incl"]) / "sample.xy"
    assert np.loadtxt(xy)[:, 1].max() > 0
