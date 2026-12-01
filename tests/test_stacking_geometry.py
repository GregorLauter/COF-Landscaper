from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from scipy.spatial.transform import Rotation

from coflandscaper import CreateMatrix
from coflandscaper._internal.ild_ils_matrix import (
    _prepare_layer,
    _slip_lengths,
    _stack_layer,
)
from coflandscaper._internal.site_identity import read_sites
from coflandscaper._internal.stacking_descriptors import stacking_metrics

# Corrugated, chemically labelled sites. The first pair crosses a basal edge.
BASAL = np.array([[8.0, 0.0, 0.0], [2.0, 7.0, 0.0]])
SITES = np.array(
    [[0.2, 1.0, -0.38], [7.8, 1.4, 0.27], [2.1, 3.0, 0.38], [1.4, 0.8, -0.07]]
)
ELEMENTS = ["C", "N", "O", "H"]
IDS = ["ring", "imine", "carbonyl", "proton"]


@pytest.mark.parametrize(
    ("shear", "rotate", "wrap", "reverse"),
    [
        (False, False, False, False),
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, True, False),
        (True, True, True, False),
        (True, True, True, True),
    ],
)
def test_intact_layer_in_standard_frame(
    *, shear: bool, rotate: bool, wrap: bool, reverse: bool
) -> None:
    c = [4.5, -2.5, 15.0] if shear else [0.0, 0.0, 15.0]
    cell = np.vstack([BASAL, c])
    xyz = SITES.copy()
    if not wrap:
        xyz[:, 2] += 7.5
    if rotate:
        rotation = Rotation.from_rotvec([0.7, 1.2, -0.9])
        xyz, cell = rotation.apply(xyz), rotation.apply(cell)
    if reverse:
        cell[2] *= -1
    parent = Structure(
        cell,
        ELEMENTS,
        xyz,
        coords_are_cartesian=True,
        to_unit_cell=wrap,
        labels=IDS,
        site_properties={"serial": list(range(4))},
    )
    layer = _prepare_layer(parent)
    np.testing.assert_allclose(
        layer.lattice.matrix, np.vstack((BASAL, [0, 0, 15])), atol=1e-12
    )
    for mode in ("incl", "serr"):
        for h in (3.4, 4.0):
            for slip in (0.0, 1.75):
                unit = np.array([0.6, 0.8, 0.0])
                expected_step = slip * unit + [0, 0, h]
                out = _stack_layer(layer, h, slip, unit, mode)
                copies = 2 if mode == "serr" else 1
                assert [s.species_string for s in out] == [
                    e for e in ELEMENTS for _ in range(copies)
                ]
                assert out.site_properties["serial"] == [
                    i for i in range(4) for _ in range(copies)
                ]
                labels = [
                    f"{e}CL{i}L{k}P4N{copies}"
                    for i, e in enumerate(ELEMENTS)
                    for k in range(copies)
                ]
                assert out.labels == labels
                assert out.site_properties["cof_site_id"] == labels
                frac = out.frac_coords
                for k in range(copies):
                    expected = SITES + [0, 0, h / 2] + k * expected_step
                    # Compare each labelled atom in the signed basis, allowing only basal images.
                    residual = frac[k::copies] - expected @ np.linalg.inv(
                        out.lattice.matrix
                    )
                    residual[:, :2] -= np.rint(residual[:, :2])
                    np.testing.assert_allclose(
                        residual @ out.lattice.matrix, 0.0, atol=2e-14
                    )
                # Measure the across-edge C-N contact independently with full periodic images.
                assert out.get_distance(0, copies) == pytest.approx(
                    np.linalg.norm([-0.4, 0.4, 0.65]), abs=2e-14
                )
                if copies == 1:
                    np.testing.assert_allclose(
                        out.lattice.matrix[2], expected_step, atol=1e-14
                    )
                else:
                    delta = frac[1::2] - frac[::2]
                    delta[:, :2] -= np.rint(delta[:, :2])
                    first = delta @ out.lattice.matrix
                    for actual in first:
                        np.testing.assert_allclose(
                            actual, expected_step, atol=1e-14
                        )
                        np.testing.assert_allclose(
                            out.lattice.matrix[2] - actual,
                            [0, 0, h] - slip * unit,
                            atol=1e-14,
                        )


@pytest.mark.parametrize(
    ("topo", "endpoint"),
    [
        ("hcb", (BASAL[0] + 2 * BASAL[1]) / 3),
        ("hcb_ab", (BASAL[0] + 2 * BASAL[1]) / 3),
        ("kgm", (BASAL[0] + 2 * BASAL[1]) / 3),
        ("sql", BASAL.sum(axis=0) / 2),
        ("sql_ab", BASAL[0] / 2),
    ],
)
def test_aa_and_exact_ab_on_disk(
    tmp_path: Path, topo: str, endpoint: np.ndarray
) -> None:
    cell = np.vstack([BASAL, [5, -1, 15]])
    source = tmp_path / "layer.cif"
    Structure(
        cell, ELEMENTS, SITES, coords_are_cartesian=True, to_unit_cell=True
    ).to(filename=source)
    target = tmp_path / "matrix"
    CreateMatrix(ild_start=3.5, ild_end=3.5, ils_length_step=10).run(
        "sheet", topo, input_cif=str(source), output_base_folder=str(target)
    )
    aa = {}
    for mode in ("incl", "serr"):
        for tag in (0, round(np.linalg.norm(endpoint) * 10)):
            output = Structure.from_file(
                target / mode / f"sheet_z35_L{tag:03d}_{mode}.cif",
                frac_tolerance=0,
            )
            metrics = stacking_metrics(
                read_sites(
                    target / mode / f"sheet_z35_L{tag:03d}_{mode}.cif",
                    required=True,
                )
            )
            # Independent exhaustive image check on this small synthetic lattice.
            shift = endpoint if tag else np.zeros(3)
            shortest = min(
                np.linalg.norm(shift - i * BASAL[0] - j * BASAL[1])
                for i in range(-2, 3)
                for j in range(-2, 3)
            )
            assert metrics["ILD"] == pytest.approx(3.5, abs=1e-7)
            assert metrics["ILS"] == pytest.approx(shortest, abs=1e-7)
            a, b, c = output.lattice.matrix
            # Work in the physical basis after deserialisation (typically c || laboratory z).
            n = np.cross(a, b)
            n /= np.linalg.norm(n)
            x = a / np.linalg.norm(a)
            frame = np.stack([x, np.cross(n, x), n])
            expected = endpoint if tag else np.zeros(3)
            if mode == "incl":
                np.testing.assert_allclose(
                    frame @ c, expected + np.array([0.0, 0.0, 3.5]), atol=1e-7
                )
            else:
                np.testing.assert_allclose(frame @ c, [0, 0, 7.0], atol=1e-7)
                for lower, upper in zip(
                    output[::2], output[1::2], strict=True
                ):
                    delta = upper.coords - lower.coords
                    for actual, sign in [(delta, 1), (c - delta, -1)]:
                        error = (
                            actual - (sign * expected + [0, 0, 3.5]) @ frame
                        )
                        image = output.lattice.get_fractional_coords(error)
                        image[:2] -= np.rint(image[:2])
                        np.testing.assert_allclose(
                            image @ output.lattice.matrix, 0.0, atol=3e-7
                        )
            if not tag:
                np.testing.assert_allclose(
                    output.lattice.angles[:2], [90, 90], atol=1e-8
                )
                aa[mode] = output
    doubled = aa["incl"] * (1, 1, 2)
    assert doubled.species == aa["serr"].species
    delta = doubled.frac_coords - aa["serr"].frac_coords
    np.testing.assert_allclose(delta - np.rint(delta), 0.0, atol=2e-8)


def test_sheared_endpoint_changes_grid(tmp_path: Path) -> None:
    source = tmp_path / "sheared.cif"
    # Old XY projection in the CIF reader frame: 4.525 Å; full diagonal: 5.657 Å.
    v = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    cell = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], 9 * v + [0, 0, 12]]
    Structure(cell, ["C"], [[0, 0, 0.5]]).to(filename=source)
    target = tmp_path / "matrix"
    CreateMatrix(ild_start=3.5, ild_end=3.5).run(
        "sheet", "sql", input_cif=str(source), output_base_folder=str(target)
    )
    for mode in ("incl", "serr"):
        assert {p.stem for p in (target / mode).glob("*.cif")} == {
            f"sheet_z35_L{i:03d}_{mode}" for i in (0, 10, 20, 30, 40, 50, 57)
        }


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        ([[0, 0, 0], [0, 1, 0], [0, 0, 1]], "nonzero"),
        ([[1, 0, 0], [2, 0, 0], [0, 0, 1]], "noncollinear"),
        ([[1, 0, 0], [0, 2, 0], [1, 1, 0]], "normal cell height"),
        ([[1, 0, 0], [0, 2, 0], [0, 0, np.nan]], "finite lattice"),
    ],
)
def test_invalid_lattice(cell: list, message: str) -> None:
    parent = Structure(Lattice(cell), ["C"], [[0, 0, 0]])
    with pytest.raises(ValueError, match=message):
        _prepare_layer(parent)


def test_intrinsic_angle_and_endpoint_overrides(tmp_path: Path) -> None:
    source = tmp_path / "layer.cif"
    cell = np.vstack([BASAL, [3, -4, 12]])
    Structure(cell, ["C"], [[0.2, 0.3, 0.5]]).to(filename=source)
    for topo in ("sql", "sql_ab"):
        for path, vector in [
            ("a/2", BASAL[0] / 2),
            ("b/2", BASAL[1] / 2),
            ("(a+b)/2", BASAL.sum(axis=0) / 2),
        ]:
            measured = np.linalg.norm(vector)
            target = tmp_path / (topo + path.replace("/", ""))
            CreateMatrix(
                ild_start=3.5,
                ild_end=3.5,
                ils_length_step=20,
                slip_path=path,
                ils_angle=-30,
            ).run(
                "sheet",
                topo,
                "incl",
                input_cif=str(source),
                output_base_folder=str(target),
            )
            result = Structure.from_file(
                target
                / "incl"
                / f"sheet_z35_L{round(measured * 10):03d}_incl.cif",
                frac_tolerance=0,
            )
            a, b, c = result.lattice.matrix
            normal = np.cross(a, b)
            normal /= np.linalg.norm(normal)
            x = a / np.linalg.norm(a)
            np.testing.assert_allclose(
                [c @ x, c @ np.cross(normal, x), c @ normal],
                [measured * np.sqrt(3) / 2, -measured / 2, 3.5],
                atol=1e-7,
            )


def test_cut_at_periodic_seam() -> None:
    # For a tiny negative z, float modulo can return exactly 1.0.
    parent = Structure(
        Lattice.orthorhombic(6, 8, 15),
        ["C", "N", "O"],
        [[0.1, 0.2, -1e-18], [0.4, 0.5, 0.001], [0.7, 0.8, 0.002]],
    )
    layer = _prepare_layer(parent)
    np.testing.assert_allclose(
        layer.cart_coords[:, 2], [-0.015, 0, 0.015], atol=2e-14
    )


def test_immediately_below_endpoint_boundary() -> None:
    below = float(np.nextafter(12.1, 0))
    assert _slip_lengths(0, below, 12, automatic_end=True) == [0, below]
    assert _slip_lengths(0, 12.1, 12, automatic_end=True) == [0, 12, 12.1]
