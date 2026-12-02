import importlib
from pathlib import Path

import numpy as np
import pytest

import coflandscaper as cl


@pytest.mark.unit
def test_parse_xyz_from_atom_line_valid_and_invalid() -> None:
    """This test ensures atom-line coordinate parsing is robust to malformed input rows."""
    valid = "C1 C 0 0.25 0.50 0.75"
    invalid = "C1 C 0 x 0.50 0.75"
    too_short = "C1 C 0"

    assert cl.parse_xyz_from_atom_line(valid) == (0.25, 0.5, 0.75)
    assert cl.parse_xyz_from_atom_line(invalid) is None
    assert cl.parse_xyz_from_atom_line(too_short) is None


@pytest.mark.unit
def test_pick_lower_left_pair_from_lines_selects_expected_pair() -> None:
    """This test ensures pair selection picks the lower-left reference atom deterministically."""
    atom_lines = [
        "A1 C 0 0.20 0.30 0.40",  # pair 0 lower
        "A2 C 0 0.20 0.30 0.60",  # pair 0 upper
        "B1 C 0 0.10 0.40 0.70",  # pair 1 upper
        "B2 C 0 0.10 0.40 0.20",  # pair 1 lower
    ]

    pair_idx, (lower, upper), (x, y, z), (xw, yw) = (
        cl.pick_lower_left_pair_from_lines(atom_lines)
    )

    assert pair_idx == 1
    assert lower.startswith("B2")
    assert upper.startswith("B1")
    assert (x, y, z) == (0.1, 0.4, 0.2)
    assert (xw, yw) == (0.1, 0.4)


@pytest.mark.unit
def test_pick_lower_left_pair_requires_even_number_of_lines() -> None:
    """This test ensures odd atom-line counts are rejected before pair grouping."""
    with pytest.raises(ValueError, match="even number of atom lines"):
        cl.pick_lower_left_pair_from_lines(["A1 C 0 0.1 0.2 0.3"])


@pytest.mark.unit
def test_pick_lower_left_pair_raises_on_unparseable_line() -> None:
    """This test ensures unparseable coordinate lines fail with a targeted parsing error."""
    lines = [
        "A1 C 0 x 0.1 0.2",
        "A2 C 0 0.1 0.1 0.3",
    ]
    with pytest.raises(ValueError, match="Could not parse xyz"):
        cl.pick_lower_left_pair_from_lines(lines)


@pytest.mark.unit
def test_mode_folder_resolution() -> None:
    """This test ensures mode-to-folder routing stays stable for all supported modes."""
    cof_name = "cof-x"

    assert cl.get_mode_folders(cof_name, "incl") == [
        f"{cof_name}/2_{cof_name}_matrix/incl"
    ]
    assert cl.get_mode_folders(cof_name, "serr") == [
        f"{cof_name}/2_{cof_name}_matrix/serr"
    ]
    assert cl.get_mode_folders(cof_name, "both") == [
        f"{cof_name}/2_{cof_name}_matrix/serr",
        f"{cof_name}/2_{cof_name}_matrix/incl",
    ]


@pytest.mark.unit
def test_mode_folder_invalid_mode() -> None:
    """This test ensures unsupported mode values are rejected in folder resolution."""
    with pytest.raises(ValueError, match="mode must be"):
        cl.get_mode_folders("cof-x", "invalid")


@pytest.mark.unit
def test_list_cifs_sorted_and_empty(tmp_path: Path) -> None:
    """This test ensures CIF discovery is sorted and fails clearly when no inputs exist."""
    folder = tmp_path / "cifs"
    folder.mkdir()
    (folder / "b.cif").write_text("data_b\n", encoding="utf-8")
    (folder / "a.cif").write_text("data_a\n", encoding="utf-8")
    (folder / "note.txt").write_text("ignore\n", encoding="utf-8")

    found = cl.list_cifs(str(folder))
    assert found == [str(folder / "a.cif"), str(folder / "b.cif")]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"No \.cif files found"):
        cl.list_cifs(str(empty))


@pytest.mark.unit
def test_wrap01_normalizes_fractional_values() -> None:
    """This test ensures wrap01 normalizes values into the unit interval."""
    assert cl.wrap01(1.2) == pytest.approx(0.2)
    assert cl.wrap01(-0.3) == pytest.approx(0.7)


class _FakeLattice:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix


class _FakeStructure:
    def __init__(self, matrix: np.ndarray) -> None:
        self.lattice = _FakeLattice(matrix)


@pytest.mark.unit
def test_ab_half_diagonal_from_cif(monkeypatch: pytest.MonkeyPatch) -> None:
    """This test ensures half-diagonal geometry extraction from CIF lattice data is correct."""
    matrix = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 8.0],
        ],
    )

    def fake_from_file(_input_file: str) -> _FakeStructure:
        return _FakeStructure(matrix)

    module = importlib.import_module(cl.ab_half_diagonal_from_cif.__module__)
    monkeypatch.setattr(module.Structure, "from_file", fake_from_file)
    length, angle = cl.ab_half_diagonal_from_cif("dummy.cif")

    assert length == pytest.approx(np.sqrt(2.0))
    assert angle == pytest.approx(45.0)


@pytest.mark.unit
def test_default_shift_from_cif_sql_hcb_kgm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures hcb/kgm use their crystallographic shift vector."""
    matrix = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 8.0],
        ],
    )

    def fake_from_file(_input_file: str) -> _FakeStructure:
        return _FakeStructure(matrix)

    module = importlib.import_module(cl.default_shift_from_cif.__module__)
    monkeypatch.setattr(module.Structure, "from_file", fake_from_file)

    sql_length, sql_angle = cl.default_shift_from_cif("dummy.cif", "sql")
    hcb_length, hcb_angle = cl.default_shift_from_cif("dummy.cif", "hcb")
    kgm_length, kgm_angle = cl.default_shift_from_cif("dummy.cif", "kgm")

    assert sql_length == pytest.approx(np.sqrt(2.0))
    assert sql_angle == pytest.approx(45.0)
    hcb_vec_xy = hcb_length * np.array(
        [np.cos(np.radians(hcb_angle)), np.sin(np.radians(hcb_angle))]
    )
    assert 3.0 * hcb_vec_xy == pytest.approx(
        matrix[0, :2] + 2.0 * matrix[1, :2]
    )
    assert kgm_length == pytest.approx(hcb_length)
    assert kgm_angle == pytest.approx(hcb_angle)


@pytest.mark.unit
def test_default_shift_from_cif_hcb_and_kgm_match_for_hex_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures hcb and kgm return the same default ILS shift."""
    L = 6.0
    matrix = np.array(
        [
            [L, 0.0, 0.0],
            [-0.5 * L, (np.sqrt(3.0) / 2.0) * L, 0.0],
            [0.0, 0.0, 12.0],
        ],
    )

    def fake_from_file(_input_file: str) -> _FakeStructure:
        return _FakeStructure(matrix)

    module = importlib.import_module(cl.default_shift_from_cif.__module__)
    monkeypatch.setattr(module.Structure, "from_file", fake_from_file)

    hcb_length, hcb_angle = cl.default_shift_from_cif("dummy.cif", "hcb")
    kgm_length, kgm_angle = cl.default_shift_from_cif("dummy.cif", "kgm")

    expected = L / np.sqrt(3.0)
    assert hcb_length == pytest.approx(expected)
    assert kgm_length == pytest.approx(expected)
    assert hcb_angle == pytest.approx(90.0)
    assert kgm_angle == pytest.approx(90.0)


@pytest.mark.unit
def test_default_shift_from_cif_rejects_invalid_topology() -> None:
    """This test ensures invalid topology names fail fast in default shift computation."""
    with pytest.raises(
        ValueError,
        match="topo must be 'hcb', 'sql', 'sql_ab', 'hcb_ab', or 'kgm'",
    ):
        cl.default_shift_from_cif("dummy.cif", "bad")
    with pytest.raises(ValueError, match="slip_path must be"):
        cl.default_shift_from_cif("dummy.cif", "sql", slip_path="diagonal")
    with pytest.raises(ValueError, match="require 'sql' or 'sql_ab'"):
        cl.default_shift_from_cif("dummy.cif", "hcb", slip_path="b/2")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("slip_path", "expected"),
    [("a/2", [2.0, 0.0]), ("b/2", [0.5, 3.0]), ("(a+b)/2", [2.5, 3.0])],
)
def test_sql_slip_paths(
    monkeypatch: pytest.MonkeyPatch, slip_path: str, expected: list[float]
) -> None:
    """Both square topologies derive each path from a nonorthogonal input cell."""
    matrix = np.array([[4.0, 0.0, 0.0], [1.0, 6.0, 0.0], [0.0, 0.0, 15.0]])
    module = importlib.import_module(cl.default_shift_from_cif.__module__)
    monkeypatch.setattr(
        module.Structure, "from_file", lambda _path: _FakeStructure(matrix)
    )
    for topo in ("sql", "sql_ab"):
        length, angle = cl.default_shift_from_cif(
            "dummy.cif", topo, slip_path=slip_path
        )
        vector = length * np.array(
            [np.cos(np.radians(angle)), np.sin(np.radians(angle))]
        )
        assert vector == pytest.approx(expected)


@pytest.mark.unit
def test_standalone_ils_topology_paths(tmp_path: Path) -> None:
    """The standalone folder APIs apply the hexagonal path to hcb_ab and kgm."""
    from pymatgen.core import Lattice, Structure

    source = tmp_path / "input"
    source.mkdir()
    Structure(Lattice.orthorhombic(6, 9, 15), ["C"], [[0, 0, 0.5]]).to(
        filename=source / "sample_z35.cif"
    )
    length, angle = cl.default_shift_from_cif(
        str(source / "sample_z35.cif"), "hcb_ab"
    )
    assert length == pytest.approx(np.hypot(2, 6))
    assert angle == pytest.approx(np.degrees(np.arctan2(6, 2)))
    cl.IlsIncl().run(str(source), str(tmp_path), "hcb_ab", ils_length_step=10)
    cl.IlsSerr().run(
        str(source), str(tmp_path), "kgm", "sheet", ils_length_step=10
    )
    inclined = Structure.from_file(
        tmp_path / "sample_z35_inc_L063.cif", frac_tolerance=0
    )
    a, b, c = inclined.lattice.matrix
    np.testing.assert_allclose([c @ a, c @ b], [2 * 6, 6 * 9], atol=2e-7)
    serrated = Structure.from_file(
        tmp_path / "sheet_z35_L063_serr.cif", frac_tolerance=0
    )
    np.testing.assert_allclose(
        serrated[1].frac_coords - serrated[0].frac_coords,
        [1 / 3, 2 / 3, 0.5],
        atol=1e-8,
    )


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["serr", "incl"])
@pytest.mark.parametrize(
    ("max_slip", "angle_deg", "expected_xy"),
    [
        (None, None, (0.0, 4.0)),
        (1.5, None, (0.0, 1.5)),  # b/2 points along 90° in this cell.
        (1.5, 270.0, (0.0, -1.5)),
        (1.5, -90.0, (0.0, -1.5)),
        (None, 0.0, (4.0, 0.0)),
        (1.5, 0.0, (1.5, 0.0)),
    ],
)
def test_sql_ab_shift_and_stacking(
    tmp_path: Path,
    mode: str,
    max_slip: float | None,
    angle_deg: float | None,
    expected_xy: tuple[float, float],
) -> None:
    """Both representations receive the SQL path and preserve explicit overrides."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter

    source = tmp_path / "binary.cif"
    CifWriter(
        Structure(
            Lattice.orthorhombic(5, 8, 15),
            ["C", "N"],
            [[0, 0, 0.5], [0.5, 0.5, 0.5]],
        )
    ).write_file(source)
    length, angle = cl.default_shift_from_cif(str(source), "sql_ab")
    assert length == pytest.approx(2.5)
    assert angle == pytest.approx(0)
    target = tmp_path / "shifted"
    cl.CreateMatrix(
        ild_start=3.5,
        ild_end=3.5,
        ils_length_step=5.0,
        slip_path="b/2",
        ils_length_end=max_slip,
        ils_angle=angle_deg,
    ).run(
        cof_name="binary",
        topo="sql_ab",
        mode=mode,
        input_cif=str(source),
        output_base_folder=str(target),
    )
    paths = list((target / mode).glob("*.cif"))
    assert len(paths) == 2
    expected = np.array([*expected_xy, 0.0])
    parent = Structure.from_file(source)
    for path in paths:
        written = Structure.from_file(path)
        shift = np.zeros(3) if "L000" in path.stem else expected
        if mode == "incl":
            a_vec, b_vec, c_vec = written.lattice.matrix
            # CIF reading rotates the cell; dot products retain the physical shift.
            assert np.dot(c_vec, a_vec) == pytest.approx(
                shift[0] * 5, abs=2e-6
            )
            assert np.dot(c_vec, b_vec) == pytest.approx(
                shift[1] * 8, abs=2e-6
            )
            assert written.lattice.c == pytest.approx(
                np.linalg.norm(shift + np.array([0, 0, 3.5])), abs=1e-7
            )
            reference_delta = parent.cart_coords[1] - parent.cart_coords[0]
            written_delta = written.cart_coords[1] - written.cart_coords[0]
            assert np.linalg.norm(written_delta) == pytest.approx(
                np.linalg.norm(reference_delta), abs=1e-7
            )
        else:
            assert len(written) == 4
            assert written.lattice.c == pytest.approx(7)
            for site in written:
                reference = next(p for p in parent if p.specie == site.specie)
                delta = site.frac_coords[:2] - reference.frac_coords[:2]
                expected_frac = (
                    parent.lattice.get_fractional_coords(shift)[:2]
                    if site.frac_coords[2] > 0.5
                    else np.zeros(2)
                )
                delta -= expected_frac
                assert delta - np.round(delta) == pytest.approx(
                    np.zeros(2), abs=1e-7
                )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start", "end", "step"),
    [(-0.01, None, 1.0), (0.0, -0.01, 1.0), (0.0, 1.0, -1.0), (0.0, 1.0, 0.0)],
)
def test_invalid_slip_range_fails_before_io(
    tmp_path: Path, start: float, end: float | None, step: float
) -> None:
    message = "nonnegative.*ils_angle.*180°"
    with pytest.raises(ValueError, match=message):
        cl.CreateMatrix(
            ils_length_start=start, ils_length_end=end, ils_length_step=step
        )
    for scan in (cl.IlsIncl(), cl.IlsSerr()):
        with pytest.raises(ValueError, match=message):
            scan.run(
                str(tmp_path / "missing"),
                str(tmp_path / "output"),
                "hcb",
                ils_length_start=start,
                ils_length_end=end,
                ils_length_step=step,
            )
    assert not (tmp_path / "output").exists()


@pytest.mark.unit
def test_matrix_preflight_preserves_existing_runs(tmp_path: Path) -> None:
    from pymatgen.core import Lattice, Structure

    source = tmp_path / "sheet.cif"
    Structure(Lattice.orthorhombic(5, 8, 15), ["C"], [[0, 0, 0.5]]).to(
        filename=source
    )
    output = tmp_path / "matrix"

    def generate(
        path: str = "a/2", ild_step: float = 0.1, ils_step: float = 1.0
    ) -> None:
        cl.CreateMatrix(
            ild_start=3.4,
            ild_end=3.5,
            ild_step=ild_step,
            ils_length_end=1,
            ils_length_step=ils_step,
            slip_path=path,
        ).run(
            "sheet",
            "sql",
            "both",
            input_cif=str(source),
            output_base_folder=str(output),
        )

    for ild, ils in [(0.04, 1.0), (0.1, 0.04)]:
        with pytest.raises(ValueError, match="Duplicate target"):
            generate(ild_step=ild, ils_step=ils)
        assert not output.exists()
    generate()
    # A bundled LF matrix and a CIF written on Windows can describe the
    # same run. Retain the original files, including their serialisation.
    incl = output / "incl/sheet_z34_L000_incl.cif"
    serr = output / "serr/sheet_z34_L000_serr.cif"
    newline = "\n" if b"\r\n" in incl.read_bytes() else "\r\n"
    text = incl.read_text(encoding="utf-8")
    incl.write_bytes(text.replace("\n", newline).encode("utf-8"))
    original = serr.read_text(encoding="utf-8")
    assert "_cell_length_a   5.00000000" in original
    serr.write_text(
        original.replace(
            "_cell_length_a   5.00000000", "_cell_length_a   5.00000001"
        ),
        encoding="utf-8",
    )
    before = {p: p.read_bytes() for p in output.rglob("*.cif")}
    generate()
    with pytest.raises(ValueError, match="Incompatible existing"):
        generate("b/2")
    assert before == {p: p.read_bytes() for p in output.rglob("*.cif")}

    # A changed atom in the second mode must abort before a missing file
    # in the first mode is restored.
    incl.unlink()
    assert "0.25000000" in original
    serr.write_text(
        original.replace("0.25000000", "0.25100000"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=serr.name):
        generate()
    assert not incl.exists()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("endpoint", "explicit_end", "keep_regular"),
    [
        (12.0374, None, False),
        (12.0999, None, False),
        (12.1, None, True),
        (12.1001, None, True),
        (12.0999, 12.0999, True),
    ],
)
def test_matrix_slip_endpoint_spacing(
    tmp_path: Path,
    endpoint: float,
    explicit_end: float | None,
    *,
    keep_regular: bool,
) -> None:
    """Keep the physical AB endpoint and both slips at an exact 0.1 Å gap."""
    from pymatgen.core import Lattice, Structure

    source = tmp_path / "sheet.cif"
    Structure(
        Lattice.orthorhombic(2 * endpoint, 8, 15), ["C"], [[0, 0, 0.5]]
    ).to(filename=source)
    output = tmp_path / "matrix"
    cl.CreateMatrix(
        ild_start=3.5,
        ild_end=3.5,
        ils_length_step=12.0,
        ils_length_end=explicit_end,
        slip_path="a/2",
    ).run(
        "sheet", "sql", input_cif=str(source), output_base_folder=str(output)
    )

    expected = [0.0, 12.0, endpoint] if keep_regular else [0.0, endpoint]
    for mode in ("incl", "serr"):
        slips = []
        for path in (output / mode).glob("*.cif"):
            structure = Structure.from_file(path)
            if mode == "incl":
                a, _, c = structure.lattice.matrix
                slip = np.dot(c, a) / np.linalg.norm(a)
            else:
                upper = max(structure, key=lambda site: site.frac_coords[2])
                slip = upper.frac_coords[0] * structure.lattice.a
            slips.append(slip)
        assert sorted(slips) == pytest.approx(expected, abs=2e-6)


@pytest.mark.integration
def test_matrix_sampling_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pymatgen.core import Lattice, Structure

    monkeypatch.chdir(tmp_path)
    layer = Path("sheet/1_sheet_single_layer")
    layer.mkdir(parents=True)
    Structure(Lattice.orthorhombic(5, 8, 15), ["C"], [[0, 0, 0.5]]).to(
        filename=layer / "sheet_preopt.cif"
    )
    assert not hasattr(cl.CreateMatrix, "quick_start")
    cl.CreateMatrix().run("sheet", "sql")

    matrix = Path("sheet/2_sheet_matrix")
    for mode in ("incl", "serr"):
        assert {p.name for p in (matrix / mode).glob("*.cif")} == {
            f"sheet_z{z}_L{slip:03d}_{mode}.cif"
            for z in range(30, 41)
            for slip in (0, 10, 20, 30, 40, 47)
        }
    # The filename rounds the length, but the CIF retains the full half-diagonal.
    a, b, c = Structure.from_file(
        matrix / "incl" / "sheet_z40_L047_incl.cif"
    ).lattice.matrix
    assert np.dot(c, a) / np.linalg.norm(a) == pytest.approx(2.5, abs=2e-6)
    assert np.dot(c, b) / np.linalg.norm(b) == pytest.approx(4.0, abs=2e-6)
    assert np.linalg.norm(c - (a + b) / 2) == pytest.approx(4.0, abs=2e-6)
    bilayer = Structure.from_file(matrix / "serr" / "sheet_z40_L047_serr.cif")
    lower, upper = sorted(bilayer, key=lambda site: site.frac_coords[2])
    assert upper.frac_coords - lower.frac_coords == pytest.approx(
        [0.5, 0.5, 0.5], abs=2e-6
    )
