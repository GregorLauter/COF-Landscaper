from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from crystal_output import completed_output, fraction_block, terminal_text

import coflandscaper as cl
from coflandscaper._internal.dft import _terminal_optimization


@pytest.mark.unit
def test_guess_symbol_handles_common_label_patterns() -> None:
    """This test ensures atom labels are normalized to valid element symbols."""
    assert cl.guess_symbol("C1") == "C"
    assert cl.guess_symbol("si2") == "Si"
    assert cl.guess_symbol("cl_12") == "Cl"
    assert cl.guess_symbol("123") is None


@pytest.mark.unit
def test_parse_cell_reads_values_and_strips_uncertainty() -> None:
    """This test ensures CIF cell fields are parsed even with uncertainty notation."""
    text = """
_cell_length_a  10.0(2)
_cell_length_b  11.5
_cell_length_c  22.100(5)
_cell_angle_alpha 90
_cell_angle_beta  90.0
_cell_angle_gamma 120.0(1)
"""
    cell = cl.parse_cell(text)
    assert cell == {
        "a": 10.0,
        "b": 11.5,
        "c": 22.1,
        "alpha": 90.0,
        "beta": 90.0,
        "gamma": 120.0,
    }


@pytest.mark.unit
def test_parse_cell_raises_when_parameter_missing() -> None:
    """This test ensures missing required CIF cell fields fail loudly."""
    text = "_cell_length_a 10\n_cell_length_b 10\n"
    with pytest.raises(ValueError, match="Missing cell parameter"):
        cl.parse_cell(text)


@pytest.mark.unit
def test_extract_atoms_reads_fractional_loop_block() -> None:
    """This test ensures atom loops with fractional coordinates are extracted correctly."""
    lines = [
        "data_test",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "C11L0 C 0.1 0.2 0.3",
        "N2 N 0.4 0.5 0.6",
        "",
    ]
    atoms = cl.extract_atoms(lines)
    assert atoms[0][0] == 6
    assert atoms[0][1:] == (0.1, 0.2, 0.3)
    assert atoms[1][0] == 7
    assert atoms[1][1:] == (0.4, 0.5, 0.6)


@pytest.mark.unit
def test_extract_atoms_raises_when_no_fractional_loop_exists() -> None:
    """This test ensures invalid CIF content without fractional loops is rejected."""
    lines = ["data_test", "loop_", "_atom_site_label", "C1"]
    with pytest.raises(ValueError, match="No atom site loop"):
        cl.extract_atoms(lines)


@pytest.mark.unit
def test_parse_z_L_from_stem_parses_decitags() -> None:
    """This test ensures z and L tags in file stems are converted to decimal shifts."""
    z, l_value = cl.parse_z_L_from_stem("cof_z015_L230")
    assert z == 1.5
    assert l_value == 23.0


@pytest.mark.unit
def test_crystal_sp_extract_energy_requires_completion_and_parses_last_value() -> (
    None
):
    """This test ensures Crystal SP energy parsing uses converged outputs only."""
    obj = cl.CrystalSP()
    text = (
        "random line\n"
        "TOTAL ENERGY + DISP + GCP (AU)   -100.123\n"
        "TOTAL ENERGY + DISP + GCP (AU)   -101.456\n"
        " TELAPSE  0:00:01\n"
        "footer"
    )
    assert obj._extract_energy_au(text) == -101.456

    not_done_text = "TOTAL ENERGY + DISP + GCP (AU) -10.0\nnot finished\n"
    assert obj._extract_energy_au(not_done_text) is None


@pytest.mark.unit
def test_crystal_sp_read_writes_sorted_csv_with_relative_energy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures Crystal SP read writes deterministic CSV rows and relative energies."""
    in_dir = tmp_path / "cof-x" / "2_cof-x_matrix" / "serr"
    s1 = in_dir / "cof-z10_L20"
    s2 = in_dir / "cof-z20_L10"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)

    from coflandscaper._internal.dft import HARTREE_TO_EV, _job_title

    def submitted(folder: Path, height: int) -> str:
        geometry = [
            "CRYSTAL",
            "0 0 0",
            "1",
            f"8 9 {height} 90 90 90",
            "2",
            "6 0 0 0",
            "6 0 0 0.5",
        ]
        geometry.extend(cl.CrystalSP()._post_block.splitlines())
        title = _job_title(1, 2, geometry)
        (folder / f"{folder.name}.d12").write_text(
            "\n".join([title, *geometry])
        )
        return title + "\n"

    s1_out = s1 / "cof-z10_L20.out"
    s2_out = s2 / "cof-z20_L10.out"
    tail = "\n TELAPSE  0:00:01\nfinal"
    s1_out.write_text(
        submitted(s1, 8) + "TOTAL ENERGY + DISP + GCP (AU) -100.0" + tail,
        encoding="utf-8",
    )
    s2_out.write_text(
        submitted(s2, 9) + "TOTAL ENERGY + DISP + GCP (AU) -101.0" + tail,
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    csv_path = cl.CrystalSP().read(str(in_dir))
    assert csv_path.name == "cof-x_sp_energies_serr.csv"
    other = in_dir.parent / "incl" / "cof_z10_L20"
    other.mkdir(parents=True)
    (other / "cof_z10_L20.out").write_text(
        submitted(other, 7) + "TOTAL ENERGY + DISP + GCP (AU) -60.0" + tail
    )
    serr, incl = cl.CrystalSP().read_output("cof-x", "both")
    assert serr == csv_path
    assert pd.read_csv(incl).energy_rel_eV_per_atom.tolist() == [0.0]
    previous = csv_path.read_bytes()
    s1_out.write_text(s2_out.read_text())
    with pytest.raises(ValueError, match="does not match"):
        cl.CrystalSP().read_output("cof-x", "serr")
    assert csv_path.read_bytes() == previous
    s1_out.write_text("incomplete")
    with pytest.raises(RuntimeError, match="keeping existing"):
        cl.CrystalSP().read(str(in_dir))
    assert csv_path.read_bytes() == previous
    df = pd.read_csv(csv_path)

    assert list(df.columns) == [
        "structure",
        "z",
        "L",
        "n_atoms",
        "energy_eV",
        "energy_eV_per_atom",
        "energy_rel_eV_per_atom",
    ]
    assert list(df["structure"]) == ["cof-z10_L20", "cof-z20_L10"]
    assert df.n_atoms.tolist() == [2, 2]
    assert df.energy_eV.tolist() == pytest.approx(
        [-100 * HARTREE_TO_EV, -101 * HARTREE_TO_EV]
    )
    assert df.energy_eV_per_atom.tolist() == pytest.approx(
        [-50 * HARTREE_TO_EV, -50.5 * HARTREE_TO_EV]
    )
    assert df.energy_rel_eV_per_atom.tolist() == pytest.approx(
        [HARTREE_TO_EV / 2, 0]
    )


def test_find_last_occurrence_returns_latest_match_index() -> None:
    """This test ensures keyword scanning returns the last matching line index."""
    lines = ["A", "B keyword", "C", "D keyword"]
    assert cl.find_last_occurrence(lines, "keyword") == 3
    assert cl.find_last_occurrence(lines, "missing") == -1


@pytest.mark.unit
def test_parse_atom_lines_skips_invalid_rows_then_collects_atoms() -> None:
    """This test ensures atom parsing ignores noise and stops cleanly after parsed atoms."""
    lines = [
        "junk line",
        "1 2 C 0.1 0.2 0.3",
        "1 2 O 0.4 0.5 0.6",
        "1 2 ZZ 0.7 0.8 0.9",
        "tail",
    ]
    symbols, coords = cl.parse_atom_lines(lines, start_idx=0)
    assert symbols == ["C", "O"]
    assert coords == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.mark.unit
def test_crystal_generate_input_validates_mode_and_routes_subfolders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures Crystal generate_input validates mode and routes expected input and output folders."""
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str]] = []

    def fake_prepare(_self, root, folders):
        assert root == Path("cof-a/2_cof-a_matrix")
        calls.extend(
            (str(source), str(destination))
            for source, destination, _layers in folders
        )

    monkeypatch.setattr(cl.Crystal, "_prepare_jobs", fake_prepare)

    crystal = cl.Crystal(post_block="")
    crystal.generate_input("cof-a", mode="both")
    assert calls == [
        ("cof-a/2_cof-a_matrix/serr", "cof-a/2_cof-a_matrix/serr"),
        ("cof-a/2_cof-a_matrix/incl", "cof-a/2_cof-a_matrix/incl"),
    ]

    with pytest.raises(ValueError, match="mode must be"):
        crystal.generate_input("cof-a", mode="bad")


@pytest.mark.unit
def test_crystal_sp_read_output_uses_standard_csv_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures CrystalSP read_output uses common mode-specific CSV names by default."""
    calls: list[tuple[str, str | None]] = []

    def fake_read(
        _self: cl.CrystalSP,
        input_folder: str,
        output_csv_dir: str | None = None,
        *,
        cof_name: str | None = None,
    ) -> Path:
        assert cof_name == "cof-a"
        calls.append((input_folder, output_csv_dir))
        out_dir = output_csv_dir or "cof-a/3_cof-a_landscape"
        mode_tag = Path(input_folder).name
        return Path(f"{out_dir}/cof-a_sp_energies_{mode_tag}.csv")

    monkeypatch.setattr(cl.CrystalSP, "read", fake_read)

    outputs = cl.CrystalSP().read_output("cof-a", mode="both")

    assert calls == [
        ("cof-a/2_cof-a_matrix/serr", None),
        ("cof-a/2_cof-a_matrix/incl", None),
    ]
    assert outputs == [
        Path("cof-a/3_cof-a_landscape/cof-a_sp_energies_serr.csv"),
        Path("cof-a/3_cof-a_landscape/cof-a_sp_energies_incl.csv"),
    ]


@pytest.mark.unit
def test_crystal_sp_read_does_not_create_default_output_dir_on_missing_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures failing CrystalSP reads do not leave empty default output folders."""
    in_dir = tmp_path / "cof-x" / "2_cof-x_matrix" / "serr"
    in_dir.mkdir(parents=True)

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"No valid \.out files found"):
        cl.CrystalSP().read(str(in_dir))

    assert not (tmp_path / "cof-x" / "3_cof-x_landscape").exists()


def test_dft_optimization_routes_nested_jobs_by_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    from ase import Atoms

    from coflandscaper._internal.dft import HARTREE_TO_EV
    from coflandscaper._internal.site_identity import SITE_ID, write_sites

    base = Path("c/4_c_optimization")
    reader = cl.CrystalOpt()
    for mode, layers in (("incl", 1), ("serr", 2)):
        folder = Path("c/3_c_landscape/selection") / mode
        folder.mkdir(parents=True)
        atoms = Atoms(
            "CN" * layers,
            cell=[8, 9, layers * 4],
            pbc=True,
            positions=[[i, j, 4 * i] for i in range(layers) for j in range(2)],
        )
        atoms.new_array(
            SITE_ID,
            np.array(
                [
                    f"{symbol}CL{j}L{i}P2N{layers}"
                    for i in range(layers)
                    for j, symbol in enumerate("CN")
                ]
            ),
        )
        write_sites(folder / "same.cif", atoms)
    reader.generate_input("c", "both", opt_layers_serrated=4)
    for mode, layers in (("incl", 2), ("serr", 4)):
        job = base / mode / "same"
        title = (job / "same.d12").read_text().splitlines()[0]
        assert title.startswith(f"CLSTACK1 2 {layers} ")
        completed_output(
            job / "same.d12",
            -4.0,
            reason="energy_stagnation" if mode == "serr" else "four_tests",
        )
    with pytest.raises(ValueError, match="fresh calculation directory"):
        reader.generate_input("c", "both")
    (table,) = reader.read_output("c", "both")
    assert table.name == "c_opt_energies.csv"
    expected = pd.read_csv(table)
    assert expected.n_atoms.tolist() == [4, 8]
    assert expected.energy_eV.tolist() == pytest.approx(
        [-4 * HARTREE_TO_EV] * 2
    )
    assert expected.energy_rel_eV_per_atom.tolist() == pytest.approx(
        [0, HARTREE_TO_EV / 2]
    )
    assert expected["stacking_mode"].tolist() == ["incl", "serr"]
    assert expected.loc[0, "energy_eV_per_atom"] == pytest.approx(
        -4 * HARTREE_TO_EV / 4
    )
    assert expected.loc[1, "energy_eV_per_atom"] == pytest.approx(
        -4 * HARTREE_TO_EV / 8
    )
    assert reader.read(str(base / "incl")) == table
    pd.testing.assert_frame_equal(pd.read_csv(table), expected)
    assert expected.optimization_status.tolist() == [
        "converged",
        "unconverged",
    ]
    assert expected.stop_reason.tolist() == ["four_tests", "energy_stagnation"]
    assert expected.program_status.tolist() == ["completed", "completed"]
    reader.extract_cif("c", "both")
    with pytest.warns(UserWarning, match="4 layers"):
        cl.AnalyzeStacking().run("c", print_values=False)
    summary = pd.read_csv("c/5_c_analysis/final_structures.csv").set_index(
        "Stacking"
    )
    assert summary.loc["serr", "stop_reason"] == "energy_stagnation"
    # A partial rerun must never inherit first-point energies from the old schema.
    historical = expected.drop(
        columns=["optimization_status", "stop_reason", "program_status"]
    )
    historical.to_csv(table, index=False)
    saved_old = table.read_bytes()
    for method in (
        lambda: reader.read(str(base / "incl")),
        lambda: reader.read_output("c", "incl"),
        lambda: cl.AnalyzeStacking().run("c", "incl"),
    ):
        with pytest.raises(ValueError, match="schema"):
            method()
        assert table.read_bytes() == saved_old
    table.unlink()
    reader.read_output("c", "both")
    incl = base / "incl/same/same.out"
    incl.write_text(incl.read_text().replace("-4.0", "-1.0"))
    reader.read_output("c", "incl")
    assert pd.read_csv(table).energy_rel_eV_per_atom.tolist() == pytest.approx(
        [HARTREE_TO_EV / 4, 0]
    )
    # The CSV and CIF readers reject the same unpaired geometry.
    good = incl.read_text()
    published_cif = base / "incl/same.cif"
    existing_cif = published_cif.read_bytes()
    _, final_block = good.split("FINAL OPTIMIZED GEOMETRY")
    incl.write_text(
        good.replace(
            "FINAL OPTIMIZED GEOMETRY" + final_block,
            "FINAL OPTIMIZED GEOMETRY"
            + final_block.replace("0.01 ", "0.37 ", 1),
        )
    )
    assert incl.read_text() != good
    with pytest.raises(RuntimeError, match="indexed positions"):
        reader.read(str(base / "incl"))
    with pytest.raises(ValueError, match="indexed positions"):
        reader.extract_structures(str(base / "incl"))
    with pytest.raises(ValueError, match="indexed positions"):
        reader.extract_cif("c", "both", output_base_folder="unpublished")
    assert not Path("unpublished").exists()
    assert published_cif.read_bytes() == existing_cif
    incl.write_text(good)
    saved = table.read_bytes()
    (base / "serr/same/same.out").write_text("incomplete")
    with pytest.raises(RuntimeError, match="keeping existing"):
        reader.read_output("c", "both")
    assert table.read_bytes() == saved
    job = base / "incl/same/same.d12"
    original = job.read_text()
    job.write_text(original.replace("CLSTACK1", "historical"))
    with pytest.raises(ValueError, match="Missing verified"):
        reader.read(str(base / "incl"))
    job.write_text(original)
    out = job.with_suffix(".out")
    out.write_text(out.read_text().replace("CLSTACK1", "unmatched"))
    with pytest.raises(ValueError, match="does not match"):
        reader.read_output("c", "incl")
    assert table.read_bytes() == saved

    legacy = base / "c_opt_energies_per_layer_dft.csv"
    legacy.write_text("historical")
    with pytest.raises(ValueError, match="Historical"):
        reader.read_output("c", "both")
    assert legacy.read_text() == "historical"
    assert table.read_bytes() == saved


@pytest.mark.parametrize(
    ("reason", "status", "program"),
    [
        ("four_tests", "converged", "completed"),
        ("first_point_gradient", "converged", "completed"),
        ("energy_stagnation", "unconverged", "completed"),
        ("max_geometry_cycles", "unconverged", "failed"),
    ],
)
def test_terminal_optimization_outcomes(reason, status, program) -> None:
    geom = fraction_block(np.array([[0.1, 0.2, 0.3]]), [0])
    text = terminal_text(geom, geom, geom, -1943.681116337, reason)
    if reason == "first_point_gradient":
        # At point one the corrected total and the bare electronic energy differ.
        text = text.replace(
            "TOTAL ENERGY(DFT)(AU)(  6) -1943.6811163370000",
            "TOTAL ENERGY(DFT)(AU)(  6) -1943.6000000000000\nTOTAL ENERGY + DISP + GCP (AU) -1943.6811163370000",
        )
    if reason == "four_tests":
        # Both an earlier failed trial and a provisional stagnation stop are superseded.
        text = (
            text.replace(
                "OPTIMIZATION - POINT 2",
                "OPTIMIZATION - POINT 2\nENERGY CHANGE > 0: STEP REJECTED. RETRYING WITH A NEW STEP\n"
                "COORDINATE AND CELL OPTIMIZATION - POINT 3\n"
                "FLAT SURFACE - NO CHANGE IN ENERGY FOR   4 STEPS\n"
                "CONVERGENCE TESTS NOT SATISFIED AFTER 3 ENERGY AND GRADIENT CALCULATIONS\n"
                "FINALRUN OPTION: RE-STARTING OPTIMIZATION\n"
                "COORDINATE AND CELL OPTIMIZATION - POINT 4",
            )
            .replace("AFTER 2 ENERGY", "AFTER 4 ENERGY")
            .replace("POINTS 2 *", "POINTS 4 *")
        )
        # The last printed digit differs between the point and the terminal summary.
        text = text.replace(
            "-1943.6811163370000", "-1.9436811163374E+03"
        ).replace("-1943.681116337000 ", "-1.943681116337E+03 ")
    r = _terminal_optimization(text)
    assert (r.optimization_status, r.stop_reason, r.program_status) == (
        status,
        reason,
        program,
    )
    assert r.energy == -1943.681116337
    assert cl.CrystalOpt()._extract_energy_au(text) == r.energy


@pytest.mark.parametrize(
    ("old", "new", "program", "diagnostic"),
    [
        ("POINTS 2 *", "POINTS 3 *", "completed", "point differs"),
        (
            "-4.0000000000000 ",
            "-4.1230000000000 ",
            "completed",
            "point energy",
        ),
        (
            "MAX GRADIENT 0.000076",
            "STEP REJECTED\nMAX GRADIENT 0.000076",
            "completed",
            "unverified",
        ),
        (
            "CONVERGED YES\nRMS DISPLAC.",
            "CONVERGED NO\nRMS DISPLAC.",
            "completed",
            "contradictory",
        ),
        (
            "TTTTTTTTTT END",
            "FINALRUN OPTION: RE-STARTING OPTIMIZATION\nTTTTTTTTTT END",
            "completed",
            "superseded",
        ),
        (
            "TTTTTTTTTT END",
            "TOTAL ENERGY + DISP + GCP (AU) -5.0\nTTTTTTTTTT END",
            "completed",
            "unverified",
        ),
        ("END         TELAPSE", "OPTI        TELAPSE", "incomplete", "footer"),
        (
            "EEEEEEEEEE TERMINATION  DATE",
            "scheduler exit code 0",
            "incomplete",
            "footer",
        ),
        ("* OPT END - CONVERGED", "* OPT END - OTHER", "completed", "OPT END"),
    ],
)
def test_unverified_result_is_not_an_energy(
    old, new, program, diagnostic
) -> None:
    geom = fraction_block(np.array([[0.1, 0.2, 0.3]]), [0])
    original = terminal_text(geom, geom, geom, -4)
    assert old in original
    text = original.replace(old, new)
    r = _terminal_optimization(text)
    assert (r.optimization_status, r.program_status) == ("unknown", program)
    assert diagnostic in r.stop_reason
    assert r.energy is None
    assert r.atoms is None
    assert cl.CrystalOpt()._extract_energy_au(text) is None


def test_geometry_or_limit_mismatch_and_scf_failure() -> None:
    geom = fraction_block(np.array([[0.1, 0.2, 0.3]]), [0])
    moved = fraction_block(np.array([[0.1, 0.25, 0.3]]), [0])
    text = terminal_text(geom, geom, moved, -4)
    assert "indexed positions" in _terminal_optimization(text).stop_reason
    limit = terminal_text(geom, geom, geom, -4, "max_geometry_cycles")
    r = _terminal_optimization(
        limit.replace(
            "ALLOWED NUMBER OF STEPS  2", "ALLOWED NUMBER OF STEPS  500"
        )
    )
    assert (r.optimization_status, r.program_status, r.energy) == (
        "unknown",
        "failed",
        None,
    )
    scf = (
        "COORDINATE AND CELL OPTIMIZATION - POINT 1\n"
        "== SCF ENDED - TOO MANY CYCLES            E(AU) -2.1554440836726E+04 CYCLES  50\n"
        "ERROR **** OPTGEOM **** SCF FAILED - OPTGEOM STOP\n"
        "TTTTTTTTTT ERR         TELAPSE 7023.39 TCPU 140406.71"
    )
    r = _terminal_optimization(scf)
    assert (
        r.optimization_status,
        r.stop_reason,
        r.program_status,
        r.energy,
    ) == ("unknown", "SCF failure", "failed", None)
    interrupted = text.split("TOTAL ENERGY(DFT)", 1)[0]
    r = _terminal_optimization(interrupted)
    assert (r.optimization_status, r.program_status, r.energy) == (
        "unknown",
        "incomplete",
        None,
    )
