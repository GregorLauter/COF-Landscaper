from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from crystal_output import completed_output, fraction_block, terminal_text

from coflandscaper import (
    PXRD,
    AnalyzeStacking,
    CrystalOpt,
    Porosity,
    VisualizeCOF,
)
from coflandscaper._internal import dft
from coflandscaper._internal.site_identity import (
    SITE_ID,
    read_sites,
    write_sites,
)


def cart_block(frac: np.ndarray, order: list[int]) -> list[str]:
    xyz = frac * [10, 10, 8]
    return [
        "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS (ANGSTROM)",
        "X Y Z",
        "10 0 0",
        "0 10 0",
        "0 0 8",
        "",
        "CARTESIAN COORDINATES - PRIMITIVE CELL",
        "****",
        "ATOM X Y Z",
        "****",
        *[f"{i + 1} 6 C " + " ".join(map(str, xyz[i])) for i in order],
        "",
    ]


@pytest.mark.parametrize("cartesian", [True, False])
def test_identified_crystal_job(tmp_path: Path, *, cartesian: bool) -> None:
    frac = np.array(
        [
            [0.1, 0.2, 0.1],
            [0.23, 0.31, 0.6],
            [0.42, 0.51, 0.08],
            [0.55, 0.62, 0.58],
        ]
    )
    atoms = Atoms("C4", cell=[10, 10, 8], pbc=True, scaled_positions=frac)
    labels = ["CCL0L0P2N2", "CCL0L1P2N2", "CCL1L0P2N2", "CCL1L1P2N2"]
    atoms.new_array(SITE_ID, np.array(labels))
    source = tmp_path / "s.cif"
    write_sites(source, atoms[[3, 0, 1, 2]])
    reader = CrystalOpt()
    job = tmp_path / "s.d12"
    job.write_text(reader._job_input(source, job, None))
    title = job.read_text().splitlines()[0]
    initial = fraction_block(frac, [2, 0, 1, 3])
    final = frac + np.array(
        [[0.025, 0, 0], [0, 0, 0], [-0.07, 0.02, 0], [0, 0, -0.01]]
    )
    orders = [1, 3, 2, 0]
    lines = [
        title,
        *initial,
        "FINAL OPTIMIZED GEOMETRY",
        *fraction_block(final, orders),
    ]
    if cartesian:
        lines += cart_block(final, orders[::-1])
    mode = tmp_path / "opt/incl"
    directory = mode / "s"
    directory.mkdir(parents=True)
    job = job.rename(directory / job.name)
    out = directory / "s.out"
    out.write_text(
        terminal_text(
            lines[: 1 + len(initial)],
            fraction_block(final, orders),
            lines[2 + len(initial) :],
            -4.0,
        )
    )
    (path,) = reader.extract_cif(
        "c", "incl", input_base_folder=str(mode.parent)
    )
    assert path == mode / "s.cif"
    assert not (directory / "s.cif").exists()
    assert {p.name for p in directory.iterdir()} == {"s.d12", "s.out"}
    result = read_sites(path, required=True)
    assert result.arrays[SITE_ID].tolist() == labels
    np.testing.assert_allclose(
        result.get_scaled_positions(), final, atol=1e-12
    )
    assert AnalyzeStacking()._collect_cifs(mode) == [str(path)]
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible calculator"):
        CrystalOpt(shrink="1 1 1").extract_cif(
            "c", "incl", input_base_folder=str(mode.parent)
        )
    assert path.read_bytes() == original
    # A different level of theory with identical coordinates cannot reuse the output.
    foreign = tmp_path / "foreign.d12"
    foreign.write_text(
        CrystalOpt(functional="PBE")._job_input(source, foreign, None)
    )
    with pytest.raises(ValueError, match="does not match"):
        dft._extract_identified_geometry(lines, foreign)

    for broken in (
        [
            title,
            *fraction_block(frac[[1, 0, 2, 3]], list(range(4))),
            *lines[1 + len(initial) :],
        ],
        [
            title,
            *initial,
            "FINAL OPTIMIZED GEOMETRY",
            *fraction_block(final, [0, 1, 1, 3]),
        ],
        [
            title,
            *initial,
            "FINAL OPTIMIZED GEOMETRY",
            *fraction_block(final, [1, 2, 3]),
        ],
        [s.replace("T 6 C", "T 7 C") for s in lines],
        ["wrong title", *lines[1:]],
    ):
        with pytest.raises(ValueError, match="CRYSTAL"):
            dft._extract_identified_geometry(broken, job)
    job.write_text(job.read_text().replace("6 0.100000000", "6 0.120000000"))
    with pytest.raises(ValueError, match="original indexed input"):
        dft._extract_identified_geometry(lines, job)


def test_archived_crystal23_cartesian_and_fractional_serials() -> None:
    # Unmodified final geometry block from direct DFT COF-LZU-1_z34_L020_serr.
    path = (
        Path(__file__).parent
        / "fixtures/cof-lzu-1/crystal23-final-geometry.txt"
    )
    lines = path.read_text().splitlines()
    a = dft._parse_primary_structure(lines)
    b = dft._parse_fallback_structure(lines)
    assert a is not None
    assert b is not None
    for atoms in (a, b):
        np.testing.assert_array_equal(
            atoms.arrays["crystal_index"], np.arange(1, 133)
        )
        np.testing.assert_allclose(
            atoms.get_scaled_positions(wrap=False)[0] % 1,
            [0.5071785663048, 0.3000519513772, 0.2675835456429],
            atol=1e-10,
            rtol=0,
        )
    np.testing.assert_allclose(
        a.get_scaled_positions(), b.get_scaled_positions(), atol=2e-11, rtol=0
    )


def _candidate(root: Path, stem: str, layers: int) -> Path:
    folder = root / "input"
    folder.mkdir(parents=True, exist_ok=True)
    atoms = Atoms(
        "C" * (2 * layers),
        cell=[10, 10, 3.5 * layers],
        pbc=True,
        scaled_positions=[
            [0.2 * (p + 1), 0.1, (k + 0.2) / layers]
            for p in range(2)
            for k in range(layers)
        ],
    )
    atoms.new_array(
        SITE_ID,
        np.array(
            [f"CCL{p}L{k}P2N{layers}" for p in range(2) for k in range(layers)]
        ),
    )
    path = folder / f"{stem}.cif"
    write_sites(path, atoms[::-1])
    return path


def test_standalone_refinement(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = Path("DFT")
    cases = {"001": (1, -2), "NA": (2, -6), "four.layer": (4, -8)}
    sources = {
        name: _candidate(root, name, layers).read_bytes()
        for name, (layers, _) in cases.items()
    }
    calc = CrystalOpt(shrink="1 1 4")
    jobs = calc.prepare_refinement()
    assert jobs == calc.prepare_refinement()
    for job in jobs:
        layers, energy = cases[job.stem]
        assert job == root / "jobs" / job.stem / f"{job.stem}.d12"
        _, parents, submitted_layers = dft._identified_job(job)
        assert (parents, submitted_layers) == (2, layers)
        completed_output(
            job,
            energy,
            reason="max_geometry_cycles" if job.stem == "NA" else "four_tests",
        )

    csv_path = calc.read_refinement()
    assert csv_path == root / "energies.csv"
    folder = root / "optimized"
    assert {p.name for p in folder.iterdir()} == {
        f"{name}.cif" for name in cases
    }
    table = pd.read_csv(
        csv_path, dtype={"structure": str}, keep_default_na=False
    ).set_index("structure")
    assert set(table) == {
        "n_atoms",
        "energy_eV",
        "energy_eV_per_atom",
        "energy_rel_eV_per_atom",
        "optimization_status",
        "stop_reason",
        "program_status",
    }
    for name, (layers, energy) in cases.items():
        filename = f"{name}.cif"
        original = root / "input" / filename
        assert original.read_bytes() == sources[name]
        initial = read_sites(original, required=True)
        final = read_sites(folder / filename, required=True)
        assert set(initial.arrays[SITE_ID]) == set(final.arrays[SITE_ID])
        np.testing.assert_allclose(
            final.get_scaled_positions(),
            initial.get_scaled_positions()[::-1] + np.array([0.01, 0, 0]),
        )
        per_atom = energy / (2 * layers)
        assert table.loc[
            name, list(dft._ENERGY_FIELDS)
        ].tolist() == pytest.approx(
            [
                2 * layers,
                energy * dft.HARTREE_TO_EV,
                per_atom * dft.HARTREE_TO_EV,
                (per_atom + 1.5) * dft.HARTREE_TO_EV,
            ]
        )
    current = csv_path.read_bytes()
    table.drop(columns=list(dft._CRYSTAL_STATUS_FIELDS)).to_csv(csv_path)
    historical = csv_path.read_bytes()
    with pytest.raises(ValueError, match="schema"):
        calc.read_refinement()
    assert csv_path.read_bytes() == historical
    csv_path.unlink()
    assert calc.read_refinement() == csv_path
    assert csv_path.read_bytes() == current
    assert calc.read_refinement() == csv_path
    with pytest.warns(UserWarning, match="4 layers"):
        analysis = AnalyzeStacking().analyze_folder()
    assert analysis["Stacking"].isna().all()
    analysis = analysis.set_index("filename")
    assert analysis.loc["001.cif", "ILD"] == pytest.approx(3.5)
    assert tuple(analysis.loc["NA.cif", list(dft._CRYSTAL_STATUS_FIELDS)]) == (
        "unconverged",
        "max_geometry_cycles",
        "failed",
    )
    assert analysis.loc["NA.cif", "ILS"] == pytest.approx(0)
    assert pd.isna(analysis.loc["four.layer.cif", "ILD"])
    assert analysis.loc["four.layer.cif", "n_atoms"] == 8
    assert analysis.loc["four.layer.cif", "energy_eV"] == pytest.approx(
        -8 * dft.HARTREE_TO_EV
    )
    assert (root / "analysis/final_structures.csv").is_file()

    monkeypatch.setattr("py3Dmol.view.show", lambda _self: None)
    assert len(VisualizeCOF().view(folder)) == len(cases)
    xy = Path(PXRD().produce_xy(folder, root / "analysis/xy"))
    assert {p.stem for p in xy.glob("*.xy")} == set(cases)
    monkeypatch.setattr(
        "coflandscaper._internal.porosity.find_spec", lambda _name: True
    )
    monkeypatch.setattr(Porosity, "_analyse", lambda _self, _cif: {})
    pores = Porosity().run(
        input_path=folder, output_path=root / "analysis/porosity.csv"
    )
    assert set(pores.structure) == set(cases)


def test_refinement_energies_require_optimized_geometries(
    tmp_path: Path,
) -> None:
    root = tmp_path / "custom-refinement"
    source = _candidate(root, "sample", 2)
    calc = CrystalOpt()
    (job,) = calc.prepare_refinement(root)
    analyzer = AnalyzeStacking()
    geometry = analyzer.analyze_folder(source.parent, tmp_path / "geometry")
    assert geometry.ILD.tolist() == pytest.approx([3.5])
    assert geometry.energy_eV.isna().all()

    completed_output(job, -2)
    csv_path = calc.read_refinement(root)
    final = root / "optimized" / source.name
    assert len(read_sites(source)) == len(read_sites(final))
    output = tmp_path / "custom-analysis"
    result = analyzer.analyze_folder(final.parent, output, energy_csv=csv_path)
    assert result.filename.tolist() == [source.name]
    assert result.energy_eV.tolist() == pytest.approx([-2 * dft.HARTREE_TO_EV])

    saved = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(ValueError, match=r"CRYSTAL23.*optimized"):
        analyzer.analyze_folder(source.parent, output)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == saved
    with pytest.raises(ValueError, match=r"CRYSTAL23.*optimized"):
        analyzer.analyze_folder(source.parent, energy_csv=csv_path)
    assert not (root / "analysis").exists()


def test_refinement_rejects_incompatible_or_partial_results(
    tmp_path: Path,
) -> None:
    root = tmp_path / "independent"
    a = _candidate(root, "candidate-a", 1)
    write_sites(a.with_name("bad.cif"), Atoms("C", cell=[4, 4, 4], pbc=True))
    calc = CrystalOpt()
    with pytest.raises(ValueError, match="identity"):
        calc.prepare_refinement(root)
    assert not (root / "jobs").exists()
    a.with_name("bad.cif").unlink()
    (first,) = calc.prepare_refinement(root)
    completed_output(first, -1)
    csv_path = calc.read_refinement(root)
    cif = root / "optimized" / a.name
    saved = (csv_path.read_bytes(), cif.read_bytes())
    second = _candidate(root, "candidate-b", 2)
    _, job = calc.prepare_refinement(root)
    with pytest.raises(FileNotFoundError, match="candidate-b"):
        calc.read_refinement(root)
    out = job.with_suffix(".out")
    out.write_text(first.with_suffix(".out").read_text())
    with pytest.raises(ValueError, match="does not match"):
        calc.read_refinement(root)
    completed_output(job, -9)
    completed = out.read_text()
    out.write_text(completed.replace("TELAPSE", "incomplete"))
    with pytest.raises(ValueError, match="unknown \\(incomplete\\)"):
        calc.read_refinement(root)
    out.write_text(completed)
    with pytest.raises(ValueError, match="Incompatible calculator"):
        CrystalOpt(functional="PBE").read_refinement(root)
    assert (csv_path.read_bytes(), cif.read_bytes()) == saved
    assert not (root / "optimized" / second.name).exists()
    calc.read_refinement(root)
    table = pd.read_csv(csv_path).set_index("structure")
    assert table.loc["candidate-a", "energy_rel_eV_per_atom"] == pytest.approx(
        1.75 * dft.HARTREE_TO_EV
    )
    csv_bytes = csv_path.read_bytes()
    cif.write_text("unrelated CIF")
    with pytest.raises(
        ValueError, match="Incompatible existing optimized CIF"
    ):
        calc.read_refinement(root)
    assert cif.read_text() == "unrelated CIF"
    assert csv_path.read_bytes() == csv_bytes
    cif.write_bytes(saved[1])
    completed_output(first, -7)
    with pytest.raises(
        ValueError, match="Incompatible existing refinement energies"
    ):
        calc.read_refinement(root)
    assert csv_path.read_bytes() == csv_bytes
    _candidate(root, "candidate-a", 4)
    with pytest.raises(
        ValueError, match="incompatible existing CRYSTAL input"
    ):
        calc.prepare_refinement(root)
    with pytest.raises(
        ValueError, match="incompatible existing CRYSTAL input"
    ):
        calc.read_refinement(root)
    (root / "optimization_provenance.json").unlink()
    with pytest.raises(ValueError, match="Missing calculator provenance"):
        calc.prepare_refinement(root)
    assert csv_path.read_bytes() == csv_bytes


def test_flat_folder_analysis_protects_existing_summary(
    tmp_path: Path,
) -> None:
    cif = _candidate(tmp_path, "first", 2)
    analysis = AnalyzeStacking()
    output = tmp_path / "results"
    result = analysis.analyze_folder(cif.parent, output)
    assert result.filename.tolist() == [cif.name]
    assert result.ILD.tolist() == pytest.approx([3.5])
    assert result.energy_eV.isna().all()
    summary = output / "final_structures.csv"
    original = summary.read_bytes()
    with pytest.raises(FileNotFoundError, match="Missing energy CSV"):
        analysis.analyze_folder(
            cif.parent, output, energy_csv=tmp_path / "absent.csv"
        )
    energies = tmp_path / "energies.csv"
    energies.write_text(
        "structure,n_atoms,energy_eV,energy_eV_per_atom,energy_rel_eV_per_atom\nfirst,3,-6,-2,0\n"
    )
    with pytest.raises(ValueError, match="provenance"):
        analysis.analyze_folder(cif.parent, output)
    (tmp_path / "optimization_provenance.json").write_text(
        '{"route":"ASE","calculator":"EMT","settings":{}}'
    )
    with pytest.raises(ValueError, match="atom count"):
        analysis.analyze_folder(cif.parent, tmp_path / "new-results")
    assert summary.read_bytes() == original
