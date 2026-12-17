import csv
import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

from coflandscaper import AnalyzeStacking, VisualizeCOF, utilities


def _energy(value, relative):
    return {
        "n_atoms": 1,
        "energy_eV": value,
        "energy_eV_per_atom": value,
        "energy_rel_eV_per_atom": relative,
    }


def test_package_warning_routing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(utilities, "_in_notebook", lambda: False)
    with pytest.warns(UserWarning, match=r"^original$"):
        utilities._warn("original", notebook_message="brief")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", UserWarning)
        utilities._warn("ignored")
        assert not caught
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match=r"^escalated$"):
            utilities._warn("escalated")
        monkeypatch.setattr(utilities, "_in_notebook", lambda: True)
        utilities._warn("original", notebook_message="brief")
        utilities._warn("second")
        assert not caught
    output = capsys.readouterr()
    assert output.out == "⚠ brief\n⚠ second\n"
    assert not output.err


def test_resolve_modes() -> None:
    """This test ensures mode parsing stays stable for valid CLI/API inputs."""
    analyzer = AnalyzeStacking()

    assert analyzer._resolve_modes("incl") == ["incl"]
    assert analyzer._resolve_modes("serr") == ["serr"]
    assert analyzer._resolve_modes("both") == ["serr", "incl"]

    with pytest.raises(
        ValueError, match="mode must be 'incl', 'serr', or 'both'"
    ):
        analyzer._resolve_modes("bad")


def test_load_energy_map_skips_malformed_rows(tmp_path: Path) -> None:
    """This test ensures CSV parsing keeps only valid rows used by downstream analysis."""
    analyzer = AnalyzeStacking()
    csv_path = tmp_path / "cof-a_opt_energies.csv"
    csv_path.write_text(
        "structure,stacking_mode,n_atoms,energy_eV,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "good_serr,serr,1,-10.0,-10.0,0.0\n"
        "good_incl,incl,1,-9.9,-9.9,0.1\n"
        "bad_mode,other,1,-9.0,-9.0,0.2\n"
        "missing_structure,,1,-8.0,-8.0,0.3\n"
        "bad_float,serr,1,NaN,NaN,nope\n"
    )

    result = analyzer._load_energy_map(
        cof_name="cof-a", input_base_path=tmp_path
    )

    assert result == {
        ("serr", "good_serr"): _energy(-10.0, 0.0),
        ("incl", "good_incl"): _energy(-9.9, 0.1),
    }


def test_run_writes_expected_csv_schema_for_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This test ensures the exported analysis CSV keeps the expected reviewer-facing schema."""
    analyzer = AnalyzeStacking()

    def fake_collect(_folder: Path) -> list[str]:
        return [str(tmp_path / _folder.name / "mock-a.cif")]

    def fake_metrics(input_file: str) -> dict[str, float]:
        return (
            {"ILD": 1.234, "ILS": 0.0}
            if Path(input_file).parent.name == "serr"
            else {"ILD": 3.456, "ILS": 4.567}
        )

    def fake_energy_map(**_kwargs):
        return {
            ("serr", "mock-a"): _energy(-10.0, 0.0),
            ("incl", "mock-a"): _energy(-9.0, 1.0),
        }

    monkeypatch.setattr(analyzer, "_collect_cifs", fake_collect)
    monkeypatch.setattr(analyzer, "_compute_metrics", fake_metrics)
    monkeypatch.setattr(analyzer, "_load_energy_map", fake_energy_map)

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    (input_dir / "optimization_provenance.json").write_text(
        '{"route":"ASE","calculator":"EMT","settings":{}}'
    )
    out_dir = tmp_path / "analysis"
    result = analyzer.run(
        cof_name="cof-a",
        mode="both",
        input_base=tmp_path / "in",
        output_base=out_dir,
    )

    assert capsys.readouterr().out == (
        "Serrated:\n"
        " ILD (Å)  ILS (Å)  Erel (eV/atom)\n"
        "   1.23     0.00          0\n"
        "Inclined:\n"
        " ILD (Å)  ILS (Å)  Erel (eV/atom)\n"
        "   3.46     4.57          1\n"
    )

    output_csv = out_dir / "final_structures.csv"
    assert output_csv.exists()

    with output_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    assert reader.fieldnames is not None
    assert reader.fieldnames[:8] == [
        "Stacking",
        "filename",
        "ILD",
        "ILS",
        "n_atoms",
        "energy_eV",
        "energy_eV_per_atom",
        "energy_rel_eV_per_atom",
    ]
    assert list(result.columns) == ["Stacking", "filename", "ILD", "ILS"]
    assert list(result.itertuples(index=False, name=None)) == [
        ("serr", "mock-a.cif", "1.23", "0.00"),
        ("incl", "mock-a.cif", "3.46", "4.57"),
    ]
    assert {
        row["Stacking"]: (
            row["energy_eV_per_atom"],
            row["energy_rel_eV_per_atom"],
        )
        for row in rows
    } == {"serr": ("-10.0", "0.0"), "incl": ("-9.0", "1.0")}
    assert len(rows) == 2
    assert {row["Stacking"] for row in rows} == {"serr", "incl"}
    assert {row["filename"] for row in rows} == {"mock-a.cif"}
    assert {(row["ILD"], row["ILS"]) for row in rows} == {
        ("1.234", "0.0"),
        ("3.456", "4.567"),
    }


@pytest.mark.parametrize("route", ["standard", "DFT", "PXRD"])
def test_notebook_stacking_summary(
    tmp_path, monkeypatch, capsys, route
) -> None:
    monkeypatch.setattr(
        "coflandscaper._internal.analyze._in_notebook", lambda: True
    )
    analyzer = AnalyzeStacking()
    folder = tmp_path / ("serr" if route == "standard" else "optimized")
    folder.mkdir()
    names = ["cell.A", "cell.B"]
    if route != "PXRD":
        names.append("cell.C")
    for name in names:
        (folder / f"{name}.cif").touch()

    def metrics(path):
        if Path(path).stem == "cell.C":
            return {"layers": 4, "n_atoms": 4}
        slipped = Path(path).stem == "cell.B"
        return {
            "layers": 2,
            "n_atoms": 4,
            "ILD": 3.456789,
            "ILS": 1.234567 if slipped else 0.0,
            "inclined_magnitude": 0.246812 if slipped else 0.0,
            "mean_internal": 1.215678 if slipped else 0.0,
        }

    monkeypatch.setattr(analyzer, "_compute_metrics", metrics)
    provenance: dict[str, object] = {
        "route": "ASE",
        "calculator": "EMT",
        "settings": {},
    }
    energies = pd.DataFrame(
        {
            "structure": ["cell.A", "cell.B", "cell.C"],
            "n_atoms": 4,
            "energy_eV_per_atom": [-7.123456789, -7.121111100, -7.118765411],
            "energy_rel_eV_per_atom": [0.0, 0.002345689, 0.004691378],
        }
    )
    energies["energy_eV"] = 4 * energies.energy_eV_per_atom
    csv_name = "energies.csv"
    if route == "DFT":
        provenance.update(route="CRYSTAL23", calculator="CRYSTAL23")
        energies["optimization_status"] = [
            "converged",
            "unconverged",
            "unknown",
        ]
        energies["stop_reason"] = [
            "four_tests",
            "max_geometry_cycles",
            "unknown",
        ]
        energies["program_status"] = ["completed", "failed", "completed"]
    else:
        energies = energies.iloc[:2].copy()
        energies["stopped_due_to_max_steps"] = [False, True]
        if route == "standard":
            csv_name = "test_opt_energies.csv"
            energies["stacking_mode"] = "serr"
        else:
            provenance.update(fixed_cell=True, output_folder="optimized")
    (tmp_path / "optimization_provenance.json").write_text(
        json.dumps(provenance)
    )
    energies.to_csv(tmp_path / csv_name, index=False)
    output = tmp_path / "analysis"
    if route == "standard":
        result = analyzer.analyze("test", "serr", tmp_path, output)
        assert list(result) == ["Stacking", "filename", "ILD", "ILS"]
        assert result.ILD.tolist() == ["3.46", "3.46", ""]
    else:
        result = analyzer.analyze_folder(folder)
        assert result.ILD.iloc[0] == 3.456789
        assert result.inclined_magnitude.iloc[1] == 0.246812
        assert result.mean_internal.iloc[1] == 1.215678
        assert result.energy_rel_eV_per_atom.iloc[1] == 0.002345689
        assert result.Stacking.isna().all()
    assert not capsys.readouterr().out
    columns = [
        "Structure",
        "ILD (Å)",
        "ILS (Å)",
        "ILS inclined (Å)",
        "ILS serrated (Å)",
        "E (eV/atom)",
        "ΔE (meV/atom)",
        "Converged",
    ]
    expected = [
        ["cell.A", "3.46", "0.00", "0.00", "0.00", "-7.1235", "0.00", "Yes"],
        ["cell.B", "3.46", "1.23", "0.25", "1.22", "-7.1211", "2.35", "No"],
    ]
    if route == "DFT":
        expected.append(["cell.C", "—", "—", "—", "—", "-7.1188", "4.69", "—"])
    if route == "standard":
        expected.append(["cell.C", "—", "—", "—", "—", "—", "—", "—"])
        columns.insert(0, "Stacking")
        expected = [["serr", *row] for row in expected]
    display = pd.DataFrame(expected, columns=columns)
    assert result._repr_html_() == display.to_html(index=False)
    result.loc[0, "ILD"] = "3.55" if route == "standard" else 3.55
    display.loc[0, "ILD (Å)"] = "3.55"
    assert result._repr_html_() == display.to_html(index=False)
    with (output / "final_structures.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["filename"] == "cell.A.cif"
    assert rows[0]["ILD"] == "3.456789"
    assert rows[1]["inclined_magnitude"] == "0.246812"
    assert rows[1]["mean_internal"] == "1.215678"
    assert rows[0]["energy_eV_per_atom"] == "-7.123456789"
    assert rows[1]["energy_rel_eV_per_atom"] == "0.002345689"
    if route == "DFT":
        assert rows[1]["stop_reason"] == "max_geometry_cycles"
    elif route == "PXRD":
        assert rows[1]["stopped_due_to_max_steps"] == "True"
    else:
        assert "stopped_due_to_max_steps" not in rows[0]


def test_run_uses_standard_mode_folder_and_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures analysis uses the common mode-specific output."""
    analyzer = AnalyzeStacking()
    seen_folders: list[str] = []

    def fake_collect(folder: Path) -> list[str]:
        seen_folders.append(folder.name)
        return [str(tmp_path / "mock-dft.cif")]

    monkeypatch.setattr(analyzer, "_collect_cifs", fake_collect)
    monkeypatch.setattr(
        analyzer,
        "_compute_metrics",
        lambda *_args, **_kwargs: {"ILD": 1.0, "ILS": 2.0},
    )
    monkeypatch.setattr(analyzer, "_load_energy_map", lambda **_kwargs: {})

    out_dir = tmp_path / "analysis"
    monkeypatch.setattr(
        "coflandscaper._internal.analyze._in_notebook", lambda: True
    )
    result = analyzer.run(
        cof_name="cof-a",
        mode="serr",
        input_base=tmp_path / "in",
        output_base=out_dir,
        print_values=False,
    )

    assert seen_folders == ["serr"]
    assert result._repr_html_().count("<td>—</td>") == 2
    assert "Converged" not in result._repr_html_()
    assert "eV/atom" not in result._repr_html_()
    assert (out_dir / "final_structures.csv").exists()


def test_run_merges_with_existing_final_structures_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures single-mode reruns update only their rows and preserve others."""
    analyzer = AnalyzeStacking()

    def fake_collect(folder: Path) -> list[str]:
        if folder.name == "serr":
            return [str(tmp_path / "serr_new.cif")]
        return [str(tmp_path / "incl_keep.cif")]

    def fake_metrics(input_file: str) -> dict[str, float]:
        if input_file.endswith("serr_new.cif"):
            return {"ILD": 3.3, "ILS": 0.7}
        return {"ILD": 4.4, "ILS": 1.1}

    monkeypatch.setattr(analyzer, "_collect_cifs", fake_collect)
    monkeypatch.setattr(analyzer, "_compute_metrics", fake_metrics)
    monkeypatch.setattr(
        analyzer,
        "_load_energy_map",
        lambda **_kwargs: {
            ("incl", "incl_keep"): _energy(-9, 3),
            ("serr", "serr_new"): _energy(-12, 0),
        },
    )

    out_dir = tmp_path / "analysis"
    out_dir.mkdir(parents=True)
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    provenance = '{"route":"ASE","calculator":"EMT","settings":{}}'
    (input_dir / "optimization_provenance.json").write_text(provenance)
    (out_dir / "analysis_provenance.json").write_text(provenance)
    output_csv = out_dir / "final_structures.csv"
    output_csv.write_text(
        "Stacking,filename,ILD,ILS,n_atoms,energy_eV,energy_eV_per_atom,energy_rel_eV_per_atom,layers\n"
        "serr,serr_old.cif,1.0,2.0,1,-10.0,-10.0,0.0,2\n"
        "incl,incl_keep.cif,5.0,6.0,1,-9.0,-9.0,1.0,1\n",
        encoding="utf-8",
    )

    result = analyzer.analyze(
        cof_name="cof-a",
        mode="serr",
        input_base=tmp_path / "in",
        output_base=out_dir,
        print_values=False,
    )
    assert result["filename"].tolist() == ["serr_new.cif"]

    with output_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_key = {(row["Stacking"], row["filename"]): row for row in rows}

    assert ("incl", "incl_keep.cif") in by_key
    assert ("serr", "serr_new.cif") in by_key
    assert ("serr", "serr_old.cif") not in by_key
    assert by_key[("incl", "incl_keep.cif")]["ILD"] == "5.0"
    assert (
        float(by_key[("incl", "incl_keep.cif")]["energy_rel_eV_per_atom"]) == 3
    )
    before = output_csv.read_bytes()
    stamp = input_dir / "optimization_provenance.json"
    stamp.write_text(
        '{"route":"CRYSTAL23","calculator":"CRYSTAL23","settings":{"post_block":"PBE"}}'
    )
    with pytest.raises(ValueError, match="Incompatible calculator provenance"):
        analyzer.analyze(
            "cof-a", "serr", input_base=input_dir, output_base=out_dir
        )
    assert output_csv.read_bytes() == before
    stamp.write_text(provenance)
    legacy = b"Stacking,filename,ILD,ILS,energy_eV_per_layer,layers\nincl,a.cif,3,1,-9,1\n"
    output_csv.write_bytes(legacy)
    with pytest.raises(ValueError, match="Incompatible energy"):
        analyzer.analyze(
            "cof-a", mode="both", input_base=input_dir, output_base=out_dir
        )
    assert output_csv.read_bytes() == legacy


@pytest.mark.unit
def test_analyze_stage_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standard analysis uses stages 4 and 5."""
    analyzer = AnalyzeStacking()
    seen: dict[str, Path] = {}

    def fake_collect(folder: Path) -> list[str]:
        seen["input"] = folder.parent
        return [str(tmp_path / "sample.cif")]

    monkeypatch.setattr(analyzer, "_collect_cifs", fake_collect)
    monkeypatch.setattr(
        analyzer, "_compute_metrics", lambda *_args: {"ILD": 1.0, "ILS": 2.0}
    )
    monkeypatch.setattr(analyzer, "_load_energy_map", lambda **_kwargs: {})
    monkeypatch.chdir(tmp_path)
    analyzer.run("cof-a", mode="serr", print_values=False)
    assert seen["input"] == Path("cof-a") / "4_cof-a_optimization"
    assert (
        tmp_path / "cof-a" / "5_cof-a_analysis" / "final_structures.csv"
    ).exists()


@pytest.mark.unit
def test_analyze_explicit_paths_override_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures explicit analysis paths take precedence over source defaults."""
    analyzer = AnalyzeStacking()
    seen: list[Path] = []

    def fake_collect(folder: Path) -> list[str]:
        seen.append(folder)
        return [str(tmp_path / "a.cif")]

    monkeypatch.setattr(
        analyzer,
        "_collect_cifs",
        fake_collect,
    )
    monkeypatch.setattr(
        analyzer, "_compute_metrics", lambda *_args: {"ILD": 1.0, "ILS": 2.0}
    )
    monkeypatch.setattr(analyzer, "_load_energy_map", lambda **_kwargs: {})
    analyzer.run(
        "cof-a",
        mode="serr",
        input_base=tmp_path / "input",
        output_base=tmp_path / "output",
        print_values=False,
    )
    assert seen == [tmp_path / "input" / "serr"]
    assert (tmp_path / "output" / "final_structures.csv").exists()


@pytest.mark.unit
def test_visualize_cof_stage_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures visualization selects the stage-4 input base without rendering."""
    visualizer = VisualizeCOF()
    seen: list[Path] = []

    def fake_collect(_self: AnalyzeStacking, folder: Path) -> list[str]:
        seen.append(folder)
        return []

    monkeypatch.setattr(
        AnalyzeStacking,
        "_collect_cifs",
        fake_collect,
    )
    visualizer.visualize_cof("cof-a", mode="serr")
    assert seen == [Path("cof-a") / "4_cof-a_optimization" / "serr"]


def test_flat_dft_cif_and_named_single_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = Path("dftrun")
    nested = folder / "sample/sample.cif"
    nested.parent.mkdir(parents=True)
    nested.touch()
    flat = folder / "sample.cif"
    flat.touch()
    assert AnalyzeStacking()._collect_cifs(folder) == [str(flat)]
    viz = VisualizeCOF()
    named = Path("sample/1_sample_single_layer")
    named.mkdir(parents=True)
    with pytest.raises(
        FileNotFoundError,
        match=r"No \.cif files found in: sample/1_sample_single_layer",
    ):
        viz.visualize_single_layer(cof_name="sample")
