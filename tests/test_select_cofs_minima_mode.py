from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest

import coflandscaper as cl


@pytest.mark.unit
def test_global_minima_returns_lowest_energy_pair(tmp_path: Path) -> None:
    csv_path = tmp_path / "cof-1_sp_energies_serr.csv"
    pd.DataFrame(
        [
            {"z": 3.0, "L": 0.0, "energy_eV": -70443.344493},
            {"z": 3.4, "L": 2.0, "energy_eV": -70446.719266},
            {"z": 3.0, "L": 1.0, "energy_eV": -70444.846268},
        ]
    ).assign(
        n_atoms=1,
        energy_eV_per_atom=lambda x: x.energy_eV,
        energy_rel_eV_per_atom=lambda x: x.energy_eV - x.energy_eV.min(),
    ).to_csv(csv_path, index=False)

    selections = cl.SelectCofs()._global_minima_from_csv(csv_path)

    assert selections == [(3.4, 2.0)]


@pytest.mark.unit
def test_copy_selected_cifs_copies_matching_cif_for_selected_pair(
    tmp_path: Path,
) -> None:
    input_folder = tmp_path / "input"
    output_folder = tmp_path / "output"
    input_folder.mkdir()

    (input_folder / "dummy_z030_L000_serr.cif").write_text(
        "data_030_000\n",
        encoding="utf-8",
    )
    (input_folder / "dummy_z034_L020_serr.cif").write_text(
        "data_034_020\n",
        encoding="utf-8",
    )
    (input_folder / "dummy_z040_L040_serr.cif").write_text(
        "data_040_040\n",
        encoding="utf-8",
    )

    cl.SelectCofs()._copy_selected_cifs(
        input_folder=str(input_folder),
        output_folder=str(output_folder),
        selections=[(3.4, 2.0)],
    )

    copied_files = sorted(path.name for path in output_folder.glob("*.cif"))

    assert copied_files == ["dummy_z034_L020_serr.cif"]


@pytest.mark.unit
def test_copy_selected_cifs_raises_when_selected_pair_has_no_matching_cif(
    tmp_path: Path,
) -> None:
    input_folder = tmp_path / "input"
    output_folder = tmp_path / "output"
    input_folder.mkdir()

    (input_folder / "dummy_z030_L000_serr.cif").write_text(
        "data_030_000\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="No matching CIFs found"):
        cl.SelectCofs()._copy_selected_cifs(
            input_folder=str(input_folder),
            output_folder=str(output_folder),
            selections=[(3.4, 2.0)],
        )


@pytest.mark.unit
def test_run_global_autoselect_copies_global_minimum_cif(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    cof_name = "cof-1"
    csv_dir = tmp_path / cof_name / f"3_{cof_name}_landscape"
    csv_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"z": 3.0, "L": 0.0, "energy_eV": -70443.344493},
            {"z": 3.4, "L": 2.0, "energy_eV": -70446.719266},
            {"z": 4.0, "L": 4.0, "energy_eV": -70445.000000},
        ]
    ).assign(
        n_atoms=1,
        energy_eV_per_atom=lambda x: x.energy_eV,
        energy_rel_eV_per_atom=lambda x: x.energy_eV - x.energy_eV.min(),
    ).to_csv(csv_dir / f"{cof_name}_sp_energies_serr.csv", index=False)

    input_folder = tmp_path / cof_name / f"2_{cof_name}_matrix" / "serr"
    input_folder.mkdir(parents=True)
    (input_folder / "dummy_z030_L000_serr.cif").write_text(
        "data_030_000\n",
        encoding="utf-8",
    )
    (input_folder / "dummy_z034_L020_serr.cif").write_text(
        "data_034_020\n",
        encoding="utf-8",
    )
    (input_folder / "dummy_z040_L040_serr.cif").write_text(
        "data_040_040\n",
        encoding="utf-8",
    )
    output_folder = tmp_path / "selected"

    cl.SelectCofs().run(
        cof_name=cof_name,
        mode="serr",
        include_autoselect=True,
        autoselect_minima="global",
        input_folder=str(input_folder),
        output_folder=str(output_folder),
    )

    copied_files = sorted(path.name for path in output_folder.glob("*.cif"))

    assert copied_files == ["dummy_z034_L020_serr.cif"]


@pytest.mark.unit
def test_run_manual_selection_works_without_autoselect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    cof_name = "cof-1"
    input_folder = tmp_path / cof_name / f"2_{cof_name}_matrix" / "serr"
    input_folder.mkdir(parents=True)
    (input_folder / "dummy_z034_L020_serr.cif").write_text(
        "data_034_020\n",
        encoding="utf-8",
    )
    output_folder = tmp_path / "selected"

    cl.SelectCofs().run(
        cof_name=cof_name,
        mode="serr",
        include_autoselect=False,
        selections_serr=[(3.4, 2.0)],
        input_folder=str(input_folder),
        output_folder=str(output_folder),
    )

    copied_files = sorted(path.name for path in output_folder.glob("*.cif"))

    assert copied_files == ["dummy_z034_L020_serr.cif"]


@pytest.mark.unit
def test_run_without_autoselect_or_manual_selections_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    cof_name = "cof-1"
    input_folder = tmp_path / cof_name / f"2_{cof_name}_matrix" / "serr"
    input_folder.mkdir(parents=True)

    with pytest.raises(ValueError, match="No selections provided"):
        cl.SelectCofs().run(
            cof_name=cof_name,
            mode="serr",
            include_autoselect=False,
            input_folder=str(input_folder),
            output_folder=str(tmp_path / "selected"),
        )


@pytest.mark.unit
def test_run_both_routes_serr_and_incl_selections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    calls: list[
        tuple[str, str, list[tuple[float, float]] | None, str | None]
    ] = []

    def fake_run(
        _self: cl.SelectCofs,
        input_folder: str,
        output_folder: str,
        selections: list[tuple[float, float]] | None = None,
        mode_label: str | None = None,
    ) -> None:
        calls.append((input_folder, output_folder, selections, mode_label))

    monkeypatch.setattr(cl.SelectCofs, "_copy_selected_cifs", fake_run)

    cl.SelectCofs().run(
        cof_name="cof-1",
        mode="both",
        include_autoselect=False,
        selections_serr=[(3.4, 2.0)],
        selections_incl=[(3.5, 1.0)],
        input_base=str(tmp_path / "input_base"),
        output_base=str(tmp_path / "output_base"),
    )

    assert len(calls) == 2

    serr_input, serr_output, serr_selections, serr_label = calls[0]
    assert set(serr_selections or []) == {(3.4, 2.0)}
    assert serr_label == "Serrated"
    assert serr_input.endswith("/serr")
    assert serr_output.endswith("/serr")

    incl_input, incl_output, incl_selections, incl_label = calls[1]
    assert set(incl_selections or []) == {(3.5, 1.0)}
    assert incl_label == "Inclined"
    assert incl_input.endswith("/incl")
    assert incl_output.endswith("/incl")


@pytest.mark.unit
def test_energy_source_and_stale_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    matrix = Path("custom-matrix")
    matrix.mkdir()
    root = Path("c/3_c_landscape")
    root.mkdir(parents=True)
    for z in (30, 34):
        (matrix / f"c_z{z}_L000_incl.cif").touch()
    ase = root / "c_sp_energies_incl.csv"
    dft = root / "c_sp_energies_incl_dft.csv"
    ase.write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3.0,0,-2,1,-2,0.0\n"
        "3.4,0,-1,1,-1,1.0\n"
    )
    dft.write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3.0,0,-1,1,-1,1.0\n"
        "3.4,0,-2,1,-2,0.0\n"
    )
    selector = cl.SelectCofs()

    def select(
        output: str, *, use_dft: bool = False, explicit: Path | None = None
    ) -> list[str]:
        selector.run(
            "c",
            "incl",
            input_folder=str(matrix),
            output_folder=output,
            dft=use_dft,
            energy_csv=explicit,
        )
        return [p.name for p in Path(output).glob("*.cif")]

    assert select("a") == ["c_z30_L000_incl.cif"]
    assert select("b", use_dft=True) == ["c_z34_L000_incl.cif"]
    assert select("b", explicit=dft) == ["c_z34_L000_incl.cif"]
    with pytest.raises(ValueError, match="stale CIFs"):
        select("a", explicit=dft)
    assert [p.name for p in Path("a").iterdir()] == ["c_z30_L000_incl.cif"]


def test_shared_validation_reports_invalid_and_duplicate_rows(
    tmp_path: Path,
) -> None:
    csv = tmp_path / "grid.csv"
    csv.write_text(
        "structure,z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "winner,3,0,-1,1,-1,0.0\n"
        "winner,3,0,-1,1,-1,0.0\n"
        "higher,3,1,4,1,4,5.0\n"
        "lost,4,0,NaN,1,NaN,nan\n"
        "badpos,4,1,inf,1,inf,inf\n"
        "badneg,5,0,-inf,1,-inf,-inf\n"
        "badcoord,inf,2,-100,1,-100,-99.0\n"
    )
    selector = cl.SelectCofs()
    for select in (
        selector._local_minima_from_csv,
        selector._global_minima_from_csv,
    ):
        with pytest.warns(
            UserWarning, match=r"Excluded|Deduplicated"
        ) as emitted:
            assert select(csv) == [(3.0, 0.0)]
        messages = [str(item.message) for item in emitted]
        assert any(
            all(s in message for s in ("lost", "badpos", "badneg", "badcoord"))
            for message in messages
        )
        assert any(
            "Deduplicated" in message and "(3.0, 0.0)" in message
            for message in messages
        )


@pytest.mark.parametrize(
    "last",
    [
        "other,3,0,1,1,1,0",
        "same,3,0,1.0000000000000002,1,1.0000000000000002,2.220446049250313e-16",
    ],
)
def test_conflicting_samples_rejected_by_plot_and_selection(
    tmp_path: Path, last: str
) -> None:
    csv = tmp_path / "cof_sp_energies_incl.csv"
    csv.write_text(
        f"structure,z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\nsame,3,0,1,1,1,0\n{last}\n"
    )
    with pytest.raises(
        ValueError, match=r"Conflicting.*Check the underlying data"
    ):
        cl.Landscape().run(
            "cof",
            mode="incl",
            input_folder=str(tmp_path),
            output_folder=str(tmp_path),
        )
    with pytest.raises(ValueError, match="Conflicting"):
        cl.SelectCofs()._local_minima_from_csv(csv)
    with pytest.raises(ValueError, match="Conflicting"):
        cl.SelectCofs()._global_minima_from_csv(csv)


@pytest.mark.parametrize(
    "source",
    [
        "",
        ("z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"),
        (
            "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
            "3,0,-inf,1,-inf,-inf\n"
            "3,1,NaN,1,NaN,nan\n"
        ),
    ],
)
def test_empty_or_entirely_invalid_grid(tmp_path: Path, source: str) -> None:
    csv = tmp_path / "grid.csv"
    csv.write_text(source)
    notice = (
        pytest.warns(UserWarning, match="Excluded non-finite")
        if "-inf" in source
        else nullcontext()
    )
    with notice, pytest.raises(ValueError, match="No valid energies"):
        cl.SelectCofs()._global_minima_from_csv(csv)


def test_strict_neighbours_plateau_and_missing_axis(tmp_path: Path) -> None:
    csv = tmp_path / "grid.csv"
    csv.write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3,0,0,1,0,0.0\n"
        "3,1,0,1,0,0.0\n"
        "3,1.1,4,1,4,4.0\n"
        "4,0,3,1,3,3.0\n"
        "4,1,2,1,2,2.0\n"
        "4,1.1,3,1,3,3.0\n"
        "5,0,4,1,4,4.0\n"
        "5,1,3,1,3,3.0\n"
        "5,1.1,1,1,1,1.0\n"
    )
    selector = cl.SelectCofs()
    assert selector._global_minima_from_csv(csv) == [(3, 0)]
    # Middle point is defeated by a diagonal; adjacent equal globals are not strict.
    assert selector._local_minima_from_csv(csv) == [(5, 1.1)]
    csv.write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3,0,1,1,1,0.0\n"
        "3,1,NaN,1,NaN,nan\n"
        "3,1.1,2,1,2,1.0\n"
    )
    with pytest.warns(UserWarning, match="Excluded non-finite"):
        assert (
            selector._local_minima_from_csv(csv) == []
        )  # Isolated valid points.
