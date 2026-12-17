import importlib
import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.cell import Cell
from ase.constraints import FixCartesian
from ase.io import read, write

import coflandscaper as cl

calc_mod = importlib.import_module(cl.GeometryOpt.__module__)
SinglePoint = cl.SinglePoint
GeometryOpt = cl.GeometryOpt


class _DummyAtoms:
    def __init__(self, energy: float = 0.0) -> None:
        self.arrays: dict = {}
        self._energy = energy
        self.calc = None
        self.written_to: str | None = None

    def get_potential_energy(self) -> float:
        return self._energy

    def write(self, output_path: str) -> None:
        self.written_to = output_path


@pytest.mark.unit
@pytest.mark.parametrize("options", [{}, {"output_csv_dir": "results"}])
def test_single_point_run_routes_both_modes(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, str],
    tmp_path: Path,
) -> None:
    """This test ensures the public SinglePoint.run API preserves mode routing."""
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str | None]] = []
    backend = EMT()
    monkeypatch.setattr(calc_mod, "_default_mace", lambda: backend)

    def fake_run_folder(
        _self: SinglePoint,
        input_folder: str,
        output_csv_dir: str | None = None,
        **_kwargs: str,
    ) -> None:
        assert _self.calc is backend
        calls.append((input_folder, output_csv_dir))

    monkeypatch.setattr(SinglePoint, "_run_folder", fake_run_folder)
    SinglePoint().run("cof-a", **options)

    assert calls == [
        ("cof-a/2_cof-a_matrix/serr", options.get("output_csv_dir")),
        ("cof-a/2_cof-a_matrix/incl", options.get("output_csv_dir")),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("configured_fmax", "override_fmax", "expected_preopt"),
    [(None, None, 0.03), (0.01, None, 0.01), (0.02, 0.04, 0.04)],
)
def test_optimize_cof_respects_max_steps_and_warns_when_not_converged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_fmax: float | None,
    override_fmax: float | None,
    expected_preopt: float,
) -> None:
    """Forward the selected limits to ASE and report them on nonconvergence."""
    input_cif = tmp_path / "a.cif"
    output_cif = tmp_path / "a_opt.cif"
    input_cif.write_text("data_dummy\n", encoding="utf-8")

    dummy_atoms = _DummyAtoms()

    class _DummyLBFGS:
        last_fmax: float | None = None
        last_steps: int | None = None

        def __init__(self, _ucf) -> None:
            pass

        def run(self, fmax: float, steps: int) -> bool:
            _DummyLBFGS.last_fmax = fmax
            _DummyLBFGS.last_steps = steps
            return False

    monkeypatch.setattr(
        calc_mod, "read_sites", lambda _p, **_kwargs: dummy_atoms
    )
    monkeypatch.setattr(calc_mod, "FrechetCellFilter", lambda atoms: atoms)
    monkeypatch.setattr(calc_mod, "LBFGS", _DummyLBFGS)

    opt = GeometryOpt(fmax=configured_fmax, max_steps=500, calculator=EMT())

    with pytest.raises(RuntimeError) as failure:
        opt.run_preopt(
            "cof",
            input_path=str(input_cif),
            output_path=str(output_cif),
            fix_z=False,
            fmax=override_fmax,
        )
    message = str(failure.value)
    assert (
        "Single-layer preoptimisation of cof did not converge within 500 steps"
        in message
    )
    assert _DummyLBFGS.last_fmax == expected_preopt
    assert _DummyLBFGS.last_steps == 500
    assert f"fmax={expected_preopt:g} eV/Å" in message
    assert "unconverged intermediate" in message
    assert str(output_cif) in message
    assert dummy_atoms.written_to == str(output_cif)
    assert "strict" not in inspect.signature(opt.run_preopt).parameters

    dummy_atoms.written_to = None
    with pytest.warns(UserWarning, match="did not converge within 500 steps"):
        converged = opt.optimize_cof(str(input_cif), str(output_cif))

    assert converged is False
    assert _DummyLBFGS.last_fmax == (
        0.01 if configured_fmax is None else configured_fmax
    )
    assert _DummyLBFGS.last_steps == 500
    assert dummy_atoms.written_to == str(output_cif)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "head", "cutoff"),
    [
        ({}, "spice_wB97M", None),
        ({"head": "omol"}, "omol", None),
        ({"head": "omat_pbe"}, "omat_pbe", 21.167088422553647),
        ({"head": "matpes_r2scan"}, "matpes_r2scan", 40.0),
        (
            {"head": "omat_pbe", "dispersion": False, "dispersion_cutoff": 9},
            "omat_pbe",
            9,
        ),
    ],
)
def test_default_factory_preserves_head_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict,
    head: str,
    cutoff: float | None,
) -> None:
    captured: dict[str, object] = {}

    def fake_mace_mp(**kwargs):
        captured.update(kwargs)
        return EMT()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mace.calculators.mace_mp", fake_mace_mp)
    sp = cl.SinglePoint(calculator_kwargs=options)
    settings = calc_mod._ase_provenance(sp.calc, options)["settings"]
    assert isinstance(settings, dict)
    assert settings["mace"] == captured
    assert captured["model"] == "mh-1"
    assert captured["default_dtype"] == "float64"
    assert captured["device"] == "cpu"
    assert captured["head"] == head
    assert captured["dispersion"] is options.get(
        "dispersion", cutoff is not None
    )
    assert captured.get("dispersion_cutoff") == cutoff
    if cutoff is not None:
        assert captured["dispersion_xc"] == (
            "pbe" if head == "omat_pbe" else "r2scan"
        )


@pytest.mark.unit
def test_geometry_opt_energy_csv_replaces_only_processed_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_base = tmp_path / "cof-1" / "4_cof-1_optimization"
    incl_folder = output_base / "incl"
    serr_folder = output_base / "serr"
    incl_folder.mkdir(parents=True)
    serr_folder.mkdir(parents=True)

    from coflandscaper._internal.site_identity import SITE_ID, write_sites

    atoms = Atoms(
        "Cu2", cell=[6, 6, 8], positions=[[0, 0, 0], [0, 0, 4]], pbc=True
    )
    atoms.new_array(SITE_ID, np.array(["CuCL0L0P1N2", "CuCL0L1P1N2"]))
    for folder in (incl_folder, serr_folder):
        write_sites(folder / f"cof-1_a_{folder.name}.cif", atoms)

    existing = pd.DataFrame(
        [
            {
                "structure": "cof-1_old_serr",
                "stacking_mode": "serr",
                "n_atoms": 2,
                "energy_eV": -20.0,
                "energy_eV_per_atom": -10.0,
                "energy_rel_eV_per_atom": 0.0,
                "stopped_due_to_max_steps": False,
            },
            {
                "structure": "cof-1_old_incl",
                "stacking_mode": "incl",
                "n_atoms": 2,
                "energy_eV": -18.0,
                "energy_eV_per_atom": -9.0,
                "energy_rel_eV_per_atom": 1.0,
                "stopped_due_to_max_steps": False,
            },
        ]
    )
    csv_path = output_base / "cof-1_opt_energies.csv"
    existing.to_csv(csv_path, index=False)

    monkeypatch.setattr(Atoms, "get_potential_energy", lambda _self: -20.0)

    opt = object.__new__(GeometryOpt)
    opt.calc = EMT()

    out_csv = opt._write_optimized_energy_csv(
        cof_name="cof-1",
        mode_output_folders={"incl": incl_folder, "serr": serr_folder},
        output_base_path=output_base,
        convergence_map={
            ("incl", "cof-1_a_incl"): False,
            ("serr", "cof-1_a_serr"): True,
        },
    )

    assert out_csv == csv_path
    written = pd.read_csv(csv_path)

    keys = set(
        zip(written["stacking_mode"], written["structure"], strict=False)
    )
    assert ("incl", "cof-1_a_incl") in keys
    assert ("serr", "cof-1_a_serr") in keys
    assert ("incl", "cof-1_old_incl") not in keys
    assert ("serr", "cof-1_old_serr") not in keys

    serr_row = written[
        (written["stacking_mode"] == "serr")
        & (written["structure"] == "cof-1_a_serr")
    ].iloc[0]
    incl_row = written[
        (written["stacking_mode"] == "incl")
        & (written["structure"] == "cof-1_a_incl")
    ].iloc[0]

    assert written.n_atoms.tolist() == [2, 2]
    assert written.energy_eV.tolist() == [-20.0, -20.0]
    assert float(serr_row["energy_eV_per_atom"]) == -10.0
    assert float(incl_row["energy_eV_per_atom"]) == -10.0
    assert bool(incl_row["stopped_due_to_max_steps"])
    assert not bool(serr_row["stopped_due_to_max_steps"])

    monkeypatch.setattr(Atoms, "get_potential_energy", lambda _self: -16.0)
    opt._write_optimized_energy_csv(
        "cof-1", {"incl": incl_folder}, output_base
    )
    partial = pd.read_csv(csv_path).set_index("stacking_mode")
    assert partial.loc["incl", "energy_eV_per_atom"] == -8.0
    assert partial.loc["incl", "energy_rel_eV_per_atom"] == 2.0
    assert partial.loc["serr", "energy_eV_per_atom"] == -10.0
    before = csv_path.read_bytes()
    write(incl_folder / "cof-1_a_incl.cif", atoms)
    with pytest.raises(ValueError, match="identity"):
        opt._write_optimized_energy_csv(
            "cof-1", {"incl": incl_folder}, output_base
        )
    assert csv_path.read_bytes() == before


@pytest.mark.unit
def test_run_preopt_uses_default_paths_and_restores_fix_z(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, str | bool] = {}

    def fake_optimize(
        self, input_path: str, output_path: str, **kwargs
    ) -> bool:
        assert kwargs["preopt_name"] == "COF-1"
        seen["input_path"] = input_path
        seen["output_path"] = output_path
        seen["fix_z_during_call"] = self._fix_z
        return True

    opt = GeometryOpt(fix_z=False, calculator=EMT())
    monkeypatch.setattr(
        opt, "_optimize_cof", fake_optimize.__get__(opt, GeometryOpt)
    )

    monkeypatch.chdir(tmp_path)

    converged = opt.run_preopt("COF-1")

    assert converged is True
    assert seen["input_path"] == "COF-1/1_COF-1_single_layer/COF-1_unopt.cif"
    assert seen["output_path"] == "COF-1/1_COF-1_single_layer/COF-1_preopt.cif"
    assert seen["fix_z_during_call"] is True
    assert opt._fix_z is False


@pytest.mark.unit
def test_run_preopt_can_disable_fix_z_for_single_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, bool] = {}

    def fake_optimize(
        self, _input_path: str, _output_path: str, **kwargs
    ) -> bool:
        assert kwargs["preopt_name"] == "COF-1"
        seen["fix_z_during_call"] = self._fix_z
        return True

    opt = GeometryOpt(fix_z=True, calculator=EMT())
    monkeypatch.setattr(
        opt, "_optimize_cof", fake_optimize.__get__(opt, GeometryOpt)
    )

    monkeypatch.chdir(tmp_path)

    converged = opt.run_preopt("COF-1", fix_z=False)

    assert converged is True
    assert seen["fix_z_during_call"] is False
    assert opt._fix_z is True


@pytest.mark.unit
@pytest.mark.parametrize("notebook", [False, True])
def test_optimisation_preserves_cif_reader_warnings(
    tmp_path: Path, monkeypatch, notebook
) -> None:
    """A CIF format warning remains visible during and after an optimisation."""
    monkeypatch.setattr(cl.utilities, "_in_notebook", lambda: notebook)
    source = tmp_path / "copper.cif"
    write(source, bulk("Cu", "fcc", a=3.6, cubic=True))
    source.write_text("#\\#CIF_2.0\n" + source.read_text())
    opt = GeometryOpt(calculator=EMT(), max_steps=1, fmax=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        opt.optimize_cof(str(source), str(tmp_path / "optimised.cif"))
        read(source)
    assert sum("CIF v2.0 file format" in str(w.message) for w in caught) == 2


@pytest.mark.unit
def test_optimize_cof_uses_full_cell_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures normal optimization uses a full cell filter."""
    seen: dict[str, bool] = {}
    atoms = _DummyAtoms()

    class _DummyOptimizer:
        def __init__(self, _filter: object) -> None:
            pass

        def run(self, **_kwargs: object) -> bool:
            return True

    def fake_filter(_atoms: object) -> object:
        seen["filter_called"] = True
        return object()

    monkeypatch.setattr(calc_mod, "read_sites", lambda _path, **_kwargs: atoms)
    monkeypatch.setattr(calc_mod, "FrechetCellFilter", fake_filter)
    monkeypatch.setattr(calc_mod, "LBFGS", _DummyOptimizer)
    opt = GeometryOpt(fix_z=False, calculator=EMT())
    opt.optimize_cof(str(tmp_path / "in.cif"), str(tmp_path / "out.cif"))
    assert seen["filter_called"]


@pytest.mark.unit
def test_run_fixed_uses_atoms_directly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures run_fixed sends the unfiltered atoms to LBFGS."""
    atoms = _DummyAtoms()
    seen: dict[str, object] = {}

    class _DummyOptimizer:
        def __init__(self, target: object) -> None:
            seen["target"] = target

        def run(self, **_kwargs: object) -> bool:
            return True

    def fail_filter(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("fixed mode must not create a cell filter")

    monkeypatch.setattr(calc_mod, "read_sites", lambda _path, **_kwargs: atoms)
    monkeypatch.setattr(calc_mod, "FrechetCellFilter", fail_filter)
    monkeypatch.setattr(calc_mod, "LBFGS", _DummyOptimizer)
    opt = GeometryOpt(fix_z=False, calculator=EMT())
    assert opt._optimize_cof(
        str(tmp_path / "a.cif"), str(tmp_path / "b.cif"), fixed_cell=True
    )
    assert seen["target"] is atoms


@pytest.mark.unit
def test_geometry_opt_run_routes_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures the renamed GeometryOpt.run preserves normal routing."""
    monkeypatch.chdir(tmp_path)
    opt = GeometryOpt(calculator=EMT())
    calls: list[tuple[str, str]] = []

    def record_process(
        input_folder: str,
        output_folder: str,
        *,
        target_layers: int,
        provenance: dict[str, object],
    ) -> dict[str, bool]:
        assert target_layers == 2
        assert provenance["route"] == "ASE"
        calls.append((input_folder, output_folder))
        return {"candidate": Path(input_folder).name == "incl"}

    monkeypatch.setattr(opt, "_process_cifs", record_process)
    assert opt.run(cof_name="cof-a", save_opt_energies_csv=False) is None  # type: ignore[func-returns-value]

    assert calls == [
        (
            "cof-a/3_cof-a_landscape/selection/serr",
            "cof-a/4_cof-a_optimization/serr",
        ),
        (
            "cof-a/3_cof-a_landscape/selection/incl",
            "cof-a/4_cof-a_optimization/incl",
        ),
    ]


@pytest.mark.unit
def test_fixed_batch_energy_provenance_and_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coflandscaper._internal.site_identity import (
        SITE_ID,
        read_sites,
        write_sites,
    )

    monkeypatch.chdir(tmp_path)
    folder = Path("corrected")
    folder.mkdir()
    for name, height in [("001", 6), ("odd name_angle", 8)]:
        atoms = Atoms(
            "Cu2",
            cell=[6, 6, height],
            positions=[[0, 0, 0], [0, 0, height / 2]],
            pbc=True,
        )
        atoms.new_array(SITE_ID, np.array(["CuCL0L0P1N2", "CuCL0L1P1N2"]))
        write_sites(folder / f"{name}.cif", atoms)
    calc = EMT()
    opt = GeometryOpt(calculator=calc, fmax=0.012, max_steps=2)
    seen = []

    def run(dyn, fmax, steps):
        assert dyn.atoms.calc is calc
        seen.append((fmax, steps))
        return len(seen) == 1

    monkeypatch.setattr(calc_mod.LBFGS, "run", run)
    with pytest.warns(UserWarning, match="did not converge"):
        assert opt.run_fixed() == {"001": True, "odd name_angle": False}
    assert seen == [(0.012, 2)] * 2
    stamp = json.loads(Path("optimization_provenance.json").read_text())
    assert stamp["route"] == "ASE"
    assert stamp["calculator"].endswith(".EMT")
    assert stamp["fixed_cell"] is True
    assert stamp["optimization"] == {
        "max_steps": 2,
        "fix_z": False,
        "fmax": 0.012,
    }
    table = pd.read_csv("energies.csv", dtype={"structure": str})
    assert list(table) == [
        "structure",
        "n_atoms",
        "energy_eV",
        "energy_eV_per_atom",
        "energy_rel_eV_per_atom",
        "stopped_due_to_max_steps",
    ]
    assert table.structure.tolist() == ["001", "odd name_angle"]
    assert table.stopped_due_to_max_steps.tolist() == [False, True]
    assert table.n_atoms.tolist() == [2, 2]
    per_atom = table.energy_eV / 2
    np.testing.assert_allclose(table.energy_eV_per_atom, per_atom)
    np.testing.assert_allclose(
        table.energy_rel_eV_per_atom, per_atom - per_atom.min()
    )
    for row in table.itertuples():
        name = f"{row.structure}.cif"
        original = read_sites(folder / name, required=True)
        result = read_sites(Path("optimized") / name, required=True)
        np.testing.assert_allclose(result.cell, original.cell)
        np.testing.assert_array_equal(
            result.arrays[SITE_ID], original.arrays[SITE_ID]
        )
        result.calc = calc
        assert result.get_potential_energy() == pytest.approx(row.energy_eV)
    summary = cl.AnalyzeStacking().analyze_folder("optimized")
    assert summary.filename.tolist() == ["001.cif", "odd name_angle.cif"]
    assert summary.layers.tolist() == [2, 2]
    assert summary.stopped_due_to_max_steps.tolist() == [False, True]
    saved = pd.read_csv("analysis/final_structures.csv")
    assert saved.stopped_due_to_max_steps.tolist() == [False, True]
    np.testing.assert_allclose(saved.energy_eV, table.energy_eV)
    with pytest.raises(
        ValueError, match="Fixed-cell energies belong to optimized"
    ):
        cl.AnalyzeStacking().analyze_folder("corrected")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="provenance"):
        GeometryOpt(calculator=EMT(), fmax=0.02).run_fixed()
    with pytest.raises(FileExistsError, match="Existing"):
        opt.run_fixed()
    assert {
        p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    } == before


@pytest.mark.unit
def test_fixed_selection_requires_identified_inputs(tmp_path: Path) -> None:
    from coflandscaper._internal.site_identity import SITE_ID, write_sites

    folder = tmp_path / "batch"
    folder.mkdir()
    opt = GeometryOpt(calculator=EMT())
    with pytest.raises(FileNotFoundError, match="No CIF"):
        opt.run_fixed(folder)
    with pytest.raises(FileNotFoundError, match="Source CIF"):
        opt.run_fixed(folder, source_cif="missing.cif")
    atoms = Atoms("Cu", cell=[6, 6, 8], pbc=True)
    write_sites(folder / "b.cif", atoms)
    atoms.new_array(SITE_ID, np.array(["CuCL0L0P1N1"]))
    write_sites(folder / "a.cif", atoms)
    with pytest.raises(ValueError, match="identit"):
        opt.run_fixed(folder)
    assert not (tmp_path / "optimization_provenance.json").exists()
    out = tmp_path / "custom" / "geometries"
    assert opt.run_fixed(folder, out, source_cif="a.cif") == {"a": True}
    assert [p.name for p in out.iterdir()] == ["a.cif"]
    assert (out.parent / "energies.csv").is_file()


@pytest.fixture
def preopt_atoms() -> Atoms:
    """Provide an asymmetric periodic cell for geometry and force checks."""
    return Atoms(
        "Cu3",
        scaled_positions=[[0.1, 0.2, 0.4], [0.5, 0.5, 0.4], [0.2, 0.8, 0.42]],
        cell=Cell.fromcellpar([4.5, 5.2, 16, 92, 94, 116]),
        pbc=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("topo", "gamma"),
    [("hcb", 120), ("hcb_ab", 120), ("kgm", 120), ("sql", 90), ("sql_ab", 90)],
)
def test_prepare_preopt_cell_preserves_fractional_positions(
    preopt_atoms: Atoms, topo: str, gamma: float
) -> None:
    """Angle preparation changes neither atom identity nor fractional placement."""
    original = preopt_atoms.copy()
    calc_mod._prepare_preopt_cell(preopt_atoms, topo)
    assert preopt_atoms.cell.lengths() == pytest.approx(
        [*original.cell.lengths()[:2], 15]
    )
    assert preopt_atoms.cell.angles() == pytest.approx([90, 90, gamma])
    np.testing.assert_allclose(
        preopt_atoms.get_scaled_positions(), original.get_scaled_positions()
    )
    assert (
        preopt_atoms.get_chemical_symbols() == original.get_chemical_symbols()
    )
    assert np.array_equal(preopt_atoms.pbc, original.pbc)


@pytest.mark.unit
@pytest.mark.parametrize("topo", ["sql", "hcb"])
@pytest.mark.parametrize("fix_z", [False, True])
def test_fixed_angle_filter_forces_match_finite_differences(
    preopt_atoms: Atoms, topo: str, fix_z: bool
) -> None:
    """Check atomic and log-length derivatives at nonzero anisotropic strain."""
    calc_mod._prepare_preopt_cell(preopt_atoms, topo)
    if fix_z:
        preopt_atoms.set_constraint(
            FixCartesian(range(len(preopt_atoms)), mask=[False, False, True])
        )
    preopt_atoms.calc = EMT()
    cell_filter = calc_mod._FixedAngleCellFilter(preopt_atoms)
    positions = cell_filter.get_positions()
    positions[-1, :2] = [0.31, -0.22]
    positions[0, 0] += 0.13
    positions[1, 1] -= 0.07
    cell_filter.set_positions(positions)
    analytic = cell_filter.get_forces()
    if topo == "hcb":
        # Ensure this case distinguishes the oblique-cell derivative from sigma_ii.
        cartesian = (
            -preopt_atoms.get_volume()
            * preopt_atoms.get_stress(voigt=False).diagonal()[:2]
            / len(preopt_atoms)
        )
        assert not np.allclose(analytic[-1, :2], cartesian, atol=1e-3)
    numerical = np.zeros_like(analytic)
    step = 1e-6
    for index in range(positions.size):
        plus = positions.copy()
        minus = positions.copy()
        plus.flat[index] += step
        minus.flat[index] -= step
        cell_filter.set_positions(plus)
        energy_plus = cell_filter.get_potential_energy()
        cell_filter.set_positions(minus)
        energy_minus = cell_filter.get_potential_energy()
        numerical.flat[index] = -(energy_plus - energy_minus) / (2 * step)
        cell_filter.set_positions(positions)
    np.testing.assert_allclose(analytic, numerical, atol=2e-6, rtol=2e-5)


@pytest.mark.unit
def test_default_preopt_relaxes_angles_and_height(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preopt_atoms: Atoms
) -> None:
    """The cell remains free to shear and change height with fix_z on."""
    original = preopt_atoms.cell.copy()
    monkeypatch.setattr(
        calc_mod, "read_sites", lambda _path, **_kwargs: preopt_atoms
    )

    def apply_strain(optimizer, fmax: float, steps: int) -> bool:
        assert (fmax, steps) == (0.03, 2000)
        target = optimizer.atoms
        assert isinstance(target, calc_mod.FrechetCellFilter)
        assert np.allclose(target.atoms.cell, original)
        (constraint,) = target.atoms.constraints
        assert isinstance(constraint, FixCartesian)
        assert constraint.mask.tolist() == [False, False, True]
        positions = target.get_positions()
        positions[-3:] += target.exp_cell_factor * np.array(
            [[0, 0.05, 0], [0.05, 0, 0], [0, 0, 0.1]]
        )
        target.set_positions(positions)
        return True

    monkeypatch.setattr(calc_mod.LBFGS, "run", apply_strain)
    monkeypatch.chdir(tmp_path)
    assert GeometryOpt(calculator=EMT()).run_preopt("cof")
    assert preopt_atoms.cell.angles()[2] != pytest.approx(original.angles()[2])
    assert preopt_atoms.cell.lengths()[2] != pytest.approx(
        original.lengths()[2]
    )


@pytest.mark.unit
@pytest.mark.parametrize(("topo", "gamma"), [("sql", 90), ("hcb", 120)])
@pytest.mark.parametrize("fix_z", [False, True])
def test_topology_preopt_does_not_constrain_later_full_cell_optimization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preopt_atoms: Atoms,
    topo: str,
    gamma: float,
    fix_z: bool,
) -> None:
    """Exercise CIF routing, independent lengths, atomic z, and mode isolation."""
    monkeypatch.chdir(tmp_path)
    folder = Path("cof/1_cof_single_layer")
    folder.mkdir(parents=True)
    source = folder / "cof_unopt.cif"
    write(source, preopt_atoms)
    original_bytes = source.read_bytes()
    original_lengths = preopt_atoms.cell.lengths()[:2].copy()
    targets = []
    limits = []
    initial_z: np.ndarray | None = None

    class RecordingOptimizer:
        def __init__(self, target) -> None:
            self.target = target
            targets.append(target)

        def run(self, fmax: float, steps: int) -> bool:
            nonlocal initial_z
            limits.append((fmax, steps))
            positions = self.target.get_positions()
            if isinstance(self.target, calc_mod._FixedAngleCellFilter):
                initial_z = self.target.atoms.positions[:, 2].copy()
                positions[-1, :2] = [0.24, -0.17]
                positions[0, 2] += 0.2
            else:
                positions[-3:] += self.target.exp_cell_factor * np.array(
                    [[0.01, 0.05, 0], [0.05, -0.02, 0], [0, 0, 0.1]]
                )
            self.target.set_positions(positions)
            return True

    monkeypatch.setattr(calc_mod, "LBFGS", RecordingOptimizer)
    opt = GeometryOpt(fix_z=False, calculator=EMT())
    assert opt.run_preopt("cof", fix_z=fix_z, topo=topo)
    assert opt._fix_z is False
    prepared = read(folder / "cof_preopt.cif")
    assert isinstance(prepared, Atoms)
    assert prepared.cell.angles() == pytest.approx([90, 90, gamma])
    assert prepared.cell.lengths()[2] == pytest.approx(15)
    np.testing.assert_allclose(
        prepared.cell.lengths()[:2],
        original_lengths * np.exp(np.array([0.24, -0.17]) / len(preopt_atoms)),
    )
    assert initial_z is not None
    expected_z = initial_z.copy()
    if not fix_z:
        expected_z[0] += 0.2
    np.testing.assert_allclose(prepared.positions[:, 2], expected_z)
    assert source.read_bytes() == original_bytes

    output = tmp_path / "full_opt.cif"
    assert opt.optimize_cof(str(folder / "cof_preopt.cif"), str(output))
    assert isinstance(targets[1], calc_mod.FrechetCellFilter)
    assert limits == [(0.03, 2000), (0.01, 2000)]
    assert not targets[1].atoms.constraints
    relaxed = read(output)
    assert isinstance(relaxed, Atoms)
    assert relaxed.cell.lengths()[2] != pytest.approx(15)
    assert relaxed.cell.angles()[2] != pytest.approx(gamma)


@pytest.mark.unit
def test_preopt_failures_preserve_optimizer_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preopt_atoms: Atoms
) -> None:
    """Reject invalid requests and restore fix_z after an unsuccessful call."""
    monkeypatch.chdir(tmp_path)
    opt = GeometryOpt(fix_z=False, calculator=EMT())
    with pytest.raises(
        ValueError, match="Unsupported preoptimization topology"
    ):
        opt.run_preopt("cof", topo="dia")
    preopt_atoms.set_cell(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="nondegenerate cell"):
        calc_mod._prepare_preopt_cell(preopt_atoms, "hcb")

    def fail_read(_path: str, **_kwargs) -> None:
        raise RuntimeError("input read failed")

    monkeypatch.setattr(calc_mod, "read_sites", fail_read)
    with pytest.raises(RuntimeError, match="input read failed"):
        opt.run_preopt("cof", fix_z=True, topo="hcb")
    assert opt._fix_z is False
    with pytest.raises(ValueError, match="cannot be combined"):
        opt._optimize_cof(
            "in.cif", "out.cif", fixed_cell=True, preopt_topo="hcb"
        )


@pytest.mark.unit
def test_geometry_opt3d_defaults_without_model_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 3D wrapper retains MACE defaults and always enables z relaxation."""
    received = {}

    def fake_preset(**kwargs):
        received.update(kwargs)
        return EMT()

    monkeypatch.setattr(calc_mod, "_default_mace", fake_preset)
    opt = cl.GeometryOpt3D()
    assert isinstance(opt.calc, EMT)
    assert opt._fix_z is False
    assert opt._fmax == 0.01
    assert opt._max_steps == 2000
    assert received == {}


@pytest.mark.unit
def test_geometry_opt3d_relaxes_atoms_and_full_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default 3D routing uses full-cell optimization without z constraints."""
    monkeypatch.chdir(tmp_path)
    source = Path("cof-a/1_cof-a_framework/cof-a_unopt.cif")
    source.parent.mkdir(parents=True)
    source.write_text("data_dummy\n", encoding="utf-8")
    atoms = Atoms("C", positions=[[1, 2, 3]], cell=[10, 11, 12], pbc=True)
    seen: dict[str, object] = {}
    filter_target = object()
    module = importlib.import_module(cl.GeometryOpt.__module__)

    def fake_filter(target: Atoms) -> object:
        seen["filter_atoms"] = target
        assert target.constraints == []
        return filter_target

    class FakeOptimizer:
        def __init__(self, target: object) -> None:
            seen["optimizer_target"] = target

        def run(self, fmax: float, steps: int) -> bool:
            seen["fmax"] = fmax
            seen["steps"] = steps
            atoms.positions[:, 2] += 1
            atoms.set_cell([10, 11, 13])
            return True

    monkeypatch.setattr(module, "read_sites", lambda _path, **_kwargs: atoms)
    monkeypatch.setattr(module, "FrechetCellFilter", fake_filter)
    monkeypatch.setattr(module, "LBFGS", FakeOptimizer)
    converged = cl.GeometryOpt3D(fmax=0.02, max_steps=7, calculator=EMT()).run(
        "cof-a"
    )
    assert converged is True
    assert seen == {
        "filter_atoms": atoms,
        "optimizer_target": filter_target,
        "fmax": 0.02,
        "steps": 7,
    }
    output = Path("cof-a/2_cof-a_optimization/cof-a_opt.cif")
    written = read(output)
    assert isinstance(written, Atoms)
    assert written.cell.cellpar() == pytest.approx([10, 11, 13, 90, 90, 90])
    assert written.positions[0, 2] == pytest.approx(4.0)


@pytest.mark.unit
def test_geometry_opt3d_custom_routing_and_missing_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit routes preserve convergence and missing CIFs fail before optimization."""
    opt = cl.GeometryOpt3D(calculator=EMT())
    source = tmp_path / "source.cif"
    source.write_text("data_dummy\n", encoding="utf-8")
    output = tmp_path / "results"
    calls: list[tuple[str, str, bool]] = []

    def fake_optimize(input_path: str, output_path: str) -> bool:
        calls.append((input_path, output_path, opt._fix_z))
        return False

    monkeypatch.setattr(opt, "optimize_cof", fake_optimize)
    assert opt.run("cof-a", input_cif=source, output_folder=output) is False
    assert calls == [(str(source), str(output / "cof-a_opt.cif"), False)]
    with pytest.raises(FileNotFoundError, match=r"missing\.cif"):
        opt.run(
            "cof-a", input_cif=tmp_path / "missing.cif", output_folder=output
        )
    assert len(calls) == 1


@pytest.mark.parametrize("selector", [EMT, "emt", "ase.calculators.emt:EMT"])
def test_constructed_selector_matches_ase(selector) -> None:
    opts = {"asap_cutoff": True}
    sp = SinglePoint(calculator=selector, calculator_kwargs=opts)
    atoms = Atoms("Cu", cell=[3, 3, 3], pbc=True)
    reference = atoms.copy()
    reference.calc = EMT(**opts)
    assert sp.energy(atoms) == pytest.approx(reference.get_potential_energy())
    assert sp.calc is atoms.calc
    assert isinstance(sp.calc, EMT)
    assert sp.calc.parameters["asap_cutoff"] is True


def test_factory_and_instance_reused_for_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    calls = []
    backend = EMT()
    marker = object()

    def factory(**kwargs):
        calls.append(kwargs)
        return backend

    atoms = Atoms("Cu", cell=[3, 3, 3], pbc=True)
    for mode in ("serr", "incl"):
        folder = Path("cu/2_cu_matrix") / mode
        folder.mkdir(parents=True)
        write(
            folder / "cu_z30_L000.cif",
            atoms.repeat((1, 1, 2)) if mode == "serr" else atoms,
        )
    sp = SinglePoint(calculator=factory, calculator_kwargs={"custom": marker})
    sp.run("cu", mode="both")
    assert calls == [{"custom": marker}]
    energy = sp.energy(atoms)
    for csv in ("serr", "incl"):
        data = pd.read_csv(f"cu/3_cu_landscape/cu_sp_energies_{csv}.csv")
        count = 2 if csv == "serr" else 1
        assert data.n_atoms.iloc[0] == count
        assert data.energy_eV.iloc[0] == pytest.approx(energy * count)
        assert data.energy_eV_per_atom.iloc[0] == pytest.approx(energy)
        assert data.energy_rel_eV_per_atom.iloc[0] == 0
        assert list(data.columns) == [
            "structure",
            "z",
            "L",
            "n_atoms",
            "energy_eV",
            "energy_eV_per_atom",
            "energy_rel_eV_per_atom",
        ]
    assert not hasattr(GeometryOpt(calculator=backend), "single_point")
    with pytest.raises(ValueError, match="existing calculator"):
        SinglePoint(calculator=backend, calculator_kwargs={"bad": 1})


def test_energy_only_and_missing_stress(tmp_path: Path) -> None:
    from ase.calculators.calculator import PropertyNotImplementedError

    class EnergyOnly:
        def get_potential_energy(self, atoms):
            return 1.0 * len(atoms)

    atoms = Atoms("Cu", cell=[3, 3, 3], pbc=True)
    source = tmp_path / "cu.cif"
    write(source, atoms)
    assert cl.SinglePoint(calculator=EnergyOnly()).energy(atoms) == 1.0
    with pytest.raises(
        PropertyNotImplementedError, match=r"forces.*EnergyOnly"
    ):
        GeometryOpt(calculator=EnergyOnly()).optimize_cof(
            str(source), str(tmp_path / "opt.cif")
        )

    class NoStress(EMT):
        implemented_properties = ("energy", "forces")

    with pytest.raises(PropertyNotImplementedError, match=r"stress.*NoStress"):
        GeometryOpt(calculator=NoStress()).run_preopt(
            "cu",
            topo="sql",
            input_path=str(source),
            output_path=str(tmp_path / "opt.cif"),
        )


def test_json_settings_and_invalid_selections() -> None:
    options = cl.utilities.get_calculator_options(
        {"CALCULATOR": "emt", "CALCULATOR_KWARGS": {"asap_cutoff": True}}
    )
    calc = GeometryOpt(**options).calc
    assert isinstance(calc, EMT)
    assert calc.parameters["asap_cutoff"] is True
    assert cl.utilities.get_calculator_options({}) == {
        "calculator": None,
        "calculator_kwargs": {},
    }
    with pytest.raises(TypeError, match="JSON object"):
        cl.utilities.get_calculator_options({"CALCULATOR_KWARGS": "cpu"})
    with pytest.raises(ValueError, match="MACE_HEAD"):
        cl.utilities.get_calculator_options({"MACE_HEAD": "omol"})
    with pytest.raises(TypeError, match="factory must return"):
        SinglePoint(calculator="builtins:object")


def test_partial_sp_and_stale_optimisation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = Path("custom")
    folder.mkdir()
    write(
        folder / "c_z30_L000_incl.cif", Atoms("Cu", cell=[5, 5, 5], pbc=True)
    )
    sp = SinglePoint(calculator=EMT())
    sp.run("named", "incl", input_folder=str(folder))
    table = Path("named/3_named_landscape/named_sp_energies_incl.csv")
    original = table.read_bytes()
    (folder / "bad.cif").write_text("incomplete")
    with pytest.raises(RuntimeError, match="keeping existing"):
        sp.run("named", "incl", input_folder=str(folder))
    assert table.read_bytes() == original
    out = Path("optimised")
    out.mkdir()
    stale = out / "previous.cif"
    stale.write_text("previous run")
    with pytest.raises(ValueError, match="stale CIFs"):
        GeometryOpt(calculator=EMT()).process_cifs(str(folder), str(out))
    assert stale.read_text() == "previous run"


@pytest.mark.parametrize("fixed", [True, False])
def test_opt_preserves_same_element_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fixed: bool
) -> None:
    from coflandscaper._internal.site_identity import (
        SITE_ID,
        read_sites,
        write_sites,
    )

    atoms = Atoms(
        "C4",
        cell=[10, 11, 8],
        pbc=True,
        scaled_positions=[
            [0.2, 0.3, 0.21],
            [0.3, 0.4, 0.71],
            [0.6, 0.7, 0.23],
            [0.7, 0.8, 0.73],
        ],
    )
    labels = ["CCL0L0P2N2", "CCL0L1P2N2", "CCL1L0P2N2", "CCL1L1P2N2"]
    atoms.new_array(SITE_ID, np.array(labels))
    original = atoms[[2, 0, 3, 1]]
    source = tmp_path / "input.cif"
    output = tmp_path / "result.cif"
    write_sites(source, original)

    def update(optimizer, **_kwargs):
        target = optimizer.atoms if fixed else optimizer.atoms.atoms
        target.positions[1, 2] += 0.25
        return True

    monkeypatch.setattr(calc_mod.LBFGS, "run", update)
    assert GeometryOpt(calculator=EMT())._optimize_cof(
        str(source), str(output), fixed_cell=fixed
    )
    result = read_sites(output, required=True)
    assert result.arrays[SITE_ID].tolist() == original.arrays[SITE_ID].tolist()
    assert result.positions[1, 2] == pytest.approx(
        original.positions[1, 2] + 0.25
    )


@pytest.mark.parametrize(
    ("mode", "layers", "target"),
    [
        ("incl", 1, 1),
        ("incl", 1, 2),
        ("incl", 1, 3),
        ("serr", 2, 2),
        ("serr", 2, 4),
    ],
)
def test_periodic_stage4_cell(
    tmp_path, monkeypatch, mode, layers, target
) -> None:
    from coflandscaper._internal.site_identity import (
        SITE_ID,
        read_sites,
        site_map,
        write_sites,
    )

    folder = tmp_path / "selected" / mode
    folder.mkdir(parents=True)
    source = folder / "sample.cif"
    atoms = Atoms(
        "CN" * layers,
        positions=[
            [i + layer, i, 0.3 + layer * 3.4]
            for layer in range(layers)
            for i in range(2)
        ],
        cell=[[8, 0, 0], [1, 10, 0], [1.5, -0.7, 3.4 * layers]],
        pbc=True,
    )
    atoms.new_array(
        SITE_ID,
        np.array(
            [
                f"{s}CL{i}L{j}P2N{layers}"
                for j in range(layers)
                for i, s in enumerate("CN")
            ]
        ),
    )
    write_sites(source, atoms)
    original = source.read_bytes()
    parent = read_sites(source)
    output = tmp_path / "opt"
    opt = GeometryOpt(calculator=EMT())
    monkeypatch.setattr(calc_mod.LBFGS, "run", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        Atoms, "get_potential_energy", lambda atoms: -3.0 * len(atoms)
    )
    kwargs = (
        {"opt_layers_inclined": target}
        if mode == "incl"
        else {"opt_layers_serrated": target}
    )
    opt.run(
        "x",
        mode,
        str(output),
        str(folder.parent),
        **kwargs,
    )
    row = pd.read_csv(output / "x_opt_energies.csv").iloc[0]
    assert row.n_atoms == 2 * target
    assert row.energy_eV == -6 * target
    assert row.energy_eV_per_atom == -3
    result = output / mode / source.name
    final = read_sites(result, required=True)
    idx = site_map(final.arrays[SITE_ID], final.get_chemical_symbols())
    assert idx.shape == (2, target)
    np.testing.assert_allclose(final.cell[:2], parent.cell[:2], atol=1e-12)
    np.testing.assert_allclose(
        final.cell[2], parent.cell[2] * (target // layers), atol=1e-12
    )
    for i, j in np.ndindex(2, target):
        expected = (
            parent.positions[2 * (j % layers) + i]
            + (j // layers) * parent.cell[2]
        )
        delta = final.cell.scaled_positions(
            [final.positions[idx[i, j]] - expected]
        )
        np.testing.assert_allclose(delta, np.rint(delta), atol=1e-12)
    assert source.read_bytes() == original
    saved_files = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="Incompatible calculator provenance"):
        GeometryOpt(calculator=EMT(), fmax=0.02).run(
            "x",
            "serr" if mode == "incl" else "incl",
            str(output),
            str(folder.parent),
        )
    assert {
        p: p.read_bytes() for p in output.rglob("*") if p.is_file()
    } == saved_files
    if target != layers:
        saved = result.read_bytes()
        with pytest.raises(ValueError, match="fresh calculation directory"):
            opt.run(
                "x",
                mode,
                str(output),
                str(folder.parent),
                save_opt_energies_csv=False,
                opt_layers_inclined=1,
                opt_layers_serrated=2,
            )
        assert result.read_bytes() == saved
    if layers == 2:
        with pytest.raises(ValueError, match="integer multiple"):
            opt.optimize_cof(
                str(source), str(tmp_path / "new.cif"), target_layers=3
            )
    write(source, atoms)
    with pytest.raises(ValueError, match="identit"):
        opt.optimize_cof(
            str(source), str(tmp_path / "unknown.cif"), target_layers=target
        )


@pytest.mark.parametrize(
    "filename",
    [
        "x_opt_energies_per_layer.csv",
        "x_opt_energies.csv",
        "x_sp_energies_incl.csv",
    ],
)
def test_reject_historical_energy_tables(tmp_path, filename) -> None:
    source = tmp_path / "incl"
    source.mkdir()
    write(
        source / "x_z30_L000_incl.cif", Atoms("Cu", cell=[4, 4, 4], pbc=True)
    )
    path = tmp_path / filename
    original = b"structure,z,L,energy_eV,energy_rel_eV\nx,3,0,-1,0\n"
    path.write_bytes(original)
    if "_sp_" in filename:
        with pytest.raises(ValueError, match="Incompatible energy"):
            SinglePoint(calculator=EMT()).run(
                "x", "incl", str(source), str(tmp_path)
            )
    else:
        with pytest.raises(
            ValueError, match=r"Historical|Incompatible energy"
        ):
            GeometryOpt(calculator=EMT()).run(
                "x", "incl", str(tmp_path), str(tmp_path)
            )
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.csv")) == [path]


def test_stage_provenance_across_modes_and_routes(
    tmp_path, monkeypatch
) -> None:
    """Different stages can use different methods; a stage cannot switch methods."""
    monkeypatch.chdir(tmp_path)
    matrix = Path("c/2_c_matrix")
    for tag in ("incl", "serr"):
        folder = matrix / tag
        folder.mkdir(parents=True)
        write(
            folder / f"c_z30_L000_{tag}.cif",
            Atoms("Cu", cell=[4, 4, 4], pbc=True),
        )
    sp = SinglePoint(calculator="emt", calculator_kwargs={"asap_cutoff": True})
    sp.run("c", "incl")
    # Equivalent instance and factory configuration, including effective defaults.
    SinglePoint(calculator=EMT(asap_cutoff=True)).run("c", "serr")
    energy = Path("c/3_c_landscape/c_sp_energies_incl.csv")
    results = {p: p.read_bytes() for p in energy.parent.iterdir()}
    for tag in ("incl", "serr"):
        with pytest.raises(ValueError, match="Incompatible calculator"):
            SinglePoint(calculator=EMT()).run("c", tag)
        with pytest.raises(ValueError, match="Incompatible calculator"):
            cl.CrystalSP().generate_input("c", tag)
    assert {p: p.read_bytes() for p in energy.parent.iterdir()} == results
    assert not list(matrix.rglob("*.d12"))

    # A different route is eligible for the independent optimization stage.
    from coflandscaper._internal.site_identity import SITE_ID, write_sites

    selected = energy.parent / "selection/incl"
    selected.mkdir(parents=True)
    atoms = Atoms("Cu", cell=[4, 4, 4], pbc=True)
    atoms.new_array(SITE_ID, np.array(["CuCL0L0P1N1"]))
    write_sites(selected / "chosen.cif", atoms)
    opt = cl.CrystalOpt()
    opt.generate_input("c", "incl")
    root = Path("c/4_c_optimization")
    submitted = root / "incl/chosen/chosen.d12"
    previous = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert submitted in previous
    with pytest.raises(ValueError, match="Incompatible"):
        GeometryOpt(calculator=EMT()).run(
            "c", "serr", save_opt_energies_csv=False
        )
    with pytest.raises(ValueError, match="Incompatible"):
        cl.CrystalOpt(functional="PBE").generate_input("c", "serr")
    assert {
        p: p.read_bytes() for p in root.rglob("*") if p.is_file()
    } == previous

    stamp = energy.parent / "screening_provenance.json"
    stamp.unlink()
    with pytest.raises(ValueError, match="Missing calculator provenance"):
        sp.run("c", "serr")
    assert not stamp.exists()
    assert energy.read_bytes() == results[energy]


def test_removed_routing_keyword() -> None:
    methods = (
        cl.Landscape.run,
        cl.SelectCofs.run,
        cl.AnalyzeStacking.run,
        cl.AnalyzeStacking.analyze,
        cl.VisualizeCOF.visualize_cof,
        cl.PXRD.run,
        cl.PXRD.extract_peaks,
        cl.GeometryOpt.run_fixed,
        cl.PXRD.suggest_peak_regions,
        cl.PXRD.peak_position_diagnostics,
        cl.PXRD.generate_corrected_cif,
        cl.PXRD.plot_sim,
        cl.PXRD.plot_sim_vs_exp,
    )
    for method in methods:
        assert "dft" not in inspect.signature(method).parameters
        assert "source" not in inspect.signature(method).parameters
