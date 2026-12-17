"""Single-point energy and geometry optimisation workflows with ASE calculators."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import uuid
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import pandas as pd
from ase.calculators.calculator import (
    PropertyNotImplementedError,
    get_calculator_class,
)
from ase.cell import Cell
from ase.constraints import FixCartesian
from ase.filters import Filter, FrechetCellFilter
from ase.io import read
from ase.optimize import LBFGS

from .mace import _default_mace
from .site_identity import (
    check_existing_layers,
    prepare_opt_layers,
    read_sites,
    write_sites,
)
from .utilities import (
    _ENERGY_FIELDS,
    _check_stage,
    _normalize_energies,
    _opt_energy_path,
    _validate_energy_csv,
    _warn,
    optimization_layer_counts,
    positive_layer_count,
)

if TYPE_CHECKING:
    from ase.atoms import Atoms


_PREOPT_CELL_ANGLES = {
    "hcb": (90.0, 90.0, 120.0),
    "hcb_ab": (90.0, 90.0, 120.0),
    "kgm": (90.0, 90.0, 120.0),
    "sql": (90.0, 90.0, 90.0),
    "sql_ab": (90.0, 90.0, 90.0),
}


def _prepare_preopt_cell(atoms: Atoms, topo: str) -> None:
    """Set the ideal 2D cell angles and 15 Angstrom layer spacing in place."""
    if topo not in _PREOPT_CELL_ANGLES:
        raise ValueError(
            f"Unsupported preoptimization topology {topo!r}; "
            f"expected one of {sorted(_PREOPT_CELL_ANGLES)}"
        )
    a, b = atoms.cell.lengths()[:2]
    if (
        len(atoms) == 0
        or not np.all(np.isfinite(atoms.cell))
        or abs(np.linalg.det(atoms.cell)) < 1e-10
        or not np.all(np.isfinite(atoms.positions))
    ):
        raise ValueError(
            "Preoptimization requires a finite, nondegenerate cell and atoms"
        )
    atoms.set_cell(
        Cell.fromcellpar([a, b, 15.0, *_PREOPT_CELL_ANGLES[topo]]),
        scale_atoms=True,
    )


class _FixedAngleCellFilter(Filter):
    """Relax atoms and independent in-plane lengths at fixed angles and height.

    The extra optimizer row holds two scaled logarithmic length changes. Atomic
    coordinates refer to the undeformed cell. Cell forces are the stress
    derivatives of these length variables, including for nonorthogonal cells.
    For a row-vector cell H, stress tensor sigma, volume V, and optimizer
    coordinate q_i = N log(L_i/L_i0), the cell force is
    -(V/N) [H sigma H^-1]_ii. Cartesian stress diagonals alone would omit the
    shear contribution for a nonorthogonal cell.
    """

    def __init__(self, atoms: Atoms) -> None:
        """Keep the prepared lattice directions and c vector fixed."""
        super().__init__(atoms, indices=range(len(atoms)))
        self._reference_cell = np.asarray(atoms.cell).copy()
        self._cell_factor = float(len(atoms))

    def __len__(self) -> int:
        """Include the extra row of cell coordinates."""
        return len(self.atoms) + 1

    def get_positions(self) -> np.ndarray:
        """Return undeformed atomic positions and logarithmic length changes."""
        deformation = np.linalg.solve(self._reference_cell, self.atoms.cell)
        positions = np.zeros((len(self), 3))
        positions[:-1] = np.linalg.solve(
            deformation.T, self.atoms.positions.T
        ).T
        ratios = self.atoms.cell.lengths()[:2] / np.linalg.norm(
            self._reference_cell[:2], axis=1
        )
        positions[-1, :2] = self._cell_factor * np.log(ratios)
        return positions

    def set_positions(self, positions: np.ndarray, **kwargs: Any) -> None:
        """Change a and b without changing angles or the out-of-plane vector."""
        scales = np.ones(3)
        scales[:2] = np.exp(positions[-1, :2] / self._cell_factor)
        cell = self._reference_cell * scales[:, None]
        deformation = np.linalg.solve(self._reference_cell, cell)
        self.atoms.set_cell(cell, scale_atoms=False)
        self.atoms.set_positions(positions[:-1] @ deformation, **kwargs)

    def get_forces(self, **kwargs: Any) -> np.ndarray:
        """Return energy-consistent atomic forces and in-plane cell forces."""
        cell = np.asarray(self.atoms.cell)
        deformation = np.linalg.solve(self._reference_cell, cell)
        forces = np.zeros((len(self), 3))
        forces[:-1] = self.atoms.get_forces(**kwargs) @ deformation.T
        stress = self.atoms.get_stress(voigt=False)
        # Scaling cell row i gives dE/dlog(L_i) = V [H sigma H^-1]_ii.
        length_stress = np.diag(cell @ stress @ np.linalg.inv(cell))
        forces[-1, :2] = (
            -self.atoms.get_volume() * length_stress[:2] / self._cell_factor
        )
        return forces


def _parse_z_L_from_stem(stem: str) -> tuple[float, float]:
    """Parse ILD/ILS-like values encoded as `_z` and `_L` in a filename stem.

    Args:
        stem: Structure filename stem (without extension).

    Returns:
        Tuple `(z, L)` as floats, or `(nan, nan)` when parsing fails.
    """
    mz = re.search(r"_z(\d+)", stem)
    mL = re.search(r"_L(\d+)", stem)
    if not (mz and mL):
        return np.nan, np.nan
    z = float(mz.group(1)) / 10.0
    L = float(mL.group(1)) / 10.0
    return z, L


class _Calculator(Protocol):
    """Energy interface used by ASE Atoms."""

    def get_potential_energy(self, atoms: Atoms, /) -> float: ...


_CalculatorSpec = _Calculator | Callable[..., _Calculator] | str | None


def _resolve_calculator(
    calculator: _CalculatorSpec,
    calculator_kwargs: Mapping[str, Any] | None,
) -> _Calculator:
    """Resolve one instance for the lifetime of this workflow."""
    options = dict(calculator_kwargs or {})
    if calculator is None:
        result = _default_mace(**options)
    elif not isinstance(calculator, type) and callable(
        getattr(calculator, "get_potential_energy", None)
    ):
        if options:
            raise ValueError(
                "calculator_kwargs cannot configure an existing calculator instance"
            )
        return cast("_Calculator", calculator)
    else:
        factory = calculator
        if isinstance(calculator, str):
            module, separator, name = calculator.partition(":")
            factory = (
                getattr(import_module(module), name)
                if separator
                else get_calculator_class(calculator)
            )
        if not callable(factory):
            raise TypeError(
                f"Expected an ASE calculator or callable factory, got {factory!r}"
            )
        result = factory(**options)
    if isinstance(result, type) or not callable(
        getattr(result, "get_potential_energy", None)
    ):
        raise TypeError(
            "Calculator factory must return an ASE calculator with get_potential_energy"
        )
    return result


def _ase_provenance(
    calc: _Calculator, options: Mapping[str, Any]
) -> dict[str, object]:
    """Use effective ASE parameters or the resolved MACE preset; fail closed for opaque instances."""
    name = f"{type(calc).__module__}.{type(calc).__qualname__}"
    preset = getattr(calc, "_coflandscaper_settings", None)
    raw = getattr(calc, "parameters", None)
    parameters = dict(raw) if isinstance(raw, Mapping) else {}
    settings: dict[str, Any] = {
        "parameters": parameters,
        **{k: v for k, v in options.items() if k not in parameters},
    }
    if preset is not None:
        settings = {"mace": preset, "parameters": parameters}
    elif (
        not name.startswith("ase.calculators.")
        or getattr(calc, "profile", None) is not None
        or hasattr(calc, "mixer")
        or not parameters
        or any(
            p.name not in parameters
            for p in inspect.signature(type(calc).__init__).parameters.values()
            if p.name != "self"
            and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        )
    ):
        # Generic third-party instances can carry unreported weights/settings.
        # An independent invocation must not certify them as the same model.
        settings["invocation"] = uuid.uuid4().hex

    def encode(value: Any) -> Any:
        if isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_file():
                with path.open("rb") as handle:
                    return {
                        "file": str(path),
                        "sha256": hashlib.file_digest(
                            handle, "sha256"
                        ).hexdigest(),
                    }
            return str(value)
        if isinstance(value, Mapping):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, (tuple, list, np.ndarray)):
            return [encode(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        return value

    try:
        recorded = json.loads(json.dumps(encode(settings), allow_nan=False))
    except (TypeError, ValueError, OSError):
        recorded = {"invocation": uuid.uuid4().hex}
    return {"route": "ASE", "calculator": name, "settings": recorded}


def _require_properties(
    calc: _Calculator, operation: str, *properties: str
) -> None:
    """Check the ASE methods needed for this operation."""
    for prop in properties:
        method = "get_potential_energy" if prop == "energy" else f"get_{prop}"
        if not callable(getattr(calc, method, None)):
            raise PropertyNotImplementedError(
                f"{operation} requires {prop} from {type(calc).__name__}"
            )


class SinglePoint:
    """Evaluate single-point energies for CIF structures using ASE.

    This class computes absolute and relative energies for CIF files and writes
    CSV outputs compatible with downstream landscape analysis.

    Returns:
        None.
    """

    def __init__(
        self,
        *,
        calculator: _CalculatorSpec = None,
        calculator_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Select an instance, class/factory, ASE name or module:attribute path.

        Omitting calculator selects MH-1 with the spice_wB97M head. Constructor
        keywords are passed through to the selected factory. A configured
        instance can be shared by passing it directly to another workflow.
        """
        self.calc = _resolve_calculator(calculator, calculator_kwargs)
        self._calculator_options = dict(calculator_kwargs or {})

    def energy(self, atoms: Atoms) -> float:
        """Attach this calculator and evaluate one structure's total energy in eV."""
        atoms.calc = self.calc
        try:
            return float(atoms.get_potential_energy())
        except PropertyNotImplementedError as exc:
            raise PropertyNotImplementedError(
                f"Single-point energy requires energy from {type(self.calc).__name__}: {exc}"
            ) from exc

    def _run_folder(
        self,
        input_folder: str,
        output_csv_dir: str | None = None,
        *,
        cof_name: str,
        mode_tag: str,
        provenance: dict[str, object],
    ) -> Path:
        """Run single-point evaluation for all CIF files in one folder.

        Args:
            input_folder: Folder containing `.cif` files.
            output_csv_dir: Optional CSV output directory. Defaults to `None`
                (uses `{cof_name}/3_{cof_name}_landscape`).

        Returns:
            Path to the generated single-point energy CSV.

        Raises:
            FileNotFoundError: If no `.cif` files are found in `input_folder`.
        """
        input_path = Path(input_folder)
        cif_files = sorted(input_path.glob("*.cif"))
        if not cif_files:
            raise FileNotFoundError(
                f"No .cif files found in: {input_path.resolve()}"
            )

        csv_dir = Path(output_csv_dir or f"{cof_name}/3_{cof_name}_landscape")
        csv_dir.mkdir(parents=True, exist_ok=True)

        energies_csv_path = csv_dir / f"{cof_name}_sp_energies_{mode_tag}.csv"

        _validate_energy_csv(energies_csv_path, "structure", "z", "L")
        rows = []
        failed = []

        for i, cif_path in enumerate(cif_files, start=1):
            try:
                atoms = cast("Atoms", read(str(cif_path)))
                e_ev = self.energy(atoms)
                z, L = _parse_z_L_from_stem(cif_path.stem)

                rows.append(
                    {
                        "structure": cif_path.stem,
                        "z": z,
                        "L": L,
                        "n_atoms": len(atoms),
                        "energy_eV": e_ev,
                    }
                )
            except Exception as exc:
                failed.append((str(cif_path), repr(exc)))

            if i % 25 == 0 or i == len(cif_files):
                print(
                    f"[single-point] {i}/{len(cif_files)} done | ok={len(rows)} | failed={len(failed)}"
                )

        if not rows:
            raise RuntimeError(
                f"No single-point energies could be evaluated. First failure: {failed[0]}"
            )
        df = pd.DataFrame(rows).sort_values("structure").reset_index(drop=True)
        _normalize_energies(df)
        if failed and energies_csv_path.exists():
            raise RuntimeError(
                f"Incomplete single-point results; keeping existing {energies_csv_path}. First failure: {failed[0]}"
            )
        _check_stage(csv_dir, "screening", provenance, record=True)
        df.to_csv(energies_csv_path, index=False)

        if failed:
            print("\nFailed files (first 10):")
            for p, err in failed[:10]:
                print(" -", p)
                print("   ", err)
            print("Total failed:", len(failed))

        return energies_csv_path

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        input_folder: str | None = None,
        output_csv_dir: str | None = None,
    ) -> None:
        """Run ASE single-point calculations for selected stacking mode(s).

        By default, CIF structures are read from the mode-specific matrix folders
        under ``{cof_name}/2_{cof_name}_matrix``. The method supports ``"serr"``,
        ``"incl"``, and ``"both"`` and writes mode-specific single-point energy CSV
        files for subsequent landscape analysis. By default, both stacking modes
        are processed.

        When ``input_folder`` is provided, only that explicit folder is processed.
        Both modes share screening provenance. Reusing the output directory requires
        verifiably identical calculator settings.

        Args:
            cof_name: COF identifier used for default folder resolution.
            mode: Stacking mode selector: ``"serr"``, ``"incl"``, or ``"both"``.
            input_folder: Optional explicit folder containing CIF files. Defaults to
                ``None``, which uses the mode-specific matrix folders.
            output_csv_dir: Optional CSV output directory. Defaults to ``None``,
                which uses ``{cof_name}/3_{cof_name}_landscape``.
        """
        from .ild_ils_utils import get_mode_folders

        csv_dir = Path(output_csv_dir or f"{cof_name}/3_{cof_name}_landscape")
        provenance = _ase_provenance(self.calc, self._calculator_options)

        if input_folder:
            folder_tag = Path(input_folder).name
            mode_tag = folder_tag if mode.lower() == "both" else mode.lower()
            if mode_tag not in {"incl", "serr"} or (
                folder_tag in {"incl", "serr"} and folder_tag != mode_tag
            ):
                raise ValueError(
                    "Choose the matching single stacking mode for a custom matrix folder."
                )
            inputs = [(input_folder, mode_tag)]
        else:
            inputs = [
                (folder, Path(folder).name)
                for folder in get_mode_folders(cof_name, mode)
            ]

        for tag in ("incl", "serr"):
            _validate_energy_csv(
                csv_dir / f"{cof_name}_sp_energies_{tag}.csv",
                "structure",
                "z",
                "L",
            )
        for folder, _ in inputs:
            if Path(folder).name in {"incl", "serr"}:
                _check_stage(Path(folder).parent, "screening", provenance)
        _check_stage(csv_dir, "screening", provenance)
        for folder, tag in inputs:
            self._run_folder(
                input_folder=folder,
                output_csv_dir=output_csv_dir,
                cof_name=cof_name,
                mode_tag=tag,
                provenance=provenance,
            )


class GeometryOpt:
    """Optimize COF structures with ASE.

    The class provides the normal full-cell optimization workflow used for
    selected stacking structures, single-layer preoptimization, and fixed-cell
    relaxation of PXRD-scaled structures.

    Normal optimization relaxes atomic coordinates and the unit cell using
    ``FrechetCellFilter``. Fixed-cell optimization relaxes atomic coordinates
    while preserving the complete unit cell.
    Single-layer preoptimization relaxes the full cell by default. Supplying
    a topology fixes its ideal angles and the height at 15 Å while allowing
    the a and b lengths to relax independently.

    Returns:
        None.
    """

    _require_p1 = True

    def __init__(
        self,
        *,
        calculator: _CalculatorSpec = None,
        calculator_kwargs: Mapping[str, Any] | None = None,
        fmax: float | None = None,
        fix_z: bool = False,
        max_steps: int = 2000,
    ) -> None:
        """Configure LBFGS and select a reusable ASE calculator.

        calculator and calculator_kwargs follow SinglePoint. By default, the
        force threshold is 0.03 eV/Å for single-layer preoptimisation and
        0.01 eV/Å for full-cell and fixed-cell optimisation. An explicit fmax
        sets the threshold for all three stages. max_steps limits each
        optimisation to 2000 steps by default. fix_z optionally constrains
        Cartesian atomic z motion.
        """
        self.calc = _resolve_calculator(calculator, calculator_kwargs)
        self._calculator_options = dict(calculator_kwargs or {})
        self._fmax = 0.01 if fmax is None else fmax
        self._preopt_fmax = 0.03 if fmax is None else fmax
        self._fix_z = fix_z
        self._max_steps = max_steps

    def _apply_constraints(self, atoms: Atoms) -> None:
        """Apply optional Cartesian z-axis constraints to all atoms.

        Args:
            atoms: ASE atoms object to constrain in place.
        """
        if self._fix_z:
            indices = range(len(atoms))
            con = FixCartesian(indices, mask=[False, False, True])
            atoms.set_constraint(con)

    def _optimize_cof(
        self,
        input_path: str,
        output_path: str,
        fixed_cell: bool = False,
        preopt_topo: str | None = None,
        *,
        preopt_name: str | None = None,
        target_layers: int | None = None,
        fmax: float | None = None,
    ) -> bool:
        """Optimize one CIF structure and write the resulting structure.

        Args:
            input_path: Input CIF file path.
            output_path: Output CIF file path.
            fixed_cell: If ``False``, relax atomic coordinates and the unit cell using
                ``FrechetCellFilter``. If ``True``, keep the complete unit cell fixed
                and optimize atomic coordinates directly with ``LBFGS``. Defaults to
                ``False``.
            preopt_topo: Optional 2D topology. Sets its ideal angles and a 15
                Angstrom height, then relaxes only atoms and the a/b lengths.
                Cannot be combined with ``fixed_cell=True``.
            target_layers: Optional verified layer count for a selected stage-4 cell.
            preopt_name: COF name for a single-layer preoptimisation. This stage
                requires convergence before stacking.
            fmax: Force threshold in eV/Å for this run. Defaults to the
                configured full-cell and fixed-cell optimisation threshold.

        Returns:
            ``True`` if the optimization converged within ``max_steps``; otherwise
            ``False``. The current structure is written in either case.

        Raises:
            ValueError: If both cell modes are requested, or the topology or
                single-layer geometry is invalid.
            RuntimeError: If the named single-layer preoptimisation fails to converge.
        """
        if fixed_cell and preopt_topo is not None:
            raise ValueError("fixed_cell and preopt_topo cannot be combined")
        atoms = read_sites(
            input_path,
            p1=self._require_p1 and Path(input_path).suffix.lower() == ".cif",
        )
        if target_layers is not None:
            atoms = prepare_opt_layers(atoms, target_layers)
            check_existing_layers(Path(output_path), target_layers)
        if preopt_topo is not None:
            _prepare_preopt_cell(atoms, preopt_topo)
        self._apply_constraints(atoms)
        atoms.calc = self.calc

        operation = (
            "Fixed-cell optimisation"
            if fixed_cell
            else "Variable-cell optimisation"
        )
        required = (
            ("energy", "forces")
            if fixed_cell
            else ("energy", "forces", "stress")
        )
        _require_properties(self.calc, operation, *required)
        if fixed_cell:
            dyn = LBFGS(atoms)
        elif preopt_topo is not None:
            length_filter = _FixedAngleCellFilter(atoms)
            dyn = LBFGS(cast("Any", length_filter))
        else:
            fcf = FrechetCellFilter(atoms)
            dyn = LBFGS(cast("Any", fcf))
        if fmax is None:
            fmax = self._fmax
        try:
            converged = dyn.run(fmax=fmax, steps=self._max_steps)
        except PropertyNotImplementedError as exc:
            raise PropertyNotImplementedError(
                f"{operation} requires {', '.join(required)} from {type(self.calc).__name__}: {exc}"
            ) from exc
        write_sites(output_path, atoms)
        if not converged:
            stage = (
                f"Single-layer preoptimisation of {preopt_name}"
                if preopt_name is not None
                else "Geometry optimization"
            )
            message = (
                f"{stage} did not converge within {self._max_steps} steps "
                f"(fmax={fmax:g} eV/Å) for {input_path}. "
                f"Saved an unconverged intermediate structure to {output_path}."
            )
            if preopt_name is not None:
                raise RuntimeError(message)
            _warn(
                message,
                notebook_message=(
                    f"{Path(input_path).name}: Geometry optimization did not converge "
                    f"within {self._max_steps} steps (fmax={fmax:g} eV/Å). "
                    f"Saved an unconverged intermediate to {output_path}."
                ),
            )
        return bool(converged)

    def optimize_cof(
        self,
        input_path: str,
        output_path: str,
        *,
        target_layers: int | None = None,
    ) -> bool:
        """Optimize one CIF with full atomic and unit-cell relaxation.

        ASE reports CIF parsing warnings according to the caller's warning settings.

        An explicit target_layers periodically replicates an identified input along c.
        By default the supplied cell is used directly.

        This is the low-level public interface for optimizing a single explicitly
        specified structure. Atomic coordinates and the complete unit cell are
        relaxed using ASE with ``FrechetCellFilter``.
        Cell angles and height remain unrestricted even after a topology-specific
        :meth:`run_preopt` call on the same optimizer instance.

        Args:
            input_path: Input CIF file path.
            output_path: Output CIF file path.

        Returns:
            ``True`` if the optimization converged within ``max_steps``; otherwise
            ``False``.
        """
        folder = Path(output_path).parent
        if self._require_p1 and (
            folder.name in {"serr", "incl"}
            or (folder / "optimization_provenance.json").is_file()
        ):
            root = folder.parent if folder.name in {"serr", "incl"} else folder
            _check_stage(
                root,
                "optimization",
                self._optimization_provenance(),
                record=True,
            )
        return self._optimize_cof(
            input_path, output_path, target_layers=target_layers
        )

    def run_preopt(
        self,
        cof_name: str,
        input_path: str | None = None,
        output_path: str | None = None,
        fix_z: bool = True,
        *,
        topo: str | None = None,
        fmax: float | None = None,
    ) -> bool:
        """Pre-optimize the assembled single-layer COF structure.

        By default, atomic motion along the Cartesian z direction is constrained
        during this step. This preserves the approximately planar single-layer
        geometry before generation of the stacked structure matrix.
        By default, the full cell can relax, including its angles and height.
        When ``topo`` is supplied, its ideal cell angles are set before relaxation
        and held fixed with a 15 Angstrom out-of-plane spacing. The a and b
        lengths relax independently. The input CIF is left unchanged.

        Args:
            cof_name: COF name used for default path construction.
            input_path: Optional input CIF path. Defaults to
                ``{cof_name}/1_{cof_name}_single_layer/{cof_name}_unopt.cif``.
            output_path: Optional output CIF path. Defaults to
                ``{cof_name}/1_{cof_name}_single_layer/{cof_name}_preopt.cif``.
            fix_z: Whether to constrain atomic motion along the Cartesian z direction
                during this preoptimization. Defaults to ``True``.
            topo: Optional 2D topology: ``hcb``, ``hcb_ab``, and ``kgm`` use
                90/90/120 degree angles; ``sql`` and ``sql_ab`` use 90/90/90.
                Omit (or pass ``None``) to relax the full cell. Supply the
                construction topology to use fixed angles and a 15 Å height
                for this call. Atomic motion is controlled separately by ``fix_z``.
            fmax: Force threshold in eV/Å for this preoptimisation only.
                Defaults to 0.03 unless a threshold was set on GeometryOpt.

        Returns:
            ``True`` on convergence.

        Raises:
            ValueError: If ``topo`` is unsupported or the input geometry is invalid.
            RuntimeError: If the layer did not reach the force threshold within
                the step limit. The intermediate CIF is saved for inspection.
        """
        if topo is not None and topo not in _PREOPT_CELL_ANGLES:
            raise ValueError(
                f"Unsupported preoptimization topology {topo!r}; "
                f"expected one of {sorted(_PREOPT_CELL_ANGLES)}"
            )
        default_dir = Path(cof_name) / f"1_{cof_name}_single_layer"
        resolved_input = Path(
            input_path or default_dir / f"{cof_name}_unopt.cif"
        )
        resolved_output = Path(
            output_path or default_dir / f"{cof_name}_preopt.cif"
        )
        resolved_output.parent.mkdir(parents=True, exist_ok=True)

        prev_fix_z = self._fix_z
        self._fix_z = fix_z
        try:
            converged = self._optimize_cof(
                str(resolved_input),
                str(resolved_output),
                preopt_topo=topo,
                preopt_name=cof_name,
                fmax=self._preopt_fmax if fmax is None else fmax,
            )
            print("Converged")
            return converged
        finally:
            self._fix_z = prev_fix_z

    def _optimization_provenance(self) -> dict[str, object]:
        provenance = _ase_provenance(self.calc, self._calculator_options)
        provenance["optimization"] = {
            "fmax": self._fmax,
            "max_steps": self._max_steps,
            "fix_z": self._fix_z,
        }
        return provenance

    def process_cifs(
        self,
        input_folder: str,
        output_folder: str,
        *,
        target_layers: int | None = None,
    ) -> dict[str, bool]:
        """Optimize all CIF files in one folder and return convergence flags.

        Args:
            input_folder: Folder containing input CIF files.
            output_folder: Folder where optimized CIF files are written.
            target_layers: Optional periodic layer count. By default use each input cell.

        Returns:
            Mapping from structure stem to convergence status.
        """
        return self._process_cifs(
            input_folder,
            output_folder,
            target_layers=target_layers,
            provenance=self._optimization_provenance(),
        )

    def _process_cifs(
        self,
        input_folder: str,
        output_folder: str,
        *,
        target_layers: int | None,
        provenance: dict[str, object],
    ) -> dict[str, bool]:
        if target_layers is not None:
            target_layers = positive_layer_count(
                target_layers, "target_layers"
            )
        stale = {p.name for p in Path(output_folder).glob("*.cif")} - {
            p.name for p in Path(input_folder).glob("*.cif")
        }
        if stale:
            raise ValueError(
                f"Optimisation contains stale CIFs: {sorted(stale)}. Use a separate workflow root for different selections or calculators."
            )
        folder = Path(output_folder)
        root = folder.parent if folder.name in {"incl", "serr"} else folder
        if not Path(input_folder).is_dir():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")
        _check_stage(
            root,
            "optimization",
            provenance,
            record=True,
            flat_cifs=root == folder,
        )
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        convergence_by_structure: dict[str, bool] = {}
        for file_name in os.listdir(input_folder):
            if file_name.endswith(".cif"):
                input_path = os.path.join(input_folder, file_name)
                output_path = os.path.join(output_folder, file_name)
                converged = self._optimize_cof(
                    input_path, output_path, target_layers=target_layers
                )
                convergence_by_structure[Path(file_name).stem] = converged
        return convergence_by_structure

    def run_fixed(
        self,
        input_folder: str | Path = "corrected",
        output_folder: str | Path | None = None,
        *,
        source_cif: str | Path | None = None,
    ) -> dict[str, bool]:
        """Relax identified CIFs at fixed cell with the configured ASE calculator.

        Process all CIFs in input_folder, or select one source_cif by absolute
        path or by name relative to input_folder. Keep the original filenames
        and layer counts. LBFGS moves atoms freely unless fix_z was requested.

        The default output is optimized/ beside input_folder. Its parent holds
        energies.csv (relative to the lowest energy per atom in this batch)
        and optimization_provenance.json. Use a fresh location for a new batch.
        Return convergence by structure stem. A False entry denotes a saved
        intermediate geometry that did not reach the force threshold.
        """
        folder = Path(input_folder)
        output = (
            Path(output_folder)
            if output_folder is not None
            else folder.parent / "optimized"
        )
        root = output.parent
        if source_cif is None:
            inputs = sorted(
                p
                for p in folder.glob("*")
                if p.is_file() and p.suffix.lower() == ".cif"
            )
            if not inputs:
                raise FileNotFoundError(f"No CIF files found in: {folder}")
        else:
            source = folder / source_cif
            if not source.is_file() or source.suffix.lower() != ".cif":
                raise FileNotFoundError(f"Source CIF not found: {source}")
            inputs = [source]

        if len({path.stem for path in inputs}) != len(inputs):
            raise ValueError(
                "Fixed-cell CIFs must have distinct structure names."
            )
        provenance = self._optimization_provenance()
        provenance["fixed_cell"] = True
        # Input and output CIFs deliberately have identical filenames.
        provenance["output_folder"] = output.resolve().name
        _check_stage(root, "optimization", provenance)
        csv_path = root / "energies.csv"
        _validate_energy_csv(csv_path, "structure", "stopped_due_to_max_steps")
        if csv_path.exists() or any(
            p.suffix.lower() == ".cif" for p in output.glob("*")
        ):
            raise FileExistsError(
                f"Existing fixed-cell results in {root}. Use a fresh output location."
            )
        for path in inputs:
            read_sites(path, required=True)
        _check_stage(root, "optimization", provenance, record=True)
        output.mkdir(parents=True, exist_ok=True)
        convergence = {}
        rows = []
        for path in inputs:
            target = output / path.name
            converged = self._optimize_cof(
                str(path), str(target), fixed_cell=True
            )
            convergence[path.stem] = converged
            atoms = read_sites(target, required=True)
            atoms.calc = self.calc
            energy = float(atoms.get_potential_energy())
            if not np.isfinite(energy):
                raise ValueError(f"Non-finite fixed-cell energy for {target}.")
            rows.append(
                {
                    "structure": path.stem,
                    "n_atoms": len(atoms),
                    "energy_eV": energy,
                    "stopped_due_to_max_steps": not converged,
                }
            )
        table = pd.DataFrame(rows)
        _normalize_energies(table)
        table.to_csv(
            csv_path,
            columns=["structure", *_ENERGY_FIELDS, "stopped_due_to_max_steps"],
            index=False,
            mode="x",
        )
        return convergence

    def _merge_with_existing_energy_csv(
        self,
        new_df: pd.DataFrame,
        csv_path: Path,
    ) -> pd.DataFrame:
        """Merge fresh optimization energies with an existing per-atom CSV.

        Args:
            new_df: Newly evaluated optimization-energy dataframe.
            csv_path: Existing CSV path, if present.

        Returns:
            Combined dataframe with recomputed relative energies.
        """
        columns = [
            "structure",
            "stacking_mode",
            *_ENERGY_FIELDS,
            "stopped_due_to_max_steps",
        ]
        if csv_path.exists():
            _validate_energy_csv(
                csv_path,
                "structure",
                "stacking_mode",
                "stopped_due_to_max_steps",
            )
            existing = pd.read_csv(csv_path, float_precision="round_trip")
            preserved = existing[
                ~existing["stacking_mode"].isin(new_df["stacking_mode"])
            ]
            if not preserved.empty:
                new_df = pd.concat([new_df, preserved], ignore_index=True)
        combined = new_df.drop_duplicates(
            subset=["stacking_mode", "structure"], keep="last"
        ).sort_values(["stacking_mode", "structure"], ignore_index=True)
        _normalize_energies(combined)
        return combined[columns]

    def _write_optimized_energy_csv(
        self,
        cof_name: str,
        mode_output_folders: dict[str, Path],
        output_base_path: Path,
        convergence_map: dict[tuple[str, str], bool] | None = None,
    ) -> Path:
        """Evaluate optimized CIF energies and write/update summary CSV.

        Args:
            cof_name: COF identifier for output CSV naming.
            mode_output_folders: Mapping from mode tag to optimized CIF folder.
            output_base_path: Base output directory for CSV persistence.
            convergence_map: Optional convergence status map. Defaults to `None`.

        Returns:
            Path to the written optimized-energy CSV.

        Raises:
            RuntimeError: If no optimized energies can be evaluated.
        """
        csv_path = _opt_energy_path(output_base_path, cof_name)
        rows: list[dict[str, str | float]] = []
        failed: list[tuple[str, str]] = []

        for mode_tag, folder in mode_output_folders.items():
            cif_files = sorted(folder.glob("*.cif"))
            for cif_path in cif_files:
                if (
                    convergence_map is not None
                    and (mode_tag, cif_path.stem) not in convergence_map
                ):
                    continue
                atoms = read_sites(cif_path, required=True)
                try:
                    atoms.calc = self.calc
                    energy_ev = float(atoms.get_potential_energy())
                    rows.append(
                        {
                            "structure": cif_path.stem,
                            "stacking_mode": mode_tag,
                            "n_atoms": len(atoms),
                            "energy_eV": energy_ev,
                            "stopped_due_to_max_steps": (
                                not convergence_map.get(
                                    (mode_tag, cif_path.stem), True
                                )
                                if convergence_map is not None
                                else False
                            ),
                        }
                    )
                except Exception as exc:
                    failed.append((str(cif_path), repr(exc)))

        if not rows:
            raise RuntimeError(
                f"No optimized energies could be evaluated: {failed[0] if failed else 'no CIF files'}"
            )

        new_df = (
            pd.DataFrame(rows)
            .sort_values(["stacking_mode", "structure"])
            .reset_index(drop=True)
        )

        output_base_path.mkdir(parents=True, exist_ok=True)
        if failed and csv_path.exists():
            raise RuntimeError(
                f"Incomplete optimized energies; keeping existing {csv_path}. First failure: {failed[0]}"
            )
        df = self._merge_with_existing_energy_csv(
            new_df=new_df, csv_path=csv_path
        )
        df.to_csv(csv_path, index=False)

        if failed:
            print("\nFailed energy evaluations (first 10):")
            for p, err in failed[:10]:
                print(" -", p)
                print("   ", err)
            print("Total failed:", len(failed))

        return csv_path

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        output_base: str | None = None,
        input_base: str | None = None,
        save_opt_energies_csv: bool = True,
        *,
        opt_layers_inclined: int = 2,
        opt_layers_serrated: int = 2,
    ) -> None:
        """Run the normal full-cell optimization workflow for selected structure(s).

        The method processes the selected serrated and/or inclined structures,
        relaxing both atomic coordinates and the complete unit cell using ASE and
        ``FrechetCellFilter``. Optimized structures are written to the standard
        optimization folders and, by default, a consolidated per-atom energy CSV
        records whether each structure reached the step limit without converging.
        Both modes share optimization-stage provenance, independently of screening.

        Default folder behavior:

        - input: ``{cof_name}/3_{cof_name}_landscape/selection/{mode}``
        - output: ``{cof_name}/4_{cof_name}_optimization/{mode}``

        Args:
            cof_name: COF identifier used for default path construction.
            mode: Stacking mode selector: ``"serr"``, ``"incl"``, or ``"both"``.
            output_base: Optional optimization output base folder. Defaults to
                ``{cof_name}/4_{cof_name}_optimization``.
            input_base: Optional selection input base folder. Defaults to
                ``{cof_name}/3_{cof_name}_landscape/selection``.
            save_opt_energies_csv: Whether to write the consolidated per-atom
                optimized-energy CSV. Defaults to ``True``.
            opt_layers_inclined: Positive target layer count for inclined selections.
            opt_layers_serrated: Positive even target layer count for serrated selections.
                Both modes default to two layers.
        """
        from .ild_ils_utils import get_mode_folders

        if input_base is None:
            input_base = f"{cof_name}/3_{cof_name}_landscape/selection"
        if output_base is None:
            output_base = f"4_{cof_name}_optimization"

        output_base_path = Path(output_base)
        if not output_base_path.is_absolute() and (
            not output_base_path.parts or output_base_path.parts[0] != cof_name
        ):
            output_base_path = Path(cof_name) / output_base_path

        counts = optimization_layer_counts(
            opt_layers_inclined, opt_layers_serrated
        )
        modes = [
            Path(folder).name for folder in get_mode_folders(cof_name, mode)
        ]
        energy_path = _opt_energy_path(output_base_path, cof_name)
        if save_opt_energies_csv:
            _validate_energy_csv(
                energy_path,
                "structure",
                "stacking_mode",
                "stopped_due_to_max_steps",
            )
        provenance = self._optimization_provenance()
        _check_stage(output_base_path, "optimization", provenance)
        for tag in modes:
            for cif in (output_base_path / tag).glob("*.cif"):
                check_existing_layers(cif, counts[tag])
                if not (Path(input_base) / tag / cif.name).is_file():
                    raise ValueError(
                        f"Optimisation contains stale CIFs: {cif}. Use a fresh calculation directory."
                    )

        mode_output_folders: dict[str, Path] = {}
        convergence_map: dict[tuple[str, str], bool] = {}
        for mode_tag in modes:
            target_output = output_base_path / mode_tag
            mode_convergence = self._process_cifs(
                input_folder=f"{input_base}/{mode_tag}",
                output_folder=str(target_output),
                target_layers=counts[mode_tag],
                provenance=provenance,
            )
            for structure_name, converged in mode_convergence.items():
                convergence_map[(mode_tag, structure_name)] = converged
            mode_output_folders[mode_tag] = target_output

        if save_opt_energies_csv:
            csv_path = self._write_optimized_energy_csv(
                cof_name=cof_name,
                mode_output_folders=mode_output_folders,
                output_base_path=output_base_path,
                convergence_map=convergence_map,
            )
            print(f"Saved relaxation energies: {csv_path}")


class GeometryOpt3D(GeometryOpt):
    """Relax a periodic framework's atoms and full unit cell with ASE LBFGS."""

    _require_p1 = False

    def __init__(
        self,
        *,
        calculator: _CalculatorSpec = None,
        calculator_kwargs: Mapping[str, Any] | None = None,
        fmax: float = 0.01,
        max_steps: int = 2000,
    ) -> None:
        """Use GeometryOpt calculator and convergence settings with free atomic z."""
        super().__init__(
            calculator=calculator,
            calculator_kwargs=calculator_kwargs,
            fmax=fmax,
            max_steps=max_steps,
            fix_z=False,
        )

    def run(
        self,
        cof_name: str,
        input_cif: str | Path | None = None,
        output_folder: str | Path | None = None,
    ) -> bool:
        """Optimize a 3D framework and export its current full-cell structure.

        Args:
            cof_name: Nonempty framework name without directory components.
            input_cif: Optional input CIF. Defaults to
                ``{cof_name}/1_{cof_name}_framework/{cof_name}_unopt.cif``.
            output_folder: Optional output directory. Defaults to
                ``{cof_name}/2_{cof_name}_optimization``. Overrides are relative
                to the caller's working directory when not absolute.

        Returns:
            Whether optimization converged. The current structure is written as
            ``{cof_name}_opt.cif`` in either case, following ``GeometryOpt`` behaviour.

        Raises:
            ValueError: If ``cof_name`` is empty or contains directory components.
            FileNotFoundError: If the resolved input CIF is missing.
        """
        if (
            not cof_name
            or cof_name in (".", "..")
            or Path(cof_name).name != cof_name
        ):
            raise ValueError(
                "cof_name must be a nonempty name without directory components"
            )
        source = (
            Path(input_cif)
            if input_cif is not None
            else (
                Path(cof_name)
                / f"1_{cof_name}_framework"
                / f"{cof_name}_unopt.cif"
            )
        )
        if not source.is_file():
            raise FileNotFoundError(f"Missing input CIF: {source}")
        folder = (
            Path(output_folder)
            if output_folder is not None
            else (Path(cof_name) / f"2_{cof_name}_optimization")
        )
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"{cof_name}_opt.cif"
        converged = self.optimize_cof(str(source), str(output))
        print("Converged" if converged else "Not converged")
        print(f"Saved: {output}")
        return converged
