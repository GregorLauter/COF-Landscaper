"""Analyze stacking geometry and visualize optimized COF structures.

This module provides utilities to calculate interlayer distance (ILD) and
interlayer slipping (ILS) from optimized COF structures, combine these
geometrical descriptors with available per-atom energies, write consolidated
structure-analysis tables, and visualize optimized structures in standard
workflow directories or independent folders.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pymatgen.core import Structure

from .ild_ils_utils import list_cifs
from .site_identity import (
    identified_supercell,
    layer_count,
    read_sites,
    read_structure_sites,
    write_structure_sites,
)
from .stacking_descriptors import DETAIL_FIELDS, stacking_metrics
from .utilities import (
    _CRYSTAL_STATUS_FIELDS,
    _ENERGY_FIELDS,
    _check_stage,
    _in_notebook,
    _NotebookTable,
    _opt_energy_path,
    _read_provenance,
    _validate_energy_csv,
    _warn,
)


class Supercell:
    r"""Generate supercells from periodic COF structures.

    The unit cell is replicated by integer factors along the crystallographic
    $a$, $b$, and $c$ directions. This is primarily used for visualization or for
    preparing larger periodic structures for downstream calculations.
    """

    def run(
        self,
        input_folder: str,
        output_folder: str,
        supercell_size: tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        """Generate supercell CIF files for all structures in one folder.

        Args:
            input_folder: Folder containing input CIF structures.
            output_folder: Destination folder for generated supercell CIF files.
            supercell_size: Integer replication factors ``(a, b, c)``.
                Defaults to ``(2, 2, 2)``.
        """
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        for input_file in list_cifs(input_folder):
            base = os.path.splitext(os.path.basename(input_file))[0]
            outname = f"{base}_supercell_{supercell_size[0]}x{supercell_size[1]}x{supercell_size[2]}.cif"
            outpath = os.path.join(output_folder, outname)
            struct = read_structure_sites(input_file)
            supercell = identified_supercell(struct, supercell_size)
            write_structure_sites(outpath, supercell)


class AnalyzeStacking:
    """Calculate final ILD/ILS descriptors for optimized COF structures.

    ``AnalyzeStacking`` evaluates the stacking geometry of serrated and inclined
    COF structures after geometry optimization. For each structure, the interlayer
    distance (ILD) and interlayer slipping (ILS) are calculated using the
    physical normal gaps and shortest basal registry shifts.

    Use analyze() for stages 4 and 5, or analyze_folder() for standalone
    fixed-cell relaxation and CRYSTAL23 refinement results.

    When matching optimization-energy data are available, absolute and relative
    per-atom energies are included in the generated ``final_structures.csv``.
    """

    _FINAL_STRUCT_FIELDS: ClassVar[list[str]] = [
        "Stacking",
        "filename",
        "ILD",
        "ILS",
        *_ENERGY_FIELDS,
        *DETAIL_FIELDS,
    ]

    def _collect_cifs(self, folder: Path) -> list[str]:
        """Collect CIF files from a mode folder.

        Args:
            folder: Mode folder path.

        Returns:
            List of CIF file paths.

        Raises:
            FileNotFoundError: If folder is missing or contains no valid CIFs.
        """
        if not folder.exists():
            raise FileNotFoundError(f"Input folder not found: {folder}")

        files = sorted(
            str(p)
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".cif"
        )

        if not files:
            raise FileNotFoundError(f"No .cif files found in: {folder}")
        return files

    def _resolve_modes(self, mode: str) -> list[str]:
        """Normalize mode selector into concrete mode tags.

        Args:
            mode: Mode selector. Allowed values are `"incl"`, `"serr"`,
                or `"both"`.

        Returns:
            List of mode tags (`["incl"]`, `["serr"]`, or `["serr", "incl"]`).

        Raises:
            ValueError: If `mode` is invalid.
        """
        mode_lower = mode.lower()
        if mode_lower not in {"incl", "serr", "both"}:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")
        return ["serr", "incl"] if mode_lower == "both" else [mode_lower]

    def _compute_metrics(self, input_file: str) -> dict[str, float | str]:
        """Measure the identified structure independently of its starting mode."""
        atoms = read_sites(input_file, required=True)
        layers = layer_count(atoms)
        if layers > 2:
            _warn(
                f"{input_file}: {layers} layers; skipping detailed stacking descriptors (supported for one or two layers).",
                notebook_message=f"{Path(input_file).name}: {layers} layers. Stacking descriptors require one or two layers.",
            )
            return {"layers": layers, "n_atoms": len(atoms)}
        metrics = stacking_metrics(atoms)
        if (
            "near-boundary" in str(metrics["physical_image_status"])
            or metrics["internal_image_status"] == "near-boundary"
        ):
            _warn(
                f"{input_file}: near-boundary stacking image; the signed vector is sensitive to CIF rounding.",
                notebook_message=f"{Path(input_file).name}: Near a stacking image boundary. CIF rounding can change the signed vector.",
            )
        return {**metrics, "n_atoms": len(atoms)}

    def _load_energy_map(
        self,
        cof_name: str,
        input_base_path: Path,
    ) -> dict[tuple[str, str], dict[str, float | str]]:
        """Load per-structure per-mode energies from optimization CSV.

        Args:
            cof_name: COF identifier used for CSV naming.
            input_base_path: Base optimization folder.

        Returns:
            Energy fields indexed by starting mode and structure stem.
        """
        csv_path = _opt_energy_path(input_base_path, cof_name)
        if not csv_path.exists():
            return {}

        provenance = _read_provenance(input_base_path, "optimization") or {}
        fields = (
            _CRYSTAL_STATUS_FIELDS
            if provenance.get("route") == "CRYSTAL23"
            else ()
        )
        _validate_energy_csv(csv_path, "structure", "stacking_mode", *fields)
        energies = {}
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or ()
            if (
                provenance.get("route") == "ASE"
                and "stopped_due_to_max_steps" in columns
            ):
                fields = ("stopped_due_to_max_steps",)
            for row in reader:
                structure = (row.get("structure") or "").strip()
                mode = (row.get("stacking_mode") or "").strip()
                if not structure or mode not in {"serr", "incl"}:
                    continue
                try:
                    energies[mode, structure] = {
                        **{key: row[key] for key in fields},
                        "n_atoms": int(row["n_atoms"]),
                        **{key: float(row[key]) for key in _ENERGY_FIELDS[1:]},
                    }
                except (TypeError, ValueError):
                    continue
        return energies

    @staticmethod
    def _display_summary(
        data: pd.DataFrame,
        *,
        details: dict[tuple[str, str], dict[str, float | str]] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Show recorded status and energies without changing their reference."""
        summary = pd.DataFrame(index=data.index)
        if "Stacking" in data and data["Stacking"].notna().any():
            summary["Stacking"] = data["Stacking"]
        summary["Structure"] = data["filename"].map(
            lambda name: Path(name).stem
        )
        decimals = {"ILD (Å)": 2, "ILS (Å)": 2}
        for key in ("ILD", "ILS"):
            summary[f"{key} (Å)"] = data[key]
        # The standard four-column result omits the slip components and energies.
        if details is not None:
            data = pd.DataFrame(
                [
                    details.get(key, {})
                    for key in zip(
                        summary["Stacking"], summary["Structure"], strict=True
                    )
                ],
                index=summary.index,
            )
        for key, label in (
            ("inclined_magnitude", "ILS inclined (Å)"),
            ("mean_internal", "ILS serrated (Å)"),
        ):
            summary[label] = data.get(key, np.nan)
            decimals[label] = 2
        for key, label, factor, places in (
            ("energy_eV_per_atom", "E (eV/atom)", 1, 4),
            ("energy_rel_eV_per_atom", "ΔE (meV/atom)", 1000, 2),
        ):
            if key in data:
                values = pd.to_numeric(data[key], errors="coerce")
                if values.notna().any():
                    summary[label] = values * factor
                    decimals[label] = places
        if "optimization_status" in data:
            summary["Converged"] = data["optimization_status"].map(
                {"converged": "Yes", "unconverged": "No"}
            )
        elif "stopped_due_to_max_steps" in data:
            summary["Converged"] = data["stopped_due_to_max_steps"].map(
                {False: "Yes", True: "No", "False": "Yes", "True": "No"}
            )
        if "Converged" in summary and summary["Converged"].isna().all():
            del summary["Converged"]
        return summary, decimals

    def _merge_existing_rows(
        self,
        output_csv: Path,
        new_rows: list[dict[str, float | str]],
        energy_map: dict[tuple[str, str], dict[str, float | str]],
        status_fields: tuple[str, ...] = (),
    ) -> list[dict[str, float | str]]:
        """Merge new analysis rows with existing CSV rows by stacking mode.

        Args:
            output_csv: Existing output CSV path.
            new_rows: Freshly computed rows for current mode selection.
            energy_map: Current optimisation energies for both modes.

        Returns:
            Sorted merged row list preserving untouched modes.
        """
        modes_to_replace = {
            str(row.get("Stacking", ""))
            for row in new_rows
            if str(row.get("Stacking", ""))
        }

        preserved: list[dict[str, float | str]] = []
        if output_csv.exists():
            _validate_energy_csv(
                output_csv, "Stacking", "filename", "layers", *status_fields
            )
            with output_csv.open(newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    mode = str(row.get("Stacking", ""))
                    if mode in modes_to_replace:
                        continue
                    if not row.get("layers"):
                        raise ValueError(
                            "Cannot merge historical stacking descriptors. Reanalyse both modes from identified CIFs or choose a new output folder."
                        )
                    current = energy_map.get(
                        (mode, Path(row["filename"]).stem)
                    )
                    if current is None and row.get("energy_eV"):
                        raise ValueError(
                            "Cannot verify the preserved analysis energy against this optimization stage. Reanalyse both modes in a fresh directory."
                        )
                    if current is not None:
                        row.update(
                            {key: str(value) for key, value in current.items()}
                        )
                    preserved.append(
                        {
                            field: row.get(field, "")
                            for field in (
                                *self._FINAL_STRUCT_FIELDS,
                                *status_fields,
                            )
                        }
                    )

        merged = preserved + new_rows
        merged.sort(
            key=lambda row: (
                str(row.get("Stacking", "")),
                str(row.get("filename", "")),
            )
        )
        return merged

    def _structure_row(
        self, input_file: str, energy: dict[str, float | str]
    ) -> dict[str, str | float]:
        """Join one verified structure's descriptors and optional energy fields."""
        metrics = self._compute_metrics(input_file)
        if (
            energy
            and "n_atoms" in metrics
            and energy["n_atoms"] != metrics["n_atoms"]
        ):
            raise ValueError(
                f"Energy table atom count differs from {input_file}."
            )
        return {"filename": Path(input_file).name, **metrics, **energy}

    def _write_summary(
        self,
        path: Path,
        rows: list[dict[str, float | str]],
        status_fields: tuple[str, ...] = (),
    ) -> None:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=[*self._FINAL_STRUCT_FIELDS, *status_fields]
            )
            writer.writeheader()
            writer.writerows(rows)

    def analyze_folder(
        self,
        input_folder: str | Path = "DFT/optimized",
        output_folder: str | Path | None = None,
        *,
        energy_csv: str | Path | None = None,
    ) -> pd.DataFrame:
        """Analyze identified CIFs in a flat folder without assigning a stacking mode.

        The optional energies.csv beside the input folder is joined by structure
        stem, retaining ASE step-limit flags or CRYSTAL23 status fields.
        An explicit energy_csv must exist and have matching optimization
        provenance. CRYSTAL23 energies belong only to optimized/ beside the
        energy table. Fixed-cell ASE energies require the recorded output
        folder. Both workflows preserve the input filenames.
        A fixed-cell batch requires its energy table. Other folders without
        energy data report geometry alone.
        Returns the full table and saves final_structures.csv in the sibling
        analysis/ directory, or in output_folder. Cells above two layers retain
        their atom/layer counts and energies, with empty stacking descriptors.
        Notebooks show ILD, ILS, inclined and serrated slip components in Å
        and available relative energies in meV/atom.
        The returned data and CSV retain eV/atom.
        """
        folder = Path(input_folder)
        output = (
            Path(output_folder)
            if output_folder is not None
            else folder.parent / "analysis"
        )
        csv_path = (
            Path(energy_csv)
            if energy_csv is not None
            else folder.parent / "energies.csv"
        )
        files = self._collect_cifs(folder)
        energies = {}
        provenance = _read_provenance(folder.parent, "optimization")
        status_fields = (
            _CRYSTAL_STATUS_FIELDS
            if provenance and provenance["route"] == "CRYSTAL23"
            else ()
        )
        if (
            csv_path.is_file()
            or energy_csv is not None
            or (provenance and provenance.get("fixed_cell"))
        ):
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing energy CSV: {csv_path}")
            if provenance is None or provenance != _read_provenance(
                csv_path.parent, "optimization"
            ):
                raise ValueError(
                    f"Missing or incompatible optimization provenance for {csv_path}."
                )
            if provenance["route"] == "CRYSTAL23":
                optimized = csv_path.resolve().parent / "optimized"
                if folder.resolve() != optimized or any(
                    Path(f).resolve().parent != optimized for f in files
                ):
                    raise ValueError(
                        f"CRYSTAL23 energies in {csv_path} require optimized CIFs "
                        f"from {optimized}. Check the supplied folder {folder}."
                    )
            elif provenance.get("fixed_cell"):
                if folder.resolve().name != provenance.get("output_folder"):
                    raise ValueError(
                        f"Fixed-cell energies belong to {provenance.get('output_folder')}. Check the supplied folder {folder}."
                    )
                status_fields = ("stopped_due_to_max_steps",)
            _validate_energy_csv(csv_path, "structure", *status_fields)
            table = pd.read_csv(
                csv_path,
                dtype={"structure": str},
                keep_default_na=False,
                float_precision="round_trip",
            ).set_index("structure")
            if table.index.has_duplicates or set(table.index) != {
                Path(f).stem for f in files
            }:
                raise ValueError(
                    f"Energy table {csv_path} does not match the supplied CIFs."
                )
            if (
                provenance["route"] == "ASE"
                and "stopped_due_to_max_steps" in table
            ):
                status_fields = ("stopped_due_to_max_steps",)
                if table["stopped_due_to_max_steps"].dtype != bool:
                    raise ValueError(
                        f"Invalid ASE convergence flags in {csv_path}."
                    )
            energies = table[[*_ENERGY_FIELDS, *status_fields]].to_dict(
                orient="index"
            )
        summary = output / "final_structures.csv"
        if provenance is not None:
            _check_stage(output, "analysis", provenance)
        elif _read_provenance(output, "analysis") is not None:
            raise ValueError(
                f"Cannot replace verified analysis in {output} without source provenance."
            )
        rows = [
            self._structure_row(f, energies.get(Path(f).stem, {}))
            for f in files
        ]
        if summary.exists():
            _validate_energy_csv(
                summary, "filename", "layers", "Stacking", *status_fields
            )
            previous = pd.read_csv(summary, dtype=str, keep_default_na=False)
            if (
                previous["Stacking"].ne("").any()
                or (not energies and previous["energy_eV"].ne("").any())
                or not set(previous.filename) <= {Path(f).name for f in files}
            ):
                raise ValueError(
                    f"Incompatible existing analysis in {summary}."
                )
        if provenance is not None:
            _check_stage(output, "analysis", provenance, record=True)
        output.mkdir(parents=True, exist_ok=True)
        self._write_summary(summary, rows, status_fields)
        result = pd.DataFrame(
            rows, columns=[*self._FINAL_STRUCT_FIELDS, *status_fields]
        )
        if _in_notebook():
            return _NotebookTable(result, self._display_summary)
        return result

    def analyze(
        self,
        cof_name: str,
        mode: str = "both",
        input_base: str | Path | None = None,
        output_base: str | Path | None = None,
        print_values: bool | None = None,
    ) -> pd.DataFrame:
        """Analyze ILD/ILS values for selected optimized COF structures.

        The method calculates mean normal interlayer distance (ILD) and shortest interlayer
        slipping (ILS) values for each structure and writes the results to a
        consolidated ``final_structures.csv`` file. When matching optimization-energy
        data are available, absolute and relative per-atom energies are included.
        Cells above two layers retain their rows and energies with empty descriptors.

        Stage 4 supplies optimized structures and stage 5 receives the analysis.
        Use analyze_folder() for a flat directory of CIFs.

        When only one stacking mode is analyzed, existing rows belonging to the other
        mode are preserved in the output CSV.

        Args:
            cof_name: COF name used for default workflow folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            input_base: Optional input base-folder override. Defaults to stage 4.
            output_base: Optional analysis output-folder override. Defaults to stage 5.
            print_values: Whether to print calculated ILD/ILS values to standard
                output with two decimal places. By default, print in scripts and
                let Jupyter display the returned table in notebooks.

        Returns:
            Display table with stacking mode, filename, and ILD and ILS formatted
            as strings to two decimal places (Å). Notebooks also show inclined
            and serrated slip components (Å) and available energies and
            convergence, with relative energies in meV/atom.
            The CSV retains full precision
            and the per-atom energy columns, individual interfaces, stored-cell
            decomposition, translation residuals and periodic-image status.

        Raises:
            ValueError: If ``mode`` is invalid.
            FileNotFoundError: If a required structure folder is missing or contains
                no CIF structures.
        """
        default_input = f"{cof_name}/4_{cof_name}_optimization"
        default_output = f"{cof_name}/5_{cof_name}_analysis"
        base = Path(input_base) if input_base else Path(default_input)
        output_base_path = (
            Path(output_base) if output_base else Path(default_output)
        )
        modes = self._resolve_modes(mode)
        energy_map = self._load_energy_map(
            cof_name=cof_name,
            input_base_path=base,
        )

        provenance = _read_provenance(base, "optimization")
        if provenance is not None:
            _check_stage(output_base_path, "analysis", provenance)
        elif (
            energy_map
            or _read_provenance(output_base_path, "analysis") is not None
        ):
            raise ValueError(
                f"Missing optimization calculator provenance for energy analysis in {base}."
            )
        rows: list[dict[str, float | str]] = []
        notebook = _in_notebook()
        details = {}
        if print_values is None:
            print_values = not notebook
        for selected_mode in modes:
            folder = base / selected_mode
            files = self._collect_cifs(folder)
            label = "Serrated" if selected_mode == "serr" else "Inclined"
            if print_values:
                print(f"{label}:")
                print(" ILD (Å)  ILS (Å)  Erel (eV/atom)")
            for input_file in files:
                key = selected_mode, Path(input_file).stem
                energy = energy_map.get(key, {})
                metrics = self._structure_row(input_file, energy)
                if notebook:
                    details[key] = metrics.copy()
                # Keep the ASE flag in the notebook view, outside the stage 5 CSV.
                metrics.pop("stopped_due_to_max_steps", None)
                energy_rel = float(
                    energy.get("energy_rel_eV_per_atom", float("nan"))
                )

                if print_values:
                    rel_display = (
                        "--" if np.isnan(energy_rel) else f"{energy_rel:.6g}"
                    )
                    ild, ils = (
                        f"{float(metrics[k]):.2f}" if k in metrics else "--"
                        for k in ("ILD", "ILS")
                    )
                    print(f" {ild:>6}  {ils:>7}  {rel_display:>9}")
                rows.append({"Stacking": selected_mode, **metrics})

        output_base_path.mkdir(parents=True, exist_ok=True)
        output_csv = output_base_path / "final_structures.csv"

        status_fields = (
            _CRYSTAL_STATUS_FIELDS
            if provenance and provenance["route"] == "CRYSTAL23"
            else ()
        )
        merged_rows = self._merge_existing_rows(
            output_csv=output_csv,
            new_rows=rows,
            energy_map=energy_map,
            status_fields=status_fields,
        )

        if provenance is not None:
            _check_stage(output_base_path, "analysis", provenance, record=True)
        self._write_summary(output_csv, merged_rows, status_fields)
        table = pd.DataFrame(
            rows, columns=["Stacking", "filename", "ILD", "ILS"]
        )
        for column in ("ILD", "ILS"):
            table[column] = (
                table[column]
                .map("{:.2f}".format, na_action="ignore")
                .fillna("")
            )
        if notebook:
            return _NotebookTable(
                table, partial(self._display_summary, details=details)
            )
        return table

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        input_base: str | Path | None = None,
        output_base: str | Path | None = None,
        print_values: bool | None = None,
    ) -> pd.DataFrame:
        """Backward-compatible alias for :meth:`analyze`.

        Args:
            cof_name: COF name used for default workflow folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            input_base: Optional input base-folder override.
            output_base: Optional analysis output-folder override.
            print_values: Whether to print calculated ILD/ILS values. The default prints outside notebooks.
        """
        return self.analyze(
            cof_name=cof_name,
            mode=mode,
            input_base=input_base,
            output_base=output_base,
            print_values=print_values,
        )


@dataclass
class VisualizeCOF:
    """Visualize COF structures interactively with py3Dmol.

    The viewer supports optimized and single-layer structures. Structures can be expanded into
    supercells before visualization to make the stacking arrangement easier to
    inspect.

    The default viewer uses a stick representation on a white background.
    """

    width: int = 1200
    height: int = 800
    background: str = "white"
    style: str = "stick"

    def _find_files(self, path: Path) -> list[Path]:
        """List CIF files in a folder.

        Args:
            path: Folder path.

        Returns:
            Sorted list of `.cif` file paths.
        """
        return sorted(path.glob("*.cif"))

    def _resolve_model(
        self, source: str | Path | Structure
    ) -> tuple[str, str]:
        """Resolve supported structure source into py3Dmol model payload.

        Args:
            source: CIF path, folder path, or pymatgen `Structure`.

        Returns:
            Tuple `(model_text, format)` ready for `py3Dmol.addModel`.

        Raises:
            FileNotFoundError: If path source does not exist.
            FileNotFoundError: If folder source has no CIF files.
            ValueError: If source file is not `.cif`.
        """
        if isinstance(source, Structure):
            return source.to(fmt="cif"), "cif"

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"Structure file or folder not found: {path}"
            )

        if path.is_dir():
            candidates = self._find_files(path)
            if not candidates:
                raise FileNotFoundError(
                    f"No structure files found in folder: {path}"
                )
            path = candidates[0]

        if path.suffix.lower() != ".cif":
            raise ValueError(f"Only .cif files are supported: {path}")

        data = path.read_text()
        return data, "cif"

    def view(
        self,
        folder: str | Path,
        add_unit_cell: bool = True,
        style: str | dict[str, Any] | None = None,
        print_names: bool = True,
    ):
        """Visualize every CIF structure in one folder.

        Args:
            folder: Folder containing CIF structures.
            add_unit_cell: Whether to display the crystallographic unit cell.
                Defaults to ``True``.
            style: Optional py3Dmol style override. Defaults to the style configured
                on the ``VisualizeCOF`` instance.
            print_names: Whether to print each structure filename before rendering.
                Defaults to ``True``.

        Returns:
            List of generated py3Dmol view objects.

        Raises:
            FileNotFoundError: If the folder is missing or contains no CIF structures.
            ValueError: If ``folder`` is not a directory.
        """
        path = Path(folder)
        if not path.exists():
            raise FileNotFoundError(f"Structure folder not found: {path}")
        if not path.is_dir():
            raise ValueError("view_all expects a folder path.")

        files = self._find_files(path)
        if not files:
            raise FileNotFoundError(
                f"No structure files found in folder: {path}"
            )

        views = []
        for file_path in files:
            if print_names:
                print(file_path.name)
            view = self._view_single(
                source=file_path,
                add_unit_cell=add_unit_cell,
                style=style,
            )
            view.show()
            views.append(view)
        return views

    def _view_single(
        self,
        source: str | Path | Structure,
        add_unit_cell: bool = True,
        style: str | dict[str, Any] | None = None,
    ):
        """Create one py3Dmol view from a structure source.

        Args:
            source: CIF path, folder path, or pymatgen `Structure`.
            add_unit_cell: If `True`, draw the unit cell. Defaults to `True`.
            style: Optional style override. Defaults to `None`
                (uses instance default style).

        Returns:
            py3Dmol view object.

        Raises:
            ModuleNotFoundError: If `py3Dmol` is not installed.
        """
        try:
            import py3Dmol
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ModuleNotFoundError(
                "py3Dmol is required for visualization. Install with: pip install py3Dmol"
            ) from exc

        data, fmt = self._resolve_model(source)
        view = py3Dmol.view(width=self.width, height=self.height)
        view.addModel(data, fmt)
        resolved_style = style or self.style
        if isinstance(resolved_style, dict):
            view.setStyle(resolved_style)
        else:
            view.setStyle({resolved_style: {}})
        if add_unit_cell:
            view.addUnitCell()
        view.setBackgroundColor(self.background)
        view.zoomTo()
        return view

    def visualize_cof(
        self,
        cof_name: str,
        mode: str = "both",
        input_base: str | Path | None = None,
        add_unit_cell: bool = True,
        supercell_size_serr: tuple[int, int, int] = (2, 2, 1),
        supercell_size_incl: tuple[int, int, int] = (2, 2, 2),
    ):
        """Visualize optimized COF structures for selected stacking mode(s).

        Each optimized structure is expanded into a
        mode-specific supercell before visualization, and its calculated ILD and ILS
        values are printed.

        Args:
            cof_name: COF name used for default workflow folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            input_base: Optional input base-folder override. Defaults to stage 4.
            add_unit_cell: Whether to display the crystallographic unit cell.
                Defaults to ``True``.
            supercell_size_serr: Supercell replication used for serrated structures.
                Defaults to ``(2, 2, 1)``.
            supercell_size_incl: Supercell replication used for inclined structures.
                Defaults to ``(2, 2, 2)``.

        Returns:
            List of generated py3Dmol view objects.

        Raises:
            ValueError: If ``mode`` is invalid.
            FileNotFoundError: If the required structure folders or CIF files are
                missing.
        """
        analyzer = AnalyzeStacking()

        base = Path(input_base or f"{cof_name}/4_{cof_name}_optimization")
        modes = analyzer._resolve_modes(mode)

        views = []

        for selected_mode in modes:
            folder = base / selected_mode
            files = analyzer._collect_cifs(folder)
            label = "Serrated" if selected_mode == "serr" else "Inclined"
            supercell_size = (
                supercell_size_serr
                if selected_mode == "serr"
                else supercell_size_incl
            )
            for input_file in files:
                metrics = analyzer._compute_metrics(input_file)
                name = os.path.basename(input_file)
                caption = f"{label} | {name}"
                if "ILD" in metrics:
                    caption += f": ILD = {float(metrics['ILD']):.2f} Å, ILS = {float(metrics['ILS']):.2f} Å"
                print(caption)

                struct = Structure.from_file(input_file)
                supercell_struct = struct * supercell_size

                view = self._view_single(
                    source=supercell_struct,
                    add_unit_cell=add_unit_cell,
                )
                view.show()
                views.append(view)
        return views

    def visualize_single_layer(
        self,
        input_folder: str | Path | None = None,
        add_unit_cell: bool = True,
        supercell_size: tuple[int, int, int] = (2, 2, 1),
        *,
        cof_name: str | None = None,
    ):
        """Visualize all single-layer CIF structures in one folder.

        Each structure is expanded into the requested supercell before being displayed
        with py3Dmol.

        Args:
            input_folder: Folder containing single-layer CIF structures. Defaults to
                ``C/1_C_single_layer``.
            cof_name: Workflow name when input_folder is omitted.
            add_unit_cell: Whether to display the crystallographic unit cell.
                Defaults to ``True``.
            supercell_size: Supercell replication applied before visualization.
                Defaults to ``(2, 2, 1)``.

        Returns:
            List of generated py3Dmol view objects.

        Raises:
            FileNotFoundError: If the folder is missing or contains no CIF structures.
            ValueError: If ``input_folder`` is not a directory.
        """
        if input_folder is None:
            if not cof_name:
                raise ValueError("Supply cof_name or input_folder.")
            input_folder = Path(cof_name) / f"1_{cof_name}_single_layer"
        folder = Path(input_folder)
        if not folder.exists():
            raise FileNotFoundError(f"Input folder not found: {folder}")
        if not folder.is_dir():
            raise ValueError(f"input_folder must be a directory: {folder}")

        files = self._find_files(folder)
        if not files:
            raise FileNotFoundError(f"No .cif files found in: {folder}")

        views = []

        for file_path in files:
            input_file = str(file_path)
            metrics = stacking_metrics(
                read_sites(input_file, p1=True), single_layer=True
            )
            ild, ils = float(metrics["ILD"]), float(metrics["ILS"])
            print(
                f"Single layer | {file_path.name}: ILD = {ild:.2f} Å, ILS = {ils:.2f} Å"
            )

            struct = Structure.from_file(input_file)
            supercell_struct = struct * supercell_size
            view = self._view_single(
                source=supercell_struct,
                add_unit_cell=add_unit_cell,
            )
            view.show()
            views.append(view)

        return views
