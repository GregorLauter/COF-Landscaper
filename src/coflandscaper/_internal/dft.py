"""Generate and parse optional CRYSTAL23 inputs and outputs.

This module provides the optional CRYSTAL23 workflow used for DFT-based
single-point calculations and geometry optimizations. It contains utilities for
converting COF CIF structures into CRYSTAL ``.d12`` inputs, extracting converged
energies from CRYSTAL ``.out`` files, reconstructing optimized structures, and
writing workflow-compatible CSV outputs.

The CRYSTAL workflow is retained as an alternative to the primary ASE-based
workflow for benchmarking or calculations requiring an explicit DFT treatment.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from ase.atoms import Atoms
from ase.data import atomic_numbers
from ase.geometry import cellpar_to_cell

from .site_identity import (
    SITE_ID,
    check_existing_layers,
    layer_count,
    prepare_opt_layers,
    read_sites,
    site_label,
    site_map,
    write_sites,
)
from .utilities import (
    _CRYSTAL_STATUS_FIELDS,
    _ENERGY_FIELDS,
    _check_stage,
    _normalize_energies,
    _opt_energy_path,
    _read_provenance,
    _validate_energy_csv,
    _warn,
    optimization_layer_counts,
)

HARTREE_TO_EV = 27.211386245988


def guess_symbol(raw: str) -> str | None:
    """Guess a chemical symbol from a CIF-like raw token.

    Args:
        raw: Raw symbol or label text.

    Returns:
        Normalized element symbol if recognized, else `None`.
    """
    s = re.sub(r"[^A-Za-z]", "", raw)
    if not s:
        return None
    s = s[0].upper() + s[1:].lower()
    if s in atomic_numbers:
        return s
    if len(s) > 1 and s[:2] in atomic_numbers:
        return s[:2]
    if s[0] in atomic_numbers:
        return s[0]
    return None


def parse_cell(text: str) -> dict[str, float]:
    """Parse unit-cell lengths and angles from CIF text.

    Args:
        text: Full CIF text.

    Returns:
        Dictionary with keys `a`, `b`, `c`, `alpha`, `beta`, and `gamma`.

    Raises:
        ValueError: If any required cell parameter is missing.
    """

    def grab(key: str) -> float:
        m = re.search(rf"{key}\s+([0-9.+\-Ee()]+)", text)
        if not m:
            raise ValueError(f"Missing cell parameter: {key}")
        return float(re.sub(r"\([^)]*\)", "", m.group(1)))

    return {
        "a": grab(r"_cell_length_a"),
        "b": grab(r"_cell_length_b"),
        "c": grab(r"_cell_length_c"),
        "alpha": grab(r"_cell_angle_alpha"),
        "beta": grab(r"_cell_angle_beta"),
        "gamma": grab(r"_cell_angle_gamma"),
    }


def extract_atoms(lines: list[str]) -> list[tuple[int, float, float, float]]:
    """Extract fractional atom sites from a CIF atom loop block.

    Args:
        lines: CIF file lines.

    Returns:
        List of tuples `(Z, x, y, z)` with atomic number and fractional coords.

    Raises:
        ValueError: If no supported fractional-coordinate atom loop is found.
    """
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("loop_"):
            j = i + 1
            headers: list[str] = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip())
                j += 1
            if not any("fract_x" in h.lower() for h in headers):
                continue

            hdr = {h.split()[0].lower(): idx for idx, h in enumerate(headers)}
            xk = next(k for k in hdr if "_fract_x" in k)
            yk = next(k for k in hdr if "_fract_y" in k)
            zk = next(k for k in hdr if "_fract_z" in k)
            lbl = hdr.get("_atom_site_type_symbol")
            if lbl is None:
                raise ValueError(
                    "Missing _atom_site_type_symbol in CIF atom table."
                )

            atoms: list[tuple[int, float, float, float]] = []
            while j < len(lines):
                s = lines[j].strip()
                if not s or s.startswith(("loop_", "_")):
                    break
                parts = lines[j].split()
                if len(parts) >= len(headers):
                    sym = parts[lbl]
                    if sym not in atomic_numbers or sym == "X":
                        raise ValueError(
                            f"Invalid _atom_site_type_symbol: {sym}"
                        )
                    Z = atomic_numbers[sym]
                    x = float(re.sub(r"\([^)]*\)", "", parts[hdr[xk]]))
                    y = float(re.sub(r"\([^)]*\)", "", parts[hdr[yk]]))
                    z = float(re.sub(r"\([^)]*\)", "", parts[hdr[zk]]))
                    atoms.append((Z, x, y, z))
                j += 1
            return atoms
    raise ValueError("No atom site loop with fractional coordinates.")


def find_last_occurrence(lines: list[str], keyword: str) -> int:
    """Return the index of the last occurrence of a keyword.

    Args:
        lines: Text lines from a CRYSTAL output.
        keyword: Substring to search for.

    Returns:
        Index of the last matching line, or -1 if not found.
    """
    for i in range(len(lines) - 1, -1, -1):
        if keyword in lines[i]:
            return i
    return -1


def parse_atom_lines(
    lines: list[str], start_idx: int
) -> tuple[list[str], list[list[float]]]:
    """Parse atom symbols and XYZ coordinates from a line block.

    Args:
        lines: Text lines from a CRYSTAL output.
        start_idx: Index where the atom block begins.

    Returns:
        Tuple of (symbols, coordinates), where coordinates are raw XYZ values.
    """
    symbols: list[str] = []
    raw_coords: list[list[float]] = []

    for i in range(start_idx, len(lines)):
        parts = lines[i].split()
        if len(parts) < 4:
            if symbols:
                break
            continue

        try:
            sym = parts[-4]
            if sym.capitalize() not in atomic_numbers:
                if symbols:
                    break
                continue

            x, y, z = float(parts[-3]), float(parts[-2]), float(parts[-1])
            symbols.append(sym)
            raw_coords.append([x, y, z])
        except (ValueError, IndexError):
            if symbols:
                break
            continue

    return symbols, raw_coords


def _numbered_geometry(
    rows: list[str], cell: np.ndarray, *, fractional: bool
) -> Atoms:
    """Read one complete P1 atom table keyed by CRYSTAL's printed serial."""
    serials, symbols, coords = [], [], []
    for row in rows:
        fields = row.split()
        if not fields or not fields[0].isdigit():
            break
        if fractional:
            if len(fields) != 7 or fields[1] != "T":
                raise ValueError(
                    "Expected a complete P1 fractional atom table."
                )
        elif len(fields) != 6:
            raise ValueError("Malformed CRYSTAL Cartesian atom table.")
        symbol = fields[-4].capitalize()
        if atomic_numbers.get(symbol) != int(fields[-5]):
            raise ValueError(
                "Inconsistent CRYSTAL atom symbol and atomic number."
            )
        symbols.append(symbol)
        serials.append(int(fields[0]))
        coords.append(list(map(float, fields[-3:])))
    if not serials or sorted(serials) != list(range(1, len(serials) + 1)):
        raise ValueError("Incomplete or duplicate CRYSTAL atomic indices.")
    if (
        cell.shape != (3, 3)
        or not np.isfinite(coords).all()
        or not np.isfinite(cell).all()
        or np.linalg.det(cell) <= 0
    ):
        raise ValueError("Invalid CRYSTAL cell or atom coordinates.")
    geometry = Atoms(symbols, cell=cell, pbc=True)
    if fractional:
        geometry.set_scaled_positions(coords)
    else:
        geometry.positions = coords
    geometry.new_array("crystal_index", np.array(serials))
    return geometry[np.argsort(serials)]


def _parse_primary_structure(lines: list[str]) -> Atoms | None:
    """Read a paired Cartesian lattice and primitive atom table of one geometry."""
    lat = find_last_occurrence(
        lines, "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS"
    )
    atom = find_last_occurrence(
        lines, "CARTESIAN COORDINATES - PRIMITIVE CELL"
    )
    if lat < 0 or atom < lat:
        return None
    cell = np.array(
        [list(map(float, s.split())) for s in lines[lat + 2 : lat + 5]]
    )
    return _numbered_geometry(lines[atom + 4 :], cell, fractional=False)


def _parse_fallback_structure(lines: list[str]) -> Atoms | None:
    """Read the full indexed P1 fractional table and its own six cell parameters."""
    lat = find_last_occurrence(
        lines, "LATTICE PARAMETERS (ANGSTROMS AND DEGREES)"
    )
    if lat < 0:
        return None
    table = next(
        (
            i
            for i in range(lat + 1, len(lines))
            if "ATOMS IN THE ASYMMETRIC UNIT" in lines[i]
        ),
        None,
    )
    if table is None:
        return None
    counts = re.search(
        r"ASYMMETRIC UNIT\s+(\d+).*UNIT CELL:\s*(\d+)", lines[table]
    )
    if counts is None or counts[1] != counts[2]:
        raise ValueError("Expected full P1 CRYSTAL geometry.")
    if table + 1 >= len(lines) or not all(
        tag in lines[table + 1] for tag in ("X/A", "Y/B", "Z/C")
    ):
        raise ValueError("Expected fractional 3D CRYSTAL coordinates.")
    header = next(
        (
            i
            for i in range(lat, table)
            if "ALPHA" in lines[i] and "BETA" in lines[i]
        ),
        None,
    )
    if header is None or header + 1 >= table:
        raise ValueError("Missing CRYSTAL lattice parameters.")
    params = np.array(lines[header + 1].split(), float)
    if params.shape != (6,) or not np.isfinite(params).all():
        raise ValueError("Invalid CRYSTAL lattice parameters.")
    geom = _numbered_geometry(
        lines[table + 3 :], cellpar_to_cell(params), fractional=True
    )
    if len(geom) != int(counts[2]):
        raise ValueError(
            "Incomplete CRYSTAL atomic indices for the reported cell."
        )
    return geom


def _job_title(parents: int, layers: int, input_lines: list[str]) -> str:
    """Bind serial = parent * layers + layer + 1 to the submitted geometry and calculation settings."""
    digest = hashlib.sha256("\n".join(input_lines).encode()).hexdigest()[:32]
    return f"CLSTACK1 {parents} {layers} {digest}"


def _identified_job(job: Path) -> tuple[list[str], int, int]:
    """Verify the CLSTACK1 digest against both the submitted cell and its settings."""
    if not job.is_file():
        raise ValueError(
            f"Original CRYSTAL .d12 required to restore stacking identities: {job}"
        )
    source = job.read_text().splitlines()
    title = source[0].strip() if source else ""
    match = re.fullmatch(r"CLSTACK1 (\d+) (\d+) [0-9a-f]{32}", title)
    if match is None:
        raise ValueError(
            "Missing verified stacking identities in the original CRYSTAL input."
        )
    parents, layers = map(int, match.groups())
    count = parents * layers
    if (
        min(parents, layers) < 1
        or len(source) < 6 + count
        or source[1:4] != ["CRYSTAL", "0 0 0", "1"]
        or int(source[5]) != count
        or _job_title(parents, layers, source[1:]) != title
    ):
        raise ValueError(
            "CRYSTAL output does not match the original indexed input."
        )
    return source, parents, layers


def _check_job_echo(lines: list[str], title: str) -> None:
    """Require the same identified input in the CRYSTAL output."""
    titles = {s.strip() for s in lines if s.lstrip().startswith("CLSTACK1 ")}
    if titles != {title}:
        raise ValueError(
            "CRYSTAL output does not match the original indexed input."
        )


def _job_atom_count(out_path: Path, text: str) -> int:
    """Count the submitted P1 sites only after matching the job and its output."""
    source, parents, layers = _identified_job(out_path.with_suffix(".d12"))
    _check_job_echo(text.splitlines(), source[0])
    return parents * layers


def _check_same_geometry(first: Atoms, second: Atoms) -> None:
    """Compare indexed periodic geometries at CRYSTAL output precision."""
    if not np.array_equal(first.numbers, second.numbers) or not np.allclose(
        first.cell.cellpar(), second.cell.cellpar(), atol=2e-6, rtol=0
    ):
        raise ValueError("Inconsistent CRYSTAL cells or indexed species.")
    delta = first.get_scaled_positions(
        wrap=False
    ) - second.get_scaled_positions(wrap=False)
    if not np.allclose(delta - np.rint(delta), 0, atol=1e-7, rtol=0):
        raise ValueError(
            "Inconsistent indexed positions in CRYSTAL geometry tables."
        )


def _final_geometry(final: list[str]) -> Atoms | None:
    """Read and cross-check the two supported final P1 geometry tables."""
    atoms = _parse_primary_structure(final)
    fractional = _parse_fallback_structure(final)
    if atoms is None:
        atoms = fractional
    elif fractional is not None:
        _check_same_geometry(atoms, fractional)
    return atoms


def _extract_identified_geometry(lines: list[str], job: Path) -> Atoms:
    """Authenticate the submitted input, initial numbered geometry and final serials."""
    source, parents, layers = _identified_job(job)
    count = parents * layers
    ref = np.array([s.split() for s in source[6 : 6 + count]], float)
    params = np.array(source[4].split(), float)
    start = next(
        (
            i
            for i, s in enumerate(lines)
            if "ATOMS IN THE ASYMMETRIC UNIT" in s
        ),
        None,
    )
    end = find_last_occurrence(lines, "FINAL OPTIMIZED GEOMETRY")
    if start is None or end <= start:
        raise ValueError(
            "Missing initial or final CRYSTAL geometry for verified correspondence."
        )
    _check_job_echo(lines[:start], source[0])
    initial = _parse_fallback_structure(lines[: start + 3 + count])
    if (
        initial is None
        or len(initial) != count
        or not np.array_equal(initial.numbers, ref[:, 0])
        or not np.allclose(initial.cell.cellpar(), params, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Initial CRYSTAL cell or indexed species differ from input."
        )
    diff = initial.get_scaled_positions(wrap=False) - ref[:, 1:]
    if not np.allclose(diff - np.rint(diff), 0, atol=1e-8, rtol=0):
        raise ValueError(
            "Initial CRYSTAL coordinates differ from input at the printed indices."
        )
    atoms = _final_geometry(lines[end:])
    if atoms is None or not np.array_equal(atoms.numbers, initial.numbers):
        raise ValueError(
            "Missing or inconsistent final CRYSTAL indices or elements."
        )
    labels = [
        site_label(s, i // layers, i % layers, parents, layers)
        for i, s in enumerate(atoms.get_chemical_symbols())
    ]
    atoms.new_array(SITE_ID, np.array(labels))
    return atoms


def parse_z_L_from_stem(stem: str) -> tuple[float, float]:
    """Parse `_z` and `_L` tags from a structure stem.

    Args:
        stem: Structure filename stem.

    Returns:
        Tuple `(z, L)` in Angstrom, or `(nan, nan)` when tags are missing.
    """
    mz = re.search(r"_z(\d+)", stem)
    mL = re.search(r"_L(\d+)", stem)
    if not (mz and mL):
        return np.nan, np.nan
    z = float(mz.group(1)) / 10.0
    L = float(mL.group(1)) / 10.0
    return z, L


class Crystal:
    """Base CRYSTAL23 input-generation interface.

    The class converts CIF structures into CRYSTAL ``.d12`` files using P1
    symmetry and appends a user-defined CRYSTAL input block containing the chosen
    electronic-structure or optimization settings.

    Returns:
        None.
    """

    _stage = "screening"

    def __init__(self, post_block: str) -> None:
        """Initialize a CRYSTAL input generator.

        Args:
            post_block: CRYSTAL input text appended after the generated structural
                section. This typically contains basis-set, DFT, SHRINK, or geometry-
                optimization settings.
        """
        self._post_block = post_block

    @property
    def _provenance(self) -> dict[str, object]:
        return {
            "route": "CRYSTAL23",
            "calculator": "CRYSTAL23",
            "settings": {"post_block": self._post_block.strip()},
        }

    def _check_job_settings(self, job: Path) -> str:
        """Compare the actual submitted level of theory with the requested one."""
        lines, parents, layers = _identified_job(job)
        if (
            "\n".join(lines[6 + parents * layers :])
            != self._post_block.strip()
        ):
            raise ValueError(
                f"Incompatible calculator settings in {job}. Use a fresh calculation directory."
            )

        return lines[0]

    def _check_jobs(self, root: Path, stage: str) -> None:
        _check_stage(root, stage, self._provenance)
        if stage == "optimization":
            for table in root.glob("*_opt_energies.csv"):
                _validate_energy_csv(
                    table,
                    "structure",
                    "stacking_mode",
                    *_CRYSTAL_STATUS_FIELDS,
                )
        for mode in ("incl", "serr"):
            folder = root / mode
            for job in (*folder.glob("*.d12"), *folder.glob("*/*.d12")):
                title = self._check_job_settings(job)
                out = job.with_suffix(".out")
                if out.is_file():
                    text = out.read_text(errors="ignore")
                    if (
                        "CLSTACK1 " in text
                        or "TOTAL ENERGY + DISP + GCP" in text
                    ):
                        _check_job_echo(text.splitlines(), title)
            for out in (*folder.glob("*.out"), *folder.glob("*/*.out")):
                if (
                    not out.name.lower().startswith("slurm")
                    and (out.parent == folder or out.stem == out.parent.name)
                    and not out.with_suffix(".d12").is_file()
                ):
                    raise ValueError(
                        f"Original CRYSTAL .d12 required for {out}."
                    )

    def _job_input(
        self,
        cif_path: Path,
        out_path: Path,
        target_layers: int | None,
        *,
        require_identity: bool = False,
    ) -> str:
        """Prepare one input and reject an incompatible existing job before publication."""
        atoms = read_sites(cif_path, p1=True, required=require_identity)
        if target_layers is not None:
            atoms = prepare_opt_layers(atoms, target_layers)
        labels = atoms.arrays.get(SITE_ID)
        if labels is not None:
            index = site_map(labels, atoms.get_chemical_symbols())
            atoms = atoms[index.ravel()]
        out = [
            "CRYSTAL",
            "0 0 0",
            "1",
            " ".join(f"{x:.6f}" for x in atoms.cell.cellpar()),
            str(len(atoms)),
        ]
        for z, (x, y, fz) in zip(
            atoms.numbers, atoms.get_scaled_positions(wrap=False), strict=True
        ):
            out.append(f"{z} {x:.9f} {y:.9f} {fz:.9f}")
        if self._post_block.strip():
            out.extend(self._post_block.strip().splitlines())
        title = (
            _job_title(index.shape[0], index.shape[1], out)
            if labels is not None
            else cif_path.stem
        )
        content = "\n".join([title, *out]) + "\n"
        if out_path.exists():
            if out_path.read_text() != content:
                raise ValueError(
                    f"{out_path}: incompatible existing CRYSTAL input. Use a fresh calculation directory."
                )
        elif out_path.with_suffix(".out").exists():
            raise ValueError(
                f"Missing original input for {out_path.with_suffix('.out')}."
            )
        return content

    def run(
        self,
        input_folder: str,
        output_folder: str | None = None,
    ) -> None:
        """Convert all CIF structures in one folder into CRYSTAL input files.

        Each CIF is written to a structure-specific subfolder containing one ``.d12``
        input file.

        Args:
            input_folder: Folder containing CIF structures.
            output_folder: Optional destination folder for generated CRYSTAL inputs.
                Defaults to ``input_folder``.

        Raises:
            FileNotFoundError: If ``input_folder`` does not exist.
        """
        target = Path(output_folder or input_folder)
        root = target.parent if target.name in {"incl", "serr"} else target
        self._prepare_jobs(root, [(Path(input_folder), target, None)])

    def _prepare_jobs(
        self, root: Path, folders: list[tuple[Path, Path, int | None]]
    ) -> None:
        """Validate existing jobs in all requested modes before writing any input."""
        self._check_jobs(root, self._stage)
        pending: dict[Path, str] = {}
        for source, target, layers in folders:
            if not source.is_dir():
                raise FileNotFoundError(f"Input folder not found: {source}")
            cifs = sorted(source.glob("*.cif"))
            stems = {cif.stem for cif in cifs}
            for job in target.glob("*/*.d12"):
                if job.stem not in stems:
                    raise ValueError(
                        f"Stale CRYSTAL job {job}. Use a fresh calculation directory."
                    )
            for cif in cifs:
                path = target / cif.stem / f"{cif.stem}.d12"
                try:
                    content = self._job_input(cif, path, layers)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid CRYSTAL input {cif}: {exc}"
                    ) from exc
                except Exception as exc:
                    _warn(
                        f"CRYSTAL conversion failed for {cif}: {exc}",
                        notebook_message=f"{cif.name}: CRYSTAL conversion failed. {exc}",
                    )
                    continue
                if not path.exists():
                    pending[path] = content
        if pending:
            _check_stage(root, self._stage, self._provenance, record=True)
            for path, content in pending.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as handle:
                    handle.write(content)

    def generate_input(
        self,
        cof_name: str,
        mode: str,
        input_base_folder: str | None = None,
        output_base_folder: str | None = None,
    ) -> None:
        """Generate CRYSTAL single-point inputs for selected stacking mode(s).

        By default, structures are read from the generated ILD/ILS matrix and CRYSTAL
        jobs are isolated in a subdirectory per structure beside its matrix CIF.

        Args:
            cof_name: COF name used for workflow folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
            input_base_folder: Optional input base-folder override. Defaults to
                ``{cof_name}/2_{cof_name}_matrix``.
            output_base_folder: Optional output base-folder override. Defaults to
                ``{cof_name}/2_{cof_name}_matrix``.

        Raises:
            ValueError: If ``mode`` is invalid.
        """
        mode_lower = mode.lower()
        if mode_lower not in {"incl", "serr", "both"}:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")

        mode_tags = ["serr", "incl"] if mode_lower == "both" else [mode_lower]
        input_base_folder_used = (
            input_base_folder or f"{cof_name}/2_{cof_name}_matrix"
        )
        output_base_folder_used = (
            output_base_folder or f"{cof_name}/2_{cof_name}_matrix"
        )

        root = Path(output_base_folder_used)
        if output_base_folder is None:
            _check_stage(
                Path(cof_name) / f"3_{cof_name}_landscape",
                "screening",
                self._provenance,
            )
        self._prepare_jobs(
            root,
            [
                (Path(input_base_folder_used) / tag, root / tag, None)
                for tag in mode_tags
            ],
        )


class CrystalSP(Crystal):
    """Generate and parse CRYSTAL single-point calculations.

    ``CrystalSP`` prepares CRYSTAL single-point input files and extracts converged
    total energies from completed CRYSTAL output files. Energies are converted from
    Hartree to electronvolts and written in the same CSV format used by the
    stacking-landscape workflow.

    Returns:
        None.
    """

    def _extract_energy_au(self, text: str) -> float | None:
        """Extract final converged total energy from CRYSTAL output text.

        Args:
            text: Full `.out` text content.

        Returns:
            Converged energy in Hartree, or `None` when not found.
        """
        lines = text.splitlines()
        if len(lines) < 2:
            return None
        if "TELAPSE" not in lines[-2]:
            return None

        energy_label = "TOTAL ENERGY + DISP + GCP (AU)"
        num_re = re.compile(r"([-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?)")
        last_val: float | None = None

        for i, line in enumerate(lines):
            if energy_label in line:
                tail = line.split(energy_label, 1)[1]
                m = num_re.search(tail)
                if m:
                    last_val = float(m.group(1))
                elif i + 1 < len(lines):
                    m2 = num_re.search(lines[i + 1])
                    if m2:
                        last_val = float(m2.group(1))

        return last_val

    def __init__(
        self,
        basisset: str = "SOLDEF2MSVP",
        functional: str = "HSESOL3C",
        shrink: str = "2 2 8",
        post_block: str | None = None,
    ) -> None:
        """Configure CRYSTAL single-point calculation settings.

        Args:
            basisset: CRYSTAL basis-set keyword. Defaults to ``"SOLDEF2MSVP"``.
            functional: CRYSTAL density-functional keyword. Defaults to
                ``"HSESOL3C"``.
            shrink: CRYSTAL SHRINK-grid specification. Defaults to ``"2 2 8"``.
            post_block: Optional complete CRYSTAL input-tail override. Defaults to
                ``None``, which generates the basis-set, DFT, and SHRINK sections from
                the supplied settings.
        """
        if post_block is None:
            post_block = f"""BASISSET
{basisset}
DFT
{functional}
END
SHRINK
0 8
{shrink}
END"""
        super().__init__(post_block=post_block)

    def read(
        self,
        input_folder: str,
        output_csv_dir: str | None = None,
        output_filename_suffix: str = "",
        *,
        cof_name: str | None = None,
    ) -> Path:
        """Extract converged CRYSTAL single-point energies from one folder.

        Valid CRYSTAL output files are parsed, total energies are converted from
        Hartree to electronvolts, and relative energies are calculated with respect to
        the lowest successfully parsed structure.

        Args:
            input_folder: Folder containing CRYSTAL output files.
            output_csv_dir: Optional output directory for the generated energy CSV.
                Defaults to ``{cof_name}/3_{cof_name}_landscape``.
            output_filename_suffix: Optional custom filename suffix. The common workflow uses none.
            cof_name: Explicit workflow name for nonstandard input locations.

        Returns:
            Path to the generated single-point energy CSV.

        Raises:
            FileNotFoundError: If no valid CRYSTAL output files are found.
        """
        if output_filename_suffix.endswith("_dft") or any(
            sep in output_filename_suffix for sep in ("/", "\\")
        ):
            raise ValueError(
                "Use a custom filename suffix without a path separator or the historical _dft ending."
            )
        input_path = Path(input_folder)
        folder_tag = input_path.name
        mode_tag = folder_tag

        if cof_name is None:
            cof_name = folder_tag
            if input_path.parent.name.endswith("_matrix"):
                cof_name = input_path.parents[1].name
            elif input_path.parent.name:
                cof_name = input_path.parent.name

        out_files: list[Path] = []
        for out_path in sorted(input_path.rglob("*.out")):
            if out_path.name.lower().startswith("slurm"):
                continue
            if out_path.parent == input_path:
                out_files.append(out_path)
                continue
            if out_path.stem == out_path.parent.name:
                out_files.append(out_path)

        if not out_files:
            raise FileNotFoundError(
                f"No valid .out files found in: {input_path.resolve()} (expected system_name.out)"
            )

        csv_dir = Path(output_csv_dir or f"{cof_name}/3_{cof_name}_landscape")

        energies_csv_path = (
            csv_dir
            / f"{cof_name}_sp_energies_{mode_tag}{output_filename_suffix}.csv"
        )

        _validate_energy_csv(energies_csv_path, "structure", "z", "L")
        self._check_jobs(input_path.parent, "screening")
        for tag in {mode_tag, "incl", "serr"}:
            _validate_energy_csv(
                csv_dir / f"{cof_name}_sp_energies_{tag}.csv",
                "structure",
                "z",
                "L",
            )
        _check_stage(csv_dir, "screening", self._provenance)
        rows = []
        failed = []
        for out_path in out_files:
            try:
                text = out_path.read_text(errors="ignore")
                energy_au = self._extract_energy_au(text)
                if energy_au is None:
                    raise ValueError("Energy not found in output")
            except Exception as exc:
                failed.append((str(out_path), repr(exc)))
                continue
            self._check_job_settings(out_path.with_suffix(".d12"))
            z, L = parse_z_L_from_stem(out_path.stem)
            rows.append(
                {
                    "structure": out_path.stem,
                    "z": z,
                    "L": L,
                    "n_atoms": _job_atom_count(out_path, text),
                    "energy_eV": energy_au * HARTREE_TO_EV,
                }
            )

        if not rows:
            raise RuntimeError(
                f"No successful CRYSTAL energies in {input_path}; first failure: {failed[0]}"
            )
        df = pd.DataFrame(rows).sort_values("structure").reset_index(drop=True)
        _normalize_energies(df)
        if failed and energies_csv_path.exists():
            raise RuntimeError(
                f"Incomplete CRYSTAL results; keeping existing {energies_csv_path}. First failure: {failed[0]}"
            )
        _check_stage(csv_dir, "screening", self._provenance, record=True)
        df.to_csv(energies_csv_path, index=False)

        if failed:
            print("\nFailed files (first 10):")
            for p, err in failed[:10]:
                print(" -", p)
                print("   ", err)
            print("Total failed:", len(failed))

        return energies_csv_path

    def read_output(
        self,
        cof_name: str,
        mode: str,
        output_base_folder: str | None = None,
        input_base_folder: str | None = None,
    ) -> list[Path]:
        """Extract CRYSTAL single-point energies for selected stacking mode(s).

        The method processes ``serr`` and/or ``incl`` output folders and writes
        mode-specific energy CSV files for subsequent
        landscape generation.

        Args:
            cof_name: COF name used for folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
            output_base_folder: Optional output directory for generated CSV files.
                Defaults to ``{cof_name}/3_{cof_name}_landscape``.
            input_base_folder: Optional base folder containing ``{mode}``
                subfolders. Defaults to ``{cof_name}/2_{cof_name}_matrix``.

        Returns:
            List of generated energy-CSV paths.
        """
        from .ild_ils_utils import get_mode_folders

        input_base_used = (
            input_base_folder or f"{cof_name}/2_{cof_name}_matrix"
        )
        csv_paths: list[Path] = []
        for folder in get_mode_folders(cof_name, mode):
            mode_tag = Path(folder).name
            csv_paths.append(
                self.read(
                    input_folder=f"{input_base_used}/{mode_tag}",
                    output_csv_dir=output_base_folder,
                    cof_name=cof_name,
                )
            )
        return csv_paths


@dataclass
class _OptimizationResult:
    """The CRYSTAL geometry outcome and the independent program exit."""

    optimization_status: str
    stop_reason: str
    program_status: str
    energy: float | None = None
    atoms: Atoms | None = None


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
_POINT = re.compile(
    r"^\s*(?:COORDINATE AND CELL|COORDINATE|CELL|GEOMETRY) OPTIMIZATION - POINT\s+(\d+)\s*$",
    re.MULTILINE,
)
_END = re.compile(
    rf"^\s*\* OPT END - (CONVERGED|FAILED)\s*\* E\(AU\):\s*({_NUMBER})\s+POINTS\s+(\d+)\s+\*\s*$",
    re.MULTILINE,
)
_TIMING = rf"T+\s+END\s+TELAPSE\s+{_NUMBER}\s+TCPU\s+{_NUMBER}"
_DATE = r"E+\s+TERMINATION\s+DATE\s+\d{1,2}\s+\d{1,2}\s+\d{4}\s+TIME\s+\d{1,2}:\d{2}:\d{2}(?:\.\d+)?"
_SCF_FAILURE = "SCF FAILED - OPTGEOM STOP"
_GEOMETRY_FAILURE = "ERROR **** f90main **** GEOMETRY OPTIMIZATION FAILED"


def _opt_outcome(
    block: str, point: int, verdict: str, program: str, limits: set[int]
) -> tuple[str, str]:
    """Interpret only the convergence tests at the terminal optimization point."""
    checks = re.findall(
        rf"^[ \t]*(MAX GRADIENT|RMS GRADIENT|MAX DISPLAC\.|RMS DISPLAC\.)\s+{_NUMBER}\s+THRESHOLD\s+{_NUMBER}\s+CONVERGED (YES|NO)[ \t]*$",
        block,
        re.MULTILINE,
    )
    gradients = [("MAX GRADIENT", "YES"), ("RMS GRADIENT", "YES")]
    labels = ["MAX GRADIENT", "RMS GRADIENT", "MAX DISPLAC.", "RMS DISPLAC."]
    tests = re.findall(
        r"CONVERGENCE TESTS (SATISFIED|NOT SATISFIED|UNSATISFIED) AFTER\s+(\d+) ENERGY AND GRADIENT CALCULATIONS",
        block,
    )
    outcome_at = block.find("CONVERGENCE TESTS ")
    if outcome_at != -1 and "THRESHOLD" in block[outcome_at:]:
        return "unknown", "convergence summary precedes the terminal tests"
    satisfied = tests == [("SATISFIED", str(point))]
    stagnation = "NO CHANGE IN ENERGY FOR" in block
    if verdict == "CONVERGED" and program == "completed":
        if stagnation:
            if (
                block.index("NO CHANGE IN ENERGY FOR") < outcome_at
                and re.search(
                    r"CONVERGENCE ON GRADIENT - NO CHANGE IN ENERGY FOR\s+2 STEPS",
                    block,
                )
                and checks == gradients
                and satisfied
            ):
                return "unconverged", "energy_stagnation"
        elif checks == [(key, "YES") for key in labels] and satisfied:
            return "converged", "four_tests"
        elif (
            point == 1
            and checks == gradients
            and not tests
            and re.search(
                r"CONVERGENCE ON GRADIENTS SATISFIED AFTER THE FIRST OPTIMIZATION CYCLE\s+GEOMETRY OPTIMIZATION STOPPED",
                block,
            )
        ):
            return "converged", "first_point_gradient"
    if (
        verdict == "FAILED"
        and program == "failed"
        and not stagnation
        and limits == {point}
        and tests == [("UNSATISFIED", str(point))]
        and [key for key, _ in checks] == labels
        and any(v == "NO" for _, v in checks)
    ):
        return "unconverged", "max_geometry_cycles"
    return "unknown", "unsupported or contradictory terminal convergence tests"


def _printed_energies_agree(left: str, right: str) -> bool:
    """Check overlap of the two rounding intervals printed by CRYSTAL."""
    a, b = Decimal(left), Decimal(right)
    half_width = (
        Decimal(1).scaleb(int(a.as_tuple().exponent))
        + Decimal(1).scaleb(int(b.as_tuple().exponent))
    ) / 2
    return abs(a - b) <= half_width


def _terminal_optimization(
    text: str, job: Path | None = None
) -> _OptimizationResult:
    """Read the terminal point, its geometry and its exit as one result."""
    text = text.rstrip()
    tail = text.rsplit("\n", 2)[-2:]
    errors = re.findall(r"^[ \t]*ERROR \*{4} [^\n]+", text, re.MULTILINE)
    err_footer = re.fullmatch(
        rf"T+\s+ERR\s+TELAPSE\s+{_NUMBER}\s+TCPU\s+{_NUMBER}", tail[-1].strip()
    )
    if errors or err_footer:
        program = "failed"
    elif (
        len(tail) == 2
        and re.fullmatch(_TIMING, tail[0].strip())
        and re.fullmatch(_DATE, tail[1].strip())
    ):
        program = "completed"
    else:
        program = "incomplete"

    def unknown(reason: str) -> _OptimizationResult:
        return _OptimizationResult("unknown", reason, program)

    if _SCF_FAILURE in text or "SCF ENDED - TOO MANY CYCLES" in text:
        return unknown("SCF failure")
    if program == "incomplete":
        return unknown("missing terminal program footer")
    # A wrapper may append another invocation to the same file. Never combine them.
    if re.search(
        r"(?m)^[ \t]*(?:E+ TERMINATION\s+DATE|T+\s+ERR\s+TELAPSE)",
        text.rpartition("\n")[0],
    ):
        return unknown("multiple or contradictory program exits")
    if program == "failed" and not (
        len(errors) == 1
        and errors[0].strip() == _GEOMETRY_FAILURE
        and err_footer
    ):
        return unknown("unverified abnormal program termination")

    ends = list(_END.finditer(text))
    if len(ends) != 1 or text.count("OPT END -") != 1:
        return unknown("missing or ambiguous terminal OPT END")
    end = ends[0]
    verdict, energy, point_text = end.groups()
    if not np.isfinite(float(energy)):
        return unknown("non-finite terminal energy")
    point = int(point_text)
    before, after = text[: end.start()], text[end.end() :]
    points = list(_POINT.finditer(before))
    if not points or int(points[-1][1]) != point or point < 1:
        return unknown(
            "OPT END point differs from the terminal optimization point"
        )
    block = before[points[-1].end() :]
    if (
        "STEP REJECTED" in block
        or "FINALRUN OPTION: RE-STARTING OPTIMIZATION" in block
        or re.search(
            r"OPTIMIZATION - POINT|FINALRUN OPTION:|TOTAL ENERGY|SCF ENDED",
            after,
        )
        or after.count("FINAL OPTIMIZED GEOMETRY") != 1
        or "FINAL OPTIMIZED GEOMETRY" in before
    ):
        return unknown(
            "unverified or superseded terminal energy-geometry pair"
        )
    if (
        program == "failed"
        and _GEOMETRY_FAILURE
        not in after.split("FINAL OPTIMIZED GEOMETRY", 1)[1]
    ):
        return unknown("geometry error outside the terminal outcome")
    limits = {
        int(n)
        for n in re.findall(r"MAXIMUM ALLOWED NUMBER OF STEPS\s+(\d+)", before)
    }
    status, reason = _opt_outcome(block, point, verdict, program, limits)
    if status == "unknown":
        return unknown(reason)

    # At point one the SCF energy precedes the dispersion/GCP-corrected total.
    # Use the latter solely as a cross-check, never as the optimization result.
    label = (
        r"TOTAL ENERGY \+ DISP \+ GCP \(AU\)"
        if "TOTAL ENERGY + DISP + GCP" in block
        else r"TOTAL ENERGY\(DFT\)\(AU\)\(\s*\d+\)"
    )
    step_energy = re.findall(
        rf"^[ \t]*{label}[ \t]+({_NUMBER})(?=\s|$)", block, re.MULTILINE
    )
    if ("TOTAL ENERGY" in block and len(step_energy) != 1) or (
        step_energy and not _printed_energies_agree(energy, step_energy[0])
    ):
        return unknown(
            "terminal point energy differs from OPT END or is ambiguous"
        )
    final_lines = after.split("FINAL OPTIMIZED GEOMETRY", 1)[1].splitlines()
    try:
        atoms = (
            _extract_identified_geometry(text.splitlines(), job)
            if job is not None
            else _final_geometry(final_lines)
        )
        point_lines = block.splitlines()
        if (
            point == 1
            and len(points) == 1
            and "LATTICE PARAMETERS (ANGSTROMS AND DEGREES)" not in block
        ):
            point_lines = before[: points[0].start()].splitlines()
        reference = _parse_fallback_structure(point_lines)
        if atoms is None or reference is None:
            return unknown("missing terminal point or final geometry")
        _check_same_geometry(reference, atoms)
    except (IndexError, ValueError) as exc:
        return unknown(str(exc))
    return _OptimizationResult(status, reason, program, float(energy), atoms)


class CrystalOpt(Crystal):
    """Generate and parse CRYSTAL geometry optimizations.

    ``CrystalOpt`` prepares CRYSTAL geometry-optimization input files, extracts
    verified terminal energies and CIFs, and reports geometry convergence and
    program termination independently.

    Optimisation energies are normalised by the verified atom count in the
    matching submitted CLSTACK1 geometry.

    Returns:
        None.
    """

    _stage = "optimization"

    def _extract_energy_au(self, text: str) -> float | None:
        """Return the verified terminal OPT END energy, including eligible nonconverged results."""
        return _terminal_optimization(text).energy

    def _read_result(self, out: Path) -> tuple[Atoms, dict[str, str | float]]:
        """Authenticate the job and require an eligible terminal energy and structure."""
        job = out.with_suffix(".d12")
        title = self._check_job_settings(job)
        text = out.read_text(errors="replace")
        _check_job_echo(text.splitlines(), title)
        result = _terminal_optimization(text, job)
        if result.energy is None or result.atoms is None:
            raise ValueError(
                f"{out}: {result.optimization_status} ({result.program_status}): {result.stop_reason}"
            )
        return result.atoms, {
            "structure": out.stem,
            "n_atoms": len(result.atoms),
            "energy_eV": result.energy * HARTREE_TO_EV,
            "optimization_status": result.optimization_status,
            "stop_reason": result.stop_reason,
            "program_status": result.program_status,
        }

    def __init__(
        self,
        basisset: str = "SOLDEF2MSVP",
        functional: str = "HSESOL3C",
        shrink: str = "2 2 8",
        maxtradius: str = "0.5",
        post_block: str | None = None,
    ) -> None:
        """Configure CRYSTAL geometry-optimization settings.

        Args:
            basisset: CRYSTAL basis-set keyword. Defaults to ``"SOLDEF2MSVP"``.
            functional: CRYSTAL density-functional keyword. Defaults to
                ``"HSESOL3C"``.
            shrink: CRYSTAL SHRINK-grid specification. Defaults to ``"2 2 8"``.
            maxtradius: ``MAXTRADIUS`` value used in the ``OPTGEOM`` block.
                Defaults to ``"0.5"``.
            post_block: Optional complete CRYSTAL input-tail override. Defaults to
                ``None``, which generates the optimization, basis-set, DFT, and SHRINK
                sections from the supplied settings.
        """
        if post_block is None:
            post_block = f"""OPTGEOM
MAXTRADIUS
{maxtradius}
ENDOPT
BASISSET
{basisset}
DFT
{functional}
END
SHRINK
0 8
{shrink}
END"""
        super().__init__(post_block=post_block)

    def _refinement_jobs(self, root: Path) -> dict[Path, Path]:
        """Resolve candidates by filename and protect existing standalone results."""
        source, jobs, optimized = (
            root / "input",
            root / "jobs",
            root / "optimized",
        )
        if not source.is_dir():
            raise FileNotFoundError(
                f"Missing refinement input folder: {source}"
            )
        if (
            len(
                {
                    p.resolve()
                    for p in (source, jobs, optimized, root / "analysis")
                }
            )
            != 4
        ):
            raise ValueError(
                "Refinement input, jobs, optimized and analysis folders must be distinct."
            )
        cifs = sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() == ".cif"
        )
        if not cifs:
            raise FileNotFoundError(
                f"No CIFs in refinement input folder: {source}"
            )
        if any(p.stem in {".", ".."} for p in cifs) or len(
            {p.stem.casefold() for p in cifs}
        ) != len(cifs):
            raise ValueError(
                "Refinement input filenames must have distinct job names."
            )
        paths = {cif: jobs / cif.stem / f"{cif.stem}.d12" for cif in cifs}
        submitted = set(paths.values())
        old_jobs = set(jobs.glob("*/*.d12"))
        outputs = {
            p.with_suffix(".d12")
            for p in jobs.glob("*/*.out")
            if p.stem == p.parent.name
        }
        products = {
            p.name for p in optimized.glob("*") if p.suffix.lower() == ".cif"
        }
        csv_path = root / "energies.csv"
        _check_stage(root, "optimization", self._provenance)
        if _read_provenance(root, "optimization") is None and (
            old_jobs or outputs or products or csv_path.exists()
        ):
            raise ValueError(
                f"Missing calculator provenance for existing refinement in {root}."
            )
        if (
            old_jobs - submitted
            or outputs - old_jobs
            or products - {p.name for p in cifs}
        ):
            raise ValueError(
                f"Stale or unmatched refinement jobs or CIFs in {root}. Use a fresh directory."
            )
        _validate_energy_csv(csv_path, "structure", *_CRYSTAL_STATUS_FIELDS)
        if csv_path.exists():
            saved = pd.read_csv(
                csv_path, dtype={"structure": str}, keep_default_na=False
            )
            saved_stems = set(saved.structure)
            if (
                set(saved.columns)
                != {"structure", *_ENERGY_FIELDS, *_CRYSTAL_STATUS_FIELDS}
                or saved.structure.duplicated().any()
                or not saved_stems <= {c.stem for c in cifs}
            ):
                raise ValueError(
                    f"Incompatible existing refinement table: {csv_path}"
                )
            products.update(c.name for c in cifs if c.stem in saved_stems)
        if any(
            not job.is_file()
            for cif, job in paths.items()
            if cif.name in products
        ):
            raise ValueError(
                "Original CRYSTAL jobs are required for existing refinement results."
            )
        return paths

    def prepare_refinement(self, root: str | Path = "DFT") -> list[Path]:
        """Write one external CRYSTAL23 optimization job per identified CIF in root/input.

        Each jobs/<stem>/<stem>.d12 retains the supplied layer count and the
        settings on this CrystalOpt instance. Returns the input paths in filename
        order. Identical jobs are reused. No external calculation is submitted.
        """
        base = Path(root)
        jobs = self._refinement_jobs(base)
        pending = {}
        for cif, job in jobs.items():
            content = self._job_input(cif, job, None, require_identity=True)
            out = job.with_suffix(".out")
            if out.is_file():
                _check_job_echo(
                    out.read_text(errors="replace").splitlines(),
                    content.splitlines()[0],
                )
            if not job.exists():
                pending[job] = content
        _check_stage(base, "optimization", self._provenance, record=True)
        for job, content in pending.items():
            job.parent.mkdir(parents=True, exist_ok=True)
            with job.open("x") as handle:
                handle.write(content)
        return list(jobs.values())

    def read_refinement(self, root: str | Path = "DFT") -> Path:
        """Publish authenticated final CIFs in optimized/ and return the energies.csv path.

        Every input candidate must have a matching completed external job.
        Relative energies reference the lowest eV/atom across all candidates.
        A partial or incompatible batch leaves previous results untouched.
        """
        base = Path(root)
        jobs = self._refinement_jobs(base)
        destination = base / "optimized"
        csv_path = base / "energies.csv"
        rows = []
        with TemporaryDirectory(dir=base) as work:
            staging = Path(work)
            for cif, job in jobs.items():
                out = job.with_suffix(".out")
                if not job.is_file() or not out.is_file():
                    raise FileNotFoundError(
                        f"Missing refinement input or output for {cif.name}: {job}, {out}"
                    )
                self._job_input(cif, job, None, require_identity=True)
                atoms, row = self._read_result(out)
                rows.append(row)
                staged = staging / cif.name
                write_sites(staged, atoms)
                existing = destination / cif.name
                if existing.exists() and existing.read_text(
                    encoding="latin-1"
                ) != staged.read_text(encoding="latin-1"):
                    raise ValueError(
                        f"Incompatible existing optimized CIF: {existing}. Use a fresh directory."
                    )

            table = pd.DataFrame(rows).set_index("structure")
            _normalize_energies(table)
            update_csv = True
            if csv_path.exists():
                previous = pd.read_csv(
                    csv_path,
                    dtype={"structure": str},
                    keep_default_na=False,
                    float_precision="round_trip",
                ).set_index("structure")
                # A new candidate may change the minimum, but old results must agree
                # when compared using the reference of the previous candidate set.
                same_candidates = table.loc[previous.index].copy()
                _normalize_energies(same_candidates)
                fields = [*_ENERGY_FIELDS, *_CRYSTAL_STATUS_FIELDS]
                if not np.array_equal(
                    previous[fields].to_numpy(),
                    same_candidates[fields].to_numpy(),
                ):
                    raise ValueError(
                        f"Incompatible existing refinement energies: {csv_path}. Use a fresh directory."
                    )
                update_csv = len(previous) != len(table)
            if update_csv:
                table.to_csv(
                    staging / "energies.csv",
                    columns=[*_ENERGY_FIELDS, *_CRYSTAL_STATUS_FIELDS],
                )
            destination.mkdir(exist_ok=True)
            for cif in jobs:
                if not (destination / cif.name).exists():
                    (staging / cif.name).replace(destination / cif.name)
            if update_csv:
                (staging / "energies.csv").replace(csv_path)
        return csv_path

    def generate_input(
        self,
        cof_name: str,
        mode: str,
        input_base_folder: str | None = None,
        output_base_folder: str | None = None,
        *,
        opt_layers_inclined: int = 2,
        opt_layers_serrated: int = 2,
    ) -> None:
        """Generate CRYSTAL geometry-optimization inputs for selected structures.

        By default, selected structures are read from the landscape-selection folders
        and CRYSTAL optimization inputs are written to ``serr`` and/or
        ``incl`` subfolders of the normal optimization stage.

        Args:
            cof_name: COF name used for folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
            input_base_folder: Optional input base-folder override. Defaults to
                ``{cof_name}/3_{cof_name}_landscape/selection``.
            output_base_folder: Optional output base-folder override. Defaults to
                ``{cof_name}/4_{cof_name}_optimization``.
            opt_layers_inclined: Positive target layer count (default two).
            opt_layers_serrated: Positive even target layer count (default two).
        """
        from .ild_ils_utils import get_mode_folders

        if input_base_folder is None:
            input_base_folder = f"{cof_name}/3_{cof_name}_landscape/selection"
        if output_base_folder is None:
            output_base_folder = f"{cof_name}/4_{cof_name}_optimization"

        counts = optimization_layer_counts(
            opt_layers_inclined, opt_layers_serrated
        )
        modes = [
            Path(folder).name for folder in get_mode_folders(cof_name, mode)
        ]
        root = Path(output_base_folder)
        for tag in modes:
            for cif in (root / tag).glob("*.cif"):
                check_existing_layers(cif, counts[tag])
        self._prepare_jobs(
            root,
            [
                (Path(input_base_folder) / tag, root / tag, counts[tag])
                for tag in modes
            ],
        )

    def read(
        self,
        input_folder: str,
        output_csv_dir: str | None = None,
    ) -> Path:
        """Extract optimized CRYSTAL energies from one output folder.

        Converged total energies are converted from Hartree to electronvolts and
        reported per atom using the verified count in each matching CLSTACK1 job.

        Args:
            input_folder: Folder containing CRYSTAL optimization output files.
            output_csv_dir: Optional destination directory for the optimization-energy
                CSV. Defaults to ``{cof_name}/4_{cof_name}_optimization``.

        Returns:
            Path to ``{cof_name}_opt_energies.csv``.

        Raises:
            FileNotFoundError: If no valid CRYSTAL output files are found.
        """
        input_path = Path(input_folder)
        folder_tag = input_path.name
        mode_tag = folder_tag

        cof_name = folder_tag
        if input_path.parent.name.endswith(
            ("_final_structures", "_optimization")
        ):
            cof_name = input_path.parents[1].name
        elif input_path.parent.name:
            cof_name = input_path.parent.name

        out_files = self._collect_out_files([input_path])

        if not out_files:
            raise FileNotFoundError(
                f"No valid .out files found in: {input_path.resolve()} (expected system_name.out)"
            )

        csv_dir = Path(
            output_csv_dir or f"{cof_name}/4_{cof_name}_optimization"
        )

        energies_csv_path = _opt_energy_path(csv_dir, cof_name)
        _validate_energy_csv(
            energies_csv_path,
            "structure",
            "stacking_mode",
            *_CRYSTAL_STATUS_FIELDS,
        )

        self._check_jobs(input_path.parent, "optimization")
        _check_stage(csv_dir, "optimization", self._provenance)
        rows: list[dict[str, str | float]] = []
        failed = []
        for out_path in out_files:
            try:
                _, row = self._read_result(out_path)
            except Exception as exc:
                failed.append((str(out_path), repr(exc)))
                continue
            rows.append({**row, "stacking_mode": mode_tag})

        if not rows:
            raise RuntimeError(
                f"No successful CRYSTAL energies in {input_path}; first failure: {failed[0]}"
            )
        self._write_energy_table(
            energies_csv_path, pd.DataFrame(rows), [mode_tag], failed
        )
        if failed:
            print("\nFailed files (first 10):")
            for p, err in failed[:10]:
                print(" -", p)
                print("   ", err)
            print("Total failed:", len(failed))

        return energies_csv_path

    def _collect_out_files(self, input_paths: list[Path]) -> list[Path]:
        """Collect valid CRYSTAL .out files from one or more folders.

        Args:
            input_paths: List of folders to search.

        Returns:
            Sorted list of valid .out files.
        """
        out_files: list[Path] = []
        for input_path in input_paths:
            for out_path in sorted(input_path.rglob("*.out")):
                if out_path.name.lower().startswith("slurm"):
                    continue
                if out_path.parent == input_path:
                    out_files.append(out_path)
                    continue
                if out_path.stem == out_path.parent.name:
                    out_files.append(out_path)
        return out_files

    def read_output(
        self,
        cof_name: str,
        mode: str,
        output_base_folder: str | None = None,
        input_base_folder: str | None = None,
    ) -> list[Path]:
        """Extract CRYSTAL optimization energies for selected stacking mode(s).

        The method reads completed ``serr`` and/or ``incl`` calculations,
        combines their per-atom energies into one CSV, and preserves rows belonging to
        an unprocessed stacking mode when only one mode is rerun.

        Args:
            cof_name: COF name used for folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
            output_base_folder: Optional destination directory for the combined energy
                CSV. Defaults to ``{cof_name}/4_{cof_name}_optimization``.
            input_base_folder: Optional base folder containing ``{mode}``
                subfolders. Defaults to ``{cof_name}/4_{cof_name}_optimization``.

        Returns:
            One-element list containing the path to
            ``{cof_name}_opt_energies.csv``.

        Raises:
            FileNotFoundError: If no valid CRYSTAL output files are found.
        """
        from .ild_ils_utils import get_mode_folders

        if input_base_folder is None:
            input_base_folder = f"{cof_name}/4_{cof_name}_optimization"
        mode_tags = [
            Path(folder).name for folder in get_mode_folders(cof_name, mode)
        ]
        input_paths = [
            Path(f"{input_base_folder}/{mode_tag}") for mode_tag in mode_tags
        ]
        jobs: list[tuple[str, Path]] = []
        for mode_tag, folder in zip(mode_tags, input_paths, strict=True):
            files = self._collect_out_files([folder])
            if not files:
                raise FileNotFoundError(
                    f"No valid .out files found in: {folder}"
                )
            jobs.extend((mode_tag, file) for file in files)

        csv_dir = Path(
            output_base_folder or f"{cof_name}/4_{cof_name}_optimization"
        )
        energies_csv_path = _opt_energy_path(csv_dir, cof_name)
        _validate_energy_csv(
            energies_csv_path,
            "structure",
            "stacking_mode",
            *_CRYSTAL_STATUS_FIELDS,
        )

        self._check_jobs(Path(input_base_folder), "optimization")
        _check_stage(csv_dir, "optimization", self._provenance)
        rows: list[dict[str, str | float]] = []
        failed = []
        for mode_tag, out_path in jobs:
            try:
                _, row = self._read_result(out_path)
            except Exception as exc:
                failed.append((str(out_path), repr(exc)))
                continue
            rows.append({**row, "stacking_mode": mode_tag})

        if not rows:
            raise RuntimeError(
                f"No successful CRYSTAL energies in {input_base_folder}; first failure: {failed[0]}"
            )
        self._write_energy_table(
            energies_csv_path, pd.DataFrame(rows), mode_tags, failed
        )

        if failed:
            print("\nFailed files (first 10):")
            for p, err in failed[:10]:
                print(" -", p)
                print("   ", err)
            print("Total failed:", len(failed))

        return [energies_csv_path]

    def _write_energy_table(
        self,
        path: Path,
        new: pd.DataFrame,
        modes: list[str],
        failed: list[tuple[str, str]],
    ) -> None:
        """Refresh requested modes and keep the previous table on partial failure."""
        if path.exists():
            if failed:
                raise RuntimeError(
                    f"Incomplete CRYSTAL results; keeping existing {path}. First failure: {failed[0]}"
                )
            previous = pd.read_csv(path, float_precision="round_trip")
            preserved = previous[~previous["stacking_mode"].isin(modes)]
            if not preserved.empty:
                new = pd.concat([new, preserved], ignore_index=True)
        new = new.sort_values(["stacking_mode", "structure"])
        _normalize_energies(new)
        _check_stage(
            path.parent, "optimization", self._provenance, record=True
        )
        new.to_csv(
            path,
            index=False,
            columns=[
                "structure",
                "stacking_mode",
                *_ENERGY_FIELDS,
                *_CRYSTAL_STATUS_FIELDS,
            ],
        )

    def extract_structures(
        self,
        input_folder: str,
        output_folder: str | None = None,
    ) -> list[Path]:
        """Extract optimized structures from CRYSTAL output files.

        The original identified .d12 and matching initial and final numbered
        P1 geometry tables are required. The final structure is reconstructed from the CRYSTAL geometry
        information and written as a CIF file. A secondary parser is used when the
        primary ``DIRECT LATTICE`` / ``PRIMITIVE CELL`` representation is unavailable.

        Args:
            input_folder: Folder containing CRYSTAL optimization output files.
            output_folder: Optional destination folder for generated CIF structures.
                Defaults to the corresponding CRYSTAL output directory.

        Returns:
            List of generated CIF paths.

        Raises:
            FileNotFoundError: If the input folder is missing or contains no valid
                CRYSTAL output files.
            ValueError: If the submitted geometry, atom indices, or their stacking
                identities cannot be verified against the output.
        """
        source = Path(input_folder)
        return self._extract_folders(
            [(source, Path(output_folder) if output_folder else source)]
        )

    def _extract_folders(self, folders: list[tuple[Path, Path]]) -> list[Path]:
        """Validate all requested modes before publishing any of their CIFs."""
        pending: dict[Path, Atoms] = {}
        for input_path, out_dir in folders:
            if not input_path.exists():
                raise FileNotFoundError(
                    f"Input folder not found: {input_path}"
                )
            out_files = self._collect_out_files([input_path])
            if not out_files:
                raise FileNotFoundError(
                    f"No valid .out files found in: {input_path.resolve()} (expected system_name.out)"
                )

            root = (
                out_dir.parent if out_dir.name in {"incl", "serr"} else out_dir
            )
            if input_path.name in {"incl", "serr"}:
                self._check_jobs(input_path.parent, "optimization")
            _check_stage(
                root,
                "optimization",
                self._provenance,
                flat_cifs=root == out_dir,
            )
            for out_path in out_files:
                structure, _ = self._read_result(out_path)

                out_cif = out_dir / f"{out_path.stem}.cif"
                check_existing_layers(out_cif, layer_count(structure))
                if (
                    out_cif.parent == input_path
                    and out_cif.exists()
                    and root == out_dir
                    and (
                        input_path / out_path.stem / (out_path.stem + ".d12")
                    ).is_file()
                ):
                    raise ValueError(
                        f"Cannot replace a possible input CIF at {out_cif}. Choose a separate output_folder."
                    )
                if out_cif in pending:
                    raise ValueError(
                        f"Duplicate CRYSTAL output for {out_cif}."
                    )
                pending[out_cif] = structure

        for _, out_dir in folders:
            root = (
                out_dir.parent if out_dir.name in {"incl", "serr"} else out_dir
            )
            _check_stage(
                root,
                "optimization",
                self._provenance,
                record=True,
                flat_cifs=root == out_dir,
            )
            out_dir.mkdir(parents=True, exist_ok=True)
        for out_cif, structure in pending.items():
            write_sites(out_cif, structure)
        return list(pending)

    def extract_cif(
        self,
        cof_name: str,
        mode: str,
        output_base_folder: str | None = None,
        input_base_folder: str | None = None,
    ) -> list[Path]:
        """Extract optimized CIF structures for selected stacking mode(s).

        The method processes the ``serr`` and/or ``incl`` optimization output
        folders and reconstructs the final optimized CIF structures in the
        corresponding stacking-mode folders, beside the individual job directories.

        Args:
            cof_name: COF name used for folder naming.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
            output_base_folder: Optional output base-folder override. Defaults to
                ``{cof_name}/4_{cof_name}_optimization``.
            input_base_folder: Optional base folder containing ``{mode}``
                subfolders. Defaults to ``{cof_name}/4_{cof_name}_optimization``.

        Returns:
            List of reconstructed optimized CIF paths.
        """
        from .ild_ils_utils import get_mode_folders

        if input_base_folder is None:
            input_base_folder = f"{cof_name}/4_{cof_name}_optimization"
        if output_base_folder is None:
            output_base_folder = input_base_folder

        return self._extract_folders(
            [
                (
                    Path(input_base_folder) / Path(folder).name,
                    Path(output_base_folder) / Path(folder).name,
                )
                for folder in get_mode_folders(cof_name, mode)
            ]
        )
