"""Shared utility helpers for COF-Landscaper workflows."""

from __future__ import annotations

import csv
import json
import sys
import warnings
from collections.abc import Callable
from numbers import Integral
from pathlib import Path
from typing import ClassVar, TypedDict

import pandas as pd

_CRYSTAL_STATUS_FIELDS = (
    "optimization_status",
    "stop_reason",
    "program_status",
)
_ENERGY_FIELDS = (
    "n_atoms",
    "energy_eV",
    "energy_eV_per_atom",
    "energy_rel_eV_per_atom",
)


def _validate_energy_csv(path: Path, *keys: str) -> None:
    """Refuse old or mixed energy conventions before consuming or replacing a table."""
    if not path.exists():
        return
    with path.open(newline="") as handle:
        columns = next(csv.reader(handle), [])
    if not columns:
        raise ValueError(
            f"No valid energies in {path}. Expected a per-atom energy CSV."
        )
    if "optimization_status" in keys and not set(
        _CRYSTAL_STATUS_FIELDS
    ) <= set(columns):
        raise ValueError(
            f"Historical CRYSTAL optimization schema in {path}. Explicitly remove the derived table and regenerate it from the authenticated outputs."
        )
    legacy = {
        "energy_rel_eV",
        "energy_eV_per_layer",
        "energy_rel_eV_per_layer",
    }
    if (
        legacy.intersection(columns)
        or len(columns) != len(set(columns))
        or not {*keys, *_ENERGY_FIELDS}.issubset(columns)
    ):
        raise ValueError(
            f"Incompatible energy schema in {path}. Expected {', '.join((*keys, *_ENERGY_FIELDS))} in eV/atom format. Use a fresh calculation directory."
        )


def _opt_energy_path(folder: Path, name: str) -> Path:
    """Resolve the common energy CSV without adopting historical energy tables."""
    for suffix in ("_per_layer", "_per_layer_dft", "_dft"):
        old = folder / f"{name}_opt_energies{suffix}.csv"
        if old.exists():
            raise ValueError(
                f"Historical optimization energy file {old}. Use a fresh calculation directory."
            )
    path = folder / f"{name}_opt_energies.csv"
    _validate_energy_csv(path, "structure", "stacking_mode")
    return path


def _read_provenance(root: Path, stage: str) -> dict[str, object] | None:
    """Read the computational route and settings explicitly recorded by a stage."""
    path = root / f"{stage}_provenance.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("route") not in ("ASE", "CRYSTAL23")
        or not data.get("calculator")
        or not isinstance(data.get("settings"), dict)
    ):
        raise ValueError(f"Invalid calculator provenance in {path}.")
    return data


def _check_stage(
    root: Path,
    stage: str,
    expected: dict[str, object],
    *,
    record: bool = False,
    flat_cifs: bool = False,
) -> None:
    """Check both modes before a writer claims a stage or changes existing results."""
    old = _read_provenance(root, stage)
    legacy = next(
        (p for p in (root / "dft_incl", root / "dft_serr") if p.exists()), None
    )
    legacy_patterns = {
        "screening": ("*_sp_energies_*_dft.csv",),
        "optimization": (
            "*_opt_energies*_dft.csv",
            "*_opt_energies_per_layer.csv",
        ),
        "analysis": ("final_structures_dft.csv",),
    }
    patterns = legacy_patterns[stage]
    legacy = legacy or next(
        (p for pat in patterns for p in root.glob(pat)), None
    )
    if legacy:
        raise ValueError(
            f"Historical calculator-specific results at {legacy}. Use a fresh calculation directory."
        )
    if (
        stage != "analysis"
        and expected.get("route") == "ASE"
        and any(
            next((root / mode).glob(pat), None)
            for mode in ("incl", "serr")
            for pat in ("*/*.d12", "*/*.out")
        )
    ):
        raise ValueError(
            f"Incompatible CRYSTAL jobs in {root}. Use a fresh calculation directory."
        )
    if old is not None:
        if old != expected:
            raise ValueError(
                f"Incompatible calculator provenance in {root} ({stage}). Use a fresh calculation directory."
            )
        return

    patterns_by_stage = {
        "screening": ("*_sp_energies_*.csv",),
        "optimization": (
            "*_opt_energies.csv",
            "incl/*.cif",
            "serr/*.cif",
            "incl/*/*.cif",
            "serr/*/*.cif",
        ),
        "analysis": ("final_structures.csv",),
    }
    results = (
        (*patterns_by_stage[stage], "*.cif")
        if flat_cifs
        else patterns_by_stage[stage]
    )
    if any(next(root.glob(pat), None) for pat in results):
        raise ValueError(
            f"Missing calculator provenance for existing {stage} results in {root}. Use a fresh calculation directory."
        )
    if record:
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{stage}_provenance.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(expected, handle, sort_keys=True, indent=2)
            handle.write("\n")


def _normalize_energies(table: pd.DataFrame) -> None:
    """Normalise one complete reference group using its actual cell atom counts."""
    counts = pd.to_numeric(table["n_atoms"], errors="raise")
    if counts.isna().any() or (counts <= 0).any() or (counts % 1 != 0).any():
        raise ValueError(
            "Expected positive integer n_atoms for each calculated cell."
        )
    table["energy_eV_per_atom"] = table["energy_eV"] / counts
    energies = table["energy_eV_per_atom"]
    table["energy_rel_eV_per_atom"] = energies - energies.min()


def _in_notebook() -> bool:
    """Return whether the current IPython shell has a running notebook kernel."""
    get_shell = getattr(sys.modules.get("IPython"), "get_ipython", None)
    return (
        get_shell is not None
        and getattr(get_shell(), "kernel", None) is not None
    )


def _warn(message: str, *, notebook_message: str | None = None) -> None:
    """Print package warnings in notebooks, including for assigned results.

    Notebook messages bypass Python warning filters and capture. Other callers
    receive a native UserWarning at the same location as a direct warning.
    """
    if _in_notebook():
        print(f"⚠ {notebook_message or message}")
    else:
        warnings.warn(message, UserWarning, stacklevel=3)


class _NotebookTable(pd.DataFrame):
    """Give a result a compact notebook display without changing its data."""

    _metadata: ClassVar[list[str]] = ["_formatter"]

    def __init__(
        self,
        data: pd.DataFrame,
        formatter: Callable[
            [pd.DataFrame], tuple[pd.DataFrame, dict[str, int]]
        ],
    ) -> None:
        super().__init__(data)
        self._formatter = formatter

    def _summary(self) -> pd.DataFrame:
        summary, decimals = self._formatter(self)
        for column, places in decimals.items():
            summary[column] = pd.to_numeric(summary[column]).map(
                f"{{:.{places}f}}".format, na_action="ignore"
            )
        return summary

    def _repr_html_(self) -> str:
        return self._summary().to_html(index=False, na_rep="\u2014")

    def _repr_pretty_(self, printer, _cycle: bool) -> None:
        printer.text(self._summary().to_string(index=False, na_rep="\u2014"))


def load_params(params_file: str | Path) -> dict[str, object]:
    """Load workflow parameters from a JSON file.

    Args:
        params_file: Path to the JSON parameter file.

    Returns:
        Parsed JSON data as a dictionary.
    """
    params_path = Path(params_file)
    if not params_path.exists():
        raise FileNotFoundError(f"Missing parameter file: {params_path}.")
    return json.loads(params_path.read_text(encoding="utf-8"))


class _CalculatorOptions(TypedDict):
    calculator: str | None
    calculator_kwargs: dict[str, object]


def get_calculator_options(params: dict[str, object]) -> _CalculatorOptions:
    """Read the ASE calculator selector and native factory keywords from JSON."""
    if "MACE_HEAD" in params or "DEVICE" in params:
        raise ValueError(
            "Move MACE_HEAD and DEVICE to head and device in CALCULATOR_KWARGS"
        )
    selector = params.get("CALCULATOR")
    if selector is not None and not isinstance(selector, str):
        raise TypeError(
            "CALCULATOR must be an ASE name, module:attribute string or null"
        )
    kwargs = params.get("CALCULATOR_KWARGS", {})
    if not isinstance(kwargs, dict):
        raise TypeError("CALCULATOR_KWARGS must be a JSON object")
    return {"calculator": selector, "calculator_kwargs": kwargs}


def positive_layer_count(value: object, name: str) -> int:
    """Return an exact positive integer layer count."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def optimization_layer_counts(
    inclined: object, serrated: object
) -> dict[str, int]:
    """Validate stage-4 layer counts for both starting modes."""
    incl = positive_layer_count(inclined, "OPT_LAYERS_INCLINED")
    serr = positive_layer_count(serrated, "OPT_LAYERS_SERRATED")
    if serr % 2:
        raise ValueError(
            "OPT_LAYERS_SERRATED must be a positive even integer."
        )
    return {"incl": incl, "serr": serr}


def get_int_param(params: dict[str, object], key: str) -> int:
    """Read an integer-like parameter from a JSON payload.

    Args:
        params: Parsed JSON parameters.
        key: Parameter key to retrieve.

    Returns:
        Integer value for the requested key.
    """
    value = params.get(key)
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(
        f"Parameter '{key}' must be an int, float, or numeric string, got {type(value).__name__}."
    )


def get_optional_path_list(
    params: dict[str, object],
    key: str,
) -> list[str] | None:
    """Read an optional list of file paths from JSON workflow parameters.

    Args:
        params: Parsed JSON parameter dictionary.
        key: Parameter key to retrieve.

    Returns:
        List of paths converted to strings, or ``None`` when the parameter value
        is ``null``.

    Raises:
        TypeError: If the parameter is neither a list nor ``null``.
    """
    value = params.get(key)
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError(f"{key} must be a list of paths or null.")
    return [str(path) for path in value]


def get_float_param(
    params: dict[str, object],
    key: str,
    default: float,
) -> float:
    """Read a floating-point workflow parameter with a default value.

    Integer, floating-point, and numeric-string values are accepted and converted
    to ``float``.

    Args:
        params: Parsed JSON parameter dictionary.
        key: Parameter key to retrieve.
        default: Value used when ``key`` is not present.

    Returns:
        Floating-point value for the requested parameter.

    Raises:
        TypeError: If the parameter cannot be interpreted as an integer, float, or
            numeric string.
    """
    value = params.get(key, default)
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(
        f"Parameter '{key}' must be an int, float, or numeric string, "
        f"got {type(value).__name__}."
    )


def read_cif_atom_lines(input_file: str | Path) -> list[str]:
    """Read atom-site lines from a CIF file.

    Args:
        input_file: CIF file path.

    Returns:
        List of atom-site lines in the CIF.

    Raises:
        ValueError: If no atom lines are found.
    """
    lines = Path(input_file).read_text(encoding="utf-8").splitlines()

    atom_lines: list[str] = []
    in_atom_loop = False
    saw_atom_headers = False

    for line in lines:
        ls = line.strip()

        if ls.startswith("loop_"):
            in_atom_loop = False
            saw_atom_headers = False
            continue

        if ls.startswith("_atom_site_"):
            saw_atom_headers = True
            in_atom_loop = True
            continue

        if in_atom_loop and saw_atom_headers:
            if not ls or ls.startswith(("_", "loop_")):
                break
            if ls[0].isalpha():
                atom_lines.append(ls)

    if not atom_lines:
        raise ValueError("No atom lines found in CIF")

    return atom_lines


def _parse_extra_points(raw: object) -> list[tuple[float, float]] | None:
    """Normalize optional additional ILD/ILS sampling points.

    This helper converts JSON-style ``[[ILD, ILS], ...]`` entries into tuples used
    by the structure-selection workflow.

    Args:
        raw: Raw JSON value for ``EXTRA_SERR`` or ``EXTRA_INCL``.

    Returns:
        List of ``(ILD, ILS)`` tuples, or ``None`` when no additional points are
        supplied.

    Raises:
        TypeError: If the input is not a list.
        ValueError: If any entry does not contain exactly one ILD/ILS pair.
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise TypeError("EXTRA_* must be a list of [ILD, ILS] pairs")

    points: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("EXTRA_* entries must be [ILD, ILS] pairs")
        ild, ils = item
        points.append((float(ild), float(ils)))

    return points or None


__all__ = [
    "_parse_extra_points",
    "get_calculator_options",
    "get_float_param",
    "get_int_param",
    "get_optional_path_list",
    "load_params",
    "read_cif_atom_lines",
]
