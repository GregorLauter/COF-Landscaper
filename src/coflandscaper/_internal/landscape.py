"""Generate simplified stacking-energy landscapes and select structures for optimization.

This module provides utilities for visualizing the single-point energy grid
generated from interlayer distance (ILD) and interlayer slipping (ILS) scans,
identifying global or local minima, and selecting corresponding CIF structures
for subsequent full geometry optimization.

The resulting potential energy landscape is a reduced-dimensional screening
representation because the matrix structures are evaluated without full geometry
relaxation.
"""

import re
import shutil
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from .ild_ils_utils import get_mode_folders


def _read_energy_grid(csv_path: Path) -> pd.DataFrame:
    """Read absolute energies on sorted nominal (ILD, ILS) axes, retaining holes."""
    try:
        rows = pd.read_csv(csv_path, float_precision="round_trip")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"No valid energies in {csv_path}.") from exc

    fields = ["z", "L", "energy_eV"]
    if not set(fields).issubset(rows.columns):
        raise ValueError(f"Expected z, L and energy_eV columns in {csv_path}.")
    values = rows[fields].apply(pd.to_numeric, errors="coerce").astype(float)
    finite_coords = np.isfinite(values[["z", "L"]]).all(axis=1)
    valid = finite_coords & np.isfinite(values["energy_eV"])
    if not valid.all():
        report_fields = (
            ["structure", *fields] if "structure" in rows else fields
        )
        excluded = rows.loc[~valid, report_fields].to_dict("records")
        warnings.warn(
            f"Excluded non-finite configurations in {csv_path}: {excluded}",
            stacklevel=2,
        )
    if not valid.any():
        raise ValueError(
            f"No valid energies with finite ILD and ILS in {csv_path}."
        )

    coordinates = values.loc[finite_coords]
    rows[fields] = values
    samples = rows.loc[valid]
    repeated = samples.duplicated()
    if repeated.any():
        duplicates = (
            samples.loc[repeated, ["z", "L"]].to_records(index=False).tolist()
        )
        warnings.warn(
            f"Deduplicated identical records at (ILD, ILS) {duplicates} in {csv_path}.",
            stacklevel=2,
        )
        samples = samples.loc[~repeated]
    conflicts = samples.duplicated(["z", "L"], keep=False)
    if conflicts.any():
        records = samples.loc[conflicts].to_dict("records")
        raise ValueError(
            f"Conflicting records at identical (ILD, ILS) coordinates in {csv_path}: {records}. Check the underlying data."
        )

    # Use a strict reshape: aggregating repeated measurements is unsafe here.
    grid = samples.pivot(index="z", columns="L", values="energy_eV")  # noqa: PD010
    return grid.reindex(
        index=np.sort(coordinates["z"].unique()),
        columns=np.sort(coordinates["L"].unique()),
    )


def _global_minimum_index(energies: np.ndarray) -> tuple[int, int]:
    """Resolve equal global energies by ascending ILD, then ILS."""
    row, col = np.unravel_index(np.nanargmin(energies), energies.shape)
    return int(row), int(col)


class Landscape:
    """Generate simplified potential energy landscapes from ILD/ILS energy grids.

    The landscape is constructed from ASE calculator or DFT single-point energies evaluated
    for the generated stacking matrix. Relative energies are mapped as a function
    of interlayer distance (ILD) and interlayer slipping (ILS).

    Because the individual matrix structures are not fully relaxed at this stage,
    the resulting PES should be interpreted as a reduced-dimensional screening
    landscape used to identify promising stacking configurations for subsequent
    full geometry optimization.
    """

    def _resolve_input_csv(
        self,
        input_folder: str,
        cof_name: str | None,
        dft: bool = False,
    ) -> tuple[Path, Path, str, str | None]:
        """Resolve mode folder and expected CSV path for one landscape run.

        Args:
            input_folder: Mode folder path (`serr` or `incl`).
            cof_name: COF identifier used in CSV naming.
            dft: If `True`, resolve CSV with `_dft` suffix. Defaults to `False`.

        Returns:
            Tuple `(csv_dir, csv_path, mode_tag, cof_name)`.

        Raises:
            ValueError: If `input_folder` is not a `serr`/`incl` mode folder.
            ValueError: If `cof_name` is not provided.
        """
        input_path = Path(input_folder)
        folder_tag = input_path.name

        if folder_tag not in {"serr", "incl"}:
            raise ValueError(
                "input_folder must point to a mode folder named 'serr' or 'incl'."
            )

        csv_dir = input_path.parent
        if cof_name is None:
            raise ValueError("cof_name must be provided explicitly.")
        dft_suffix = "_dft" if dft else ""
        csv_path = (
            csv_dir / f"{cof_name}_sp_energies_{folder_tag}{dft_suffix}.csv"
        )

        return csv_dir, csv_path, folder_tag, cof_name

    def _plot_single_mode(
        self,
        input_folder: str,
        cof_name: str | None = None,
        dft: bool = False,
        output_folder: str | None = None,
        colorscheme: str = "viridis",
        rel_energy_max: float | None = None,
        show_minima_markers: bool = True,
        minima_mode: str = "global",
        show_header: bool = True,
        show_title_block: bool = False,
        show: bool = False,
        method_label: str | None = None,
    ) -> None:
        """Build one fixed-style hybrid PES plot for a single stacking mode.

        Args:
            input_folder: Mode folder path (serr or incl) used to infer mode;
                its parent must contain {cof_name}_sp_energies_{mode}.csv
                (or {cof_name}_sp_energies_{mode}_dft.csv when dft=True).
            cof_name: COF identifier used for expected CSV naming. Defaults to
                `None` (must be provided explicitly for this method).
            dft: If `True`, read input CSVs with `_dft` suffix. Defaults to `False`.
            output_folder: Optional output folder for plots.
                Defaults to `None` (uses `{cof_name}/3_{cof_name}_landscape`).
            colorscheme: Any valid Matplotlib colormap name.
                Defaults to `"viridis"`.
            rel_energy_max: Optional positive upper display limit (eV). Higher
                energies saturate the colour scale. Defaults to `None`.
            show_minima_markers: If `True`, mark the global minimum with a red
                star and (for `minima_mode="local"`) additional local minima
                with orange stars. Defaults to `True`.
            minima_mode: Minima marker mode: "global" (default) marks only the
                single global minimum; "local" marks local minima as well.
                Defaults to `"global"`.
            method_label: Optional level of theory for ASE energy data.
            show_header: If `True`, draw title and header text. Defaults to `True`.
            show_title_block: If True, draw title plus two header lines
                (stacking mode and level of theory when available).
                Defaults to `False`.
            show: If `True`, display plots interactively via Matplotlib.
                Defaults to `False` for non-interactive/batch workflows.

        Raises:
            FileNotFoundError: If the expected input CSV is missing.
            ValueError: If minima mode is invalid or no valid grid data exist.
        """
        Path(input_folder)
        csv_dir, csv_path, folder_tag, cof_name = self._resolve_input_csv(
            input_folder, cof_name, dft=dft
        )
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        lot_label = "DFT" if dft else method_label

        use_mode_naming = (
            folder_tag in {"serr", "incl"} and cof_name is not None
        )

        if output_folder:
            heatmap_dir = Path(output_folder)
        elif use_mode_naming:
            heatmap_dir = Path(f"{cof_name}/3_{cof_name}_landscape")
        else:
            heatmap_dir = Path(f"heatmaps/{folder_tag}")
        heatmap_dir.mkdir(parents=True, exist_ok=True)

        lot_tag = "_dft" if dft else ""
        rel_grid_csv_path: Path | None = None

        if use_mode_naming:
            figure_path = (
                heatmap_dir / f"pes_{cof_name}_{folder_tag}{lot_tag}.png"
            )
            write_rel_csv = False
        else:
            rel_grid_csv_path = csv_dir / "energy_relative.csv"
            figure_path = heatmap_dir / f"pes_{folder_tag}{lot_tag}.png"
            write_rel_csv = True

        abs_grid = _read_energy_grid(csv_path)
        energies = abs_grid.to_numpy(dtype=float)
        g_row, g_col = _global_minimum_index(energies)
        rel_grid = abs_grid - energies[g_row, g_col]

        if write_rel_csv:
            if rel_grid_csv_path is None:
                raise RuntimeError(
                    "Internal error: rel_grid_csv_path is unset"
                )
            rel_grid.to_csv(rel_grid_csv_path, index=True)

        data = rel_grid.to_numpy(dtype=float)

        cmap = self._resolve_cmap(colorscheme)
        minima_mode_norm = (minima_mode or "global").strip().lower()
        if minima_mode_norm not in {"global", "local"}:
            raise ValueError("minima_mode must be 'global' or 'local'.")
        local_minima = []
        if show_minima_markers and minima_mode_norm == "local":
            local_minima = [
                point
                for point in self._find_local_minima(energies)
                if point != (g_row, g_col)
            ]
        vmax = float(rel_energy_max) if rel_energy_max is not None else None
        if vmax is not None and (not np.isfinite(vmax) or vmax <= 0):
            raise ValueError("rel_energy_max must be finite and positive.")
        x_vals = rel_grid.columns.to_numpy(dtype=float)
        y_vals = rel_grid.index.to_numpy(dtype=float)
        xx, yy = np.meshgrid(x_vals, y_vals)
        finite = np.isfinite(data)
        if int(finite.sum()) < 3:
            raise ValueError(
                "Need at least three finite points to triangulate PES."
            )
        x_points = xx[finite]
        y_points = yy[finite]
        e_points = data[finite]

        if len(np.unique(x_points)) < 2 or len(np.unique(y_points)) < 2:
            raise ValueError("A 2D PES requires noncollinear finite samples.")
        try:
            tri = mtri.Triangulation(x_points, y_points)
        except RuntimeError as exc:
            raise ValueError(
                "Cannot triangulate the finite PES samples."
            ) from exc
        if not finite.all():
            # A triangle may join three corners of one sampled grid cell,
            # but must never span a missing row, column or interior vertex.
            indices = np.argwhere(finite)[tri.triangles]
            bridges = (np.ptp(indices, axis=1) > 1).any(axis=1)
            if bridges.all():
                raise ValueError(
                    "No adjacent finite samples form a PES triangle."
                )
            tri.set_mask(bridges)

        vmin = float(np.nanmin(e_points))
        vmax_data = float(np.nanmax(e_points))
        if np.isclose(vmin, vmax_data):
            vmax_data = vmin + 1e-9
        if vmax is not None:
            vmax_data = min(vmax_data, vmax)

        fill_levels = np.linspace(vmin, vmax_data, 24)
        line_levels = np.linspace(vmin, vmax_data, 14)

        def _style_axes(ax: plt.Axes) -> None:
            ax.set_xlabel("Inter Layer Slipping [Å]", fontsize=12)
            ax.set_ylabel("Inter Layer Distance [Å]", fontsize=12)
            ax.set_xlim(float(x_vals[0]), float(x_vals[-1]))
            ax.set_ylim(float(y_vals[0]), float(y_vals[-1]))
            ax.grid(visible=True, alpha=0.16, linewidth=0.6)
            if show_header and show_title_block:
                title_name = cof_name or "COF"
                title_prefix = (
                    "Potential Energy Landscape (DFT)"
                    if dft
                    else "Potential Energy Landscape"
                )
                ax.set_title(
                    f"{title_prefix} - {title_name}",
                    fontsize=14,
                    pad=36,
                )
                mode_label = None
                if folder_tag == "serr":
                    mode_label = "Serrated"
                elif folder_tag == "incl":
                    mode_label = "Inclined"
                if mode_label:
                    ax.text(
                        0.5,
                        1.06,
                        f"Stacking Mode: {mode_label}",
                        transform=ax.transAxes,
                        ha="center",
                        va="bottom",
                        fontsize=10,
                    )
                if lot_label:
                    ax.text(
                        0.5,
                        1.02,
                        f"Level of Theory: {lot_label}",
                        transform=ax.transAxes,
                        ha="center",
                        va="bottom",
                        fontsize=10,
                    )

        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        cf = ax.tricontourf(
            tri,
            e_points,
            levels=fill_levels,
            cmap=cmap,
            extend="both",
            antialiased=True,
        )
        cs = ax.tricontour(
            tri,
            e_points,
            levels=line_levels,
            colors="k",
            linewidths=0.65,
            alpha=0.45,
        )
        ax.clabel(cs, inline=True, fmt="%.1f", fontsize=10)

        if show_minima_markers:
            ax.scatter(
                [x_vals[g_col]],
                [y_vals[g_row]],
                marker="*",
                s=250,
                facecolor="red",
                edgecolor="white",
                linewidth=1.4,
                zorder=7,
                label="Global Minimum",
            )

            if local_minima:
                ys, xs = zip(*local_minima, strict=False)
                ax.scatter(
                    [x_vals[ix] for ix in xs],
                    [y_vals[iy] for iy in ys],
                    marker="*",
                    s=180,
                    facecolor="orange",
                    edgecolor="white",
                    linewidth=1.2,
                    zorder=6,
                    label="Local Minima",
                )

            ax.legend(loc="upper left", frameon=True, framealpha=0.95)

        _style_axes(ax)
        cbar = fig.colorbar(cf, ax=ax, pad=0.02)
        cbar.set_label("Relative energy [eV]", fontsize=12)
        cbar.ax.yaxis.set_major_formatter(
            mpl.ticker.FormatStrFormatter("%.1f")
        )

        fig.savefig(figure_path, dpi=200)
        if show:
            plt.show()
        else:
            plt.close(fig)
        print(f"Saved: {figure_path}")

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        dft: bool = False,
        colorscheme: str = "viridis",
        rel_energy_max: float | None = None,
        show_minima_markers: bool = True,
        minima_mode: str = "global",
        show_header: bool = True,
        show_title_block: bool = False,
        show: bool = False,
        input_folder: str | None = None,
        output_folder: str | None = None,
        method_label: str | None = None,
    ) -> None:
        """Generate potential energy landscapes for selected stacking mode(s).

        The method reads mode-specific single-point energy CSV files, converts absolute
        energies to relative energies, and plots the resulting ILD/ILS potential energy
        landscape. The global minimum can be marked automatically, and additional local
        minima can be shown when ``minima_mode="local"``.

        Non-finite samples are reported and left empty. Identical records are
        deduplicated with a warning. Conflicting records at the same ILD and ILS
        raise a ValueError. Contours require adjacent, finite grid samples.

        By default, energy data are read from
        ``{cof_name}/3_{cof_name}_landscape`` and the generated PES figures are written
        to the same directory.

        Args:
            cof_name: COF name used for default path construction.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"`` (default).
            dft: If ``True``, read DFT single-point CSV files with the ``_dft`` suffix.
                Defaults to ``False``.
            colorscheme: Matplotlib colormap used for the PES. Defaults to ``"viridis"``.
            rel_energy_max: Optional positive upper colour limit (eV). Interpolation
                and minimum detection use uncapped energies. Defaults to ``None``.
            show_minima_markers: Whether to mark detected minima on the PES. Defaults to
                ``True``.
            minima_mode: Minima mode used for plotting: ``"global"`` marks only the
                global minimum, while ``"local"`` also marks local minima. Defaults to
                ``"global"``.
            method_label: Optional level of theory for ASE energy data.
            show_header: Whether plot header information is enabled. Defaults to
                ``True``.
            show_title_block: Whether to display the title, stacking mode, and level
                of theory above the plot. Defaults to ``False``.
            show: If True, display each figure after saving it. Defaults to False.
            input_folder: Optional base folder containing the mode-specific energy CSV
                files and ``serr``/``incl`` subfolders. Defaults to
                ``{cof_name}/3_{cof_name}_landscape``.
            output_folder: Optional output folder for PES figures. Defaults to
                ``{cof_name}/3_{cof_name}_landscape``.

        Raises:
            ValueError: If ``mode`` or ``minima_mode`` is invalid, or the energy grid
                does not contain sufficient valid data.
            FileNotFoundError: If the input folder or required energy CSV files are
                missing.
        """
        mode_norm = (mode or "").strip().lower()
        mode_tags = (
            ["serr", "incl"]
            if mode_norm == "both"
            else [mode_norm]
            if mode_norm in {"serr", "incl"}
            else []
        )
        if not mode_tags:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")

        base_path = Path(input_folder or f"{cof_name}/3_{cof_name}_landscape")
        if not base_path.exists() or not base_path.is_dir():
            raise FileNotFoundError(f"Input folder not found: {base_path}")

        missing_csvs: list[str] = []
        dft_suffix = "_dft" if dft else ""
        for mode_tag in mode_tags:
            expected_csv = (
                base_path
                / f"{cof_name}_sp_energies_{mode_tag}{dft_suffix}.csv"
            )
            if not expected_csv.exists():
                missing_csvs.append(str(expected_csv))
                continue

            self._plot_single_mode(
                input_folder=str(base_path / mode_tag),
                cof_name=cof_name,
                dft=dft,
                output_folder=output_folder,
                colorscheme=colorscheme,
                rel_energy_max=rel_energy_max,
                show_minima_markers=show_minima_markers,
                minima_mode=minima_mode,
                show_header=show_header,
                show_title_block=show_title_block,
                method_label=method_label,
                show=show,
            )

        if missing_csvs:
            raise FileNotFoundError(
                "Missing expected CSV(s): " + ", ".join(missing_csvs)
            )

    def _find_local_minima(self, data: np.ndarray) -> list[tuple[int, int]]:
        """Find strict local minima on a 2D finite-valued grid.

        Args:
            data: 2D array of energy values.

        Returns:
            List of `(row, col)` minima indices.
        """
        minima: list[tuple[int, int]] = []
        rows, cols = data.shape
        for i in range(rows):
            for j in range(cols):
                val = data[i, j]
                if not np.isfinite(val):
                    continue
                neighbors = []
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < rows and 0 <= nj < cols:
                            nval = data[ni, nj]
                            if np.isfinite(nval):
                                neighbors.append(nval)
                if not neighbors:
                    continue
                if val < min(neighbors):
                    minima.append((i, j))
        return minima

    def _resolve_cmap(self, colorscheme: str):
        """Validate and return a Matplotlib colormap name.

        Args:
            colorscheme: Requested colormap name.

        Returns:
            Valid colormap name string.

        Raises:
            ValueError: If the colormap name is unknown.
        """
        raw = colorscheme or "viridis"
        try:
            plt.get_cmap(raw)
            return raw
        except ValueError as exc:
            raise ValueError(
                "Unknown colorscheme. Use any valid Matplotlib colormap name "
                "(e.g. 'viridis', 'plasma', 'magma', 'cividis', 'coolwarm')."
            ) from exc


class SelectCofs:
    """Select stacking structures for subsequent full geometry optimization.

    Structures can be selected automatically from global or local minima of the
    simplified ILD/ILS energy landscape and supplemented with user-defined sampling
    points. Selected CIF files are copied from the matrix folders into the
    optimization-selection folders.
    """

    def _dedupe_selections(
        self, selections: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Remove duplicate `(ILD, ILS)` tuples while preserving order.

        Args:
            selections: Input selection tuples.

        Returns:
            Deduplicated selection list.
        """
        seen: set[tuple[float, float]] = set()
        out: list[tuple[float, float]] = []
        for z, L in selections:
            key = (float(z), float(L))
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
        return out

    def _global_minima_from_csv(
        self, csv_path: Path
    ) -> list[tuple[float, float]]:
        """Select the global minimum `(z, L)` pair from one energy CSV.

        Args:
            csv_path: CSV path with `z`, `L`, and `energy_eV` columns.

        Returns:
            One-element list containing the global-minimum pair.

        Raises:
            FileNotFoundError: If CSV is missing.
            ValueError: If CSV has no valid `z/L/energy` rows.
        """
        grid = _read_energy_grid(csv_path)
        row, col = _global_minimum_index(grid.to_numpy(dtype=float))
        return [(float(grid.index[row]), float(grid.columns[col]))]

    def _local_minima_from_csv(
        self, csv_path: Path
    ) -> list[tuple[float, float]]:
        """Select local-minimum `(z, L)` pairs from one energy CSV.

        Args:
            csv_path: CSV path with `z`, `L`, and `energy_eV` columns.

        Returns:
            Deduplicated local-minimum selection list.

        Raises:
            FileNotFoundError: If CSV is missing.
            ValueError: If CSV has no valid `z/L/energy` rows.
        """
        grid = _read_energy_grid(csv_path)
        indices = Landscape()._find_local_minima(grid.to_numpy(dtype=float))
        return [
            (float(grid.index[i]), float(grid.columns[j])) for i, j in indices
        ]

    def _parse_z_L_from_stem(self, stem: str):
        """Parse `_z` and `_L` tags from a CIF stem.

        Args:
            stem: CIF filename stem.

        Returns:
            Tuple `(z, L)` in Angstrom, or `(None, None)` when missing.
        """
        mz = re.search(r"_z(\d+)", stem)
        mL = re.search(r"_L(\d+)", stem)
        if not (mz and mL):
            return None, None
        z = float(mz.group(1)) / 10.0
        L = float(mL.group(1)) / 10.0
        return z, L

    def _copy_selected_cifs(
        self,
        input_folder: str,
        output_folder: str,
        selections: list[tuple[float, float]] | None = None,
        mode_label: str | None = None,
    ) -> None:
        """Copy CIFs matching explicit `(ILD, ILS)` selections.

        Args:
            input_folder: Source folder containing CIF files.
            output_folder: Destination folder for selected CIF files.
            selections: Selection tuples `(z, L)` in Angstrom.
                Defaults to `None` (must be non-empty at runtime).
            mode_label: Optional display label used in console output.
                Defaults to `None`.

        Raises:
            ValueError: If `selections` is empty.
            FileNotFoundError: If no CIF files exist or requested pairs are missing.
        """
        if not selections:
            raise ValueError(
                "selections must be a non-empty list of (z, L) tuples"
            )

        in_path = Path(input_folder)
        out_path = Path(output_folder)
        out_path.mkdir(parents=True, exist_ok=True)

        cif_files = sorted(in_path.glob("*.cif"))
        if not cif_files:
            raise FileNotFoundError(
                f"No .cif files found in: {in_path.resolve()}"
            )

        remaining = set(selections)
        selected_rows: list[dict[str, object]] = []
        for cif_path in cif_files:
            z, L = self._parse_z_L_from_stem(cif_path.stem)
            if z is None or L is None:
                continue
            for z_sel, L_sel in list(remaining):
                if z == z_sel and L_sel == L:
                    selected_rows.append(
                        {
                            "structure": cif_path.name,
                            "ILD (Å)": z,
                            "ILS (Å)": L,
                            "output_folder": str(out_path),
                        }
                    )
                    remaining.discard((z_sel, L_sel))

        if remaining:
            missing = ", ".join([f"(z={z}, L={L})" for z, L in remaining])
            raise FileNotFoundError(f"No matching CIFs found for: {missing}")

        selected_names = {str(row["structure"]) for row in selected_rows}
        stale = {p.name for p in out_path.glob("*.cif")} - selected_names
        if stale:
            raise ValueError(
                f"Selection contains stale CIFs: {sorted(stale)}. Use a separate selection folder."
            )
        for name in sorted(selected_names):
            shutil.copy2(in_path / name, out_path / name)

        if selected_rows:
            df = pd.DataFrame(selected_rows)
            df = df[["ILD (Å)", "ILS (Å)"]]
            df = df.sort_values(["ILD (Å)", "ILS (Å)"]).reset_index(drop=True)
            if mode_label:
                print(f"\nSelected ILD/ILS pairs ({mode_label}):")
            else:
                print("\nSelected ILD/ILS pairs:")
            print(df.to_string(index=False))

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        selections_serr: list[tuple[float, float]] | None = None,
        selections_incl: list[tuple[float, float]] | None = None,
        include_autoselect: bool = True,
        autoselect_minima: str = "global",
        input_base: str | None = None,
        output_base: str | None = None,
        input_folder: str | None = None,
        output_folder: str | None = None,
        *,
        dft: bool = False,
        energy_csv: str | Path | None = None,
    ) -> None:
        """Select candidate CIF structures for full geometry optimization.

        By default, the global minimum of each requested stacking mode is selected
        automatically from the corresponding single-point energy CSV. Setting
        ``autoselect_minima="local"`` selects local minima instead.

        Automatic selections use validated, finite absolute energies independently
        of the landscape colour limit. Equal neighbouring energies do not qualify
        as strict local minima.

        Additional ILD/ILS sampling points can be supplied independently for serrated
        and inclined stacking using ``selections_serr`` and ``selections_incl``. These
        manual selections are combined with the automatically selected minima when
        ``include_autoselect=True``.

        Default folder behavior:

        - matrix structures:
          ``{cof_name}/2_{cof_name}_matrix/{mode}``
        - selected structures:
          ``{cof_name}/3_{cof_name}_landscape/selection/{mode}``

        Args:
            cof_name: COF name used for default path construction.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"`` (default).
            selections_serr: Optional additional ``(ILD, ILS)`` pairs for serrated
                stacking. Defaults to ``None``.
            selections_incl: Optional additional ``(ILD, ILS)`` pairs for inclined
                stacking. Defaults to ``None``.
            include_autoselect: Whether automatically detected minima are included in
                addition to any manual selections. Defaults to ``True``.
            autoselect_minima: Automatic selection mode: ``"global"`` selects the
                global minimum, while ``"local"`` selects detected local minima.
                Defaults to ``"global"``.
            dft: Select the DFT energy table instead of the default ASE table.
            energy_csv: Exact energy CSV for a single mode, overriding dft.
            input_base: Optional matrix input base folder. Defaults to
                ``{cof_name}/2_{cof_name}_matrix``.
            output_base: Optional selection output base folder. Defaults to
                ``{cof_name}/3_{cof_name}_landscape/selection``.
            input_folder: Optional explicit single-mode input folder. When provided,
                mode-folder expansion from ``input_base`` is bypassed.
            output_folder: Optional explicit output folder used together with
                ``input_folder``.

        Raises:
            ValueError: If the minima mode is invalid, an explicit input folder does
                not correspond to ``serr`` or ``incl``, or no automatic/manual
                selections are available.
            FileNotFoundError: If required energy CSV files or requested matrix CIF
                structures are missing.
        """
        autoselect_mode = (autoselect_minima or "global").strip().lower()
        if autoselect_mode not in {"global", "local"}:
            raise ValueError("autoselect_minima must be 'global' or 'local'.")

        if (
            energy_csv is not None
            and mode.lower() == "both"
            and not input_folder
        ):
            raise ValueError("An explicit energy_csv requires a single mode.")

        def _build_mode_selections(mode_tag: str) -> list[tuple[float, float]]:
            mode_selections: list[tuple[float, float]] = []
            if include_autoselect:
                csv_dir = Path(f"{cof_name}/3_{cof_name}_landscape")
                suffix = "_dft" if dft else ""
                csv_path = (
                    Path(energy_csv)
                    if energy_csv is not None
                    else csv_dir
                    / f"{cof_name}_sp_energies_{mode_tag}{suffix}.csv"
                )
                if autoselect_mode == "global":
                    mode_selections.extend(
                        self._global_minima_from_csv(csv_path)
                    )
                else:
                    mode_selections.extend(
                        self._local_minima_from_csv(csv_path)
                    )
            if mode_tag == "serr" and selections_serr:
                mode_selections.extend(selections_serr)
            if mode_tag == "incl" and selections_incl:
                mode_selections.extend(selections_incl)

            mode_selections = self._dedupe_selections(mode_selections)
            if not mode_selections:
                raise ValueError(
                    "No selections provided. Use include_autoselect=True or provide selections_serr/selections_incl."
                )
            return mode_selections

        if input_folder:
            mode_tag = Path(input_folder).name.replace("dft_", "")
            requested_mode = mode.lower()
            if requested_mode in {"serr", "incl"}:
                if mode_tag in {"serr", "incl"} and requested_mode != mode_tag:
                    raise ValueError(
                        f"Input folder mode {mode_tag} conflicts with {requested_mode}."
                    )
                mode_tag = requested_mode
            elif requested_mode != "both" or mode_tag not in {"serr", "incl"}:
                raise ValueError(
                    "Select one stacking mode for a custom matrix folder."
                )

            target_output = output_folder
            if target_output is None:
                base = (
                    output_base
                    or f"{cof_name}/3_{cof_name}_landscape/selection"
                )
                target_output = f"{base}/{mode_tag}"

            selections = _build_mode_selections(mode_tag)
            label = "Serrated" if mode_tag == "serr" else "Inclined"
            self._copy_selected_cifs(
                input_folder=input_folder,
                output_folder=target_output,
                selections=selections,
                mode_label=label,
            )
            return

        if input_base is None:
            input_base = f"{cof_name}/2_{cof_name}_matrix"
        if output_base is None:
            output_base = f"{cof_name}/3_{cof_name}_landscape/selection"
        for folder in get_mode_folders(cof_name, mode):
            mode_tag = Path(folder).name
            out_folder = f"{output_base}/{mode_tag}"
            mode_selections = _build_mode_selections(mode_tag)

            label = (
                "Serrated"
                if mode_tag == "serr"
                else "Inclined"
                if mode_tag == "incl"
                else None
            )
            self._copy_selected_cifs(
                input_folder=f"{input_base}/{mode_tag}",
                output_folder=out_folder,
                selections=mode_selections,
                mode_label=label,
            )
