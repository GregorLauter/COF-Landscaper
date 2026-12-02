"""Generate ILD/ILS structure matrices from a preoptimized COF layer.

This module provides the structure-generation step used to construct the
reduced-dimensional stacking matrix of COF-Landscaper. Interlayer distance
(ILD) is scanned over a user-defined range, while interlayer slipping (ILS) is
introduced either as a serrated bilayer displacement or as an inclined lattice
tilt.

The generated CIF structures are used for subsequent single-point energy
evaluation and construction of the simplified stacking potential energy
landscape.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifFile, CifWriter

from .ild_ils_utils import (
    _basal_frame,
    _calculate_ild,
    _generate_values,
    _slug,
    _topology_shift,
    _unwrap_fractional_z,
    _validate_slip_path,
    _z_tag,
    list_cifs,
)
from .site_identity import (
    SITE_ID,
    read_structure_sites,
    site_label,
    site_map,
    write_structure_sites,
)


def _same_matrix_cif(existing: Path, generated: Path) -> bool:
    """Compare generated CIFs without treating writer round-off as a new run."""
    try:
        old = existing.read_text(encoding="utf-8")
        new = generated.read_text(encoding="utf-8")
        if old == new:  # Text mode already normalises Windows line endings.
            return True

        # Compare the writer's P1 data directly. Structure matching can
        # reorder/merge sites or transform the basis used to define the slip.
        (previous,) = CifFile.from_str(old).data.values()
        (current,) = CifFile.from_str(new).data.values()
        if (
            previous.loops != current.loops
            or previous.data.keys() != current.data.keys()
        ):
            return False
        for key, expected in current.data.items():
            actual = previous.data[key]
            if actual == expected:
                continue
            if (
                not key.startswith(
                    ("_cell_length_", "_cell_angle_", "_atom_site_fract_")
                )
                and key != "_cell_volume"
            ):
                return False
            left, right = (
                np.asarray(actual, dtype=float),
                np.asarray(expected, dtype=float),
            )
            if left.shape != right.shape:
                return False
            # One unit in the writer's eighth decimal place, allowing for
            # float conversion. Volume is derived from the checked lengths/angles.
            if not np.allclose(
                left,
                right,
                atol=1.01e-8,
                rtol=1e-8 if key == "_cell_volume" else 0,
            ):
                return False
    except (ValueError, IndexError, ZeroDivisionError):
        # An unreadable or malformed existing CIF is not reusable.
        return False
    return True


def _validate_slip_range(start: float, end: float | None, step: float) -> None:
    """Validate nominal slip magnitudes before reading or generating structures."""
    if start < 0 or (end is not None and end < 0) or step <= 0:
        raise ValueError(
            "ils_length_start and ils_length_end must be nonnegative and "
            "ils_length_step must be positive. Use ils_angle to choose a "
            "direction. Add 180° to the original angle to reverse it."
        )


def _slip_lengths(
    start: float, end: float, step: float, *, automatic_end: bool
) -> list[float]:
    """Sample ILS values, keeping the exact topology-derived endpoint."""
    lengths = _generate_values(start, end, step)
    if automatic_end and start <= end:
        # The regular grid rounds its values; use the cell-derived length for AB.
        lengths[-1] = end
        if len(lengths) > 1:
            # Decimal comparison keeps a gap such as 12.1 - 12.0 at the boundary.
            gap = Decimal(str(end)) - Decimal(str(lengths[-2]))
            if gap < Decimal("0.1"):
                del lengths[-2]
    if len({_slug(value) for value in lengths}) != len(lengths):
        raise ValueError(
            "Duplicate target filename: this grid has multiple values with the same 0.1 Å filename tag."
        )
    return lengths


def _prepare_layer(structure: Structure) -> Structure:
    """Unwrap a known single layer and center it at z=0 in its basal frame."""
    matrix = structure.lattice.matrix
    axes = _basal_frame(matrix)
    a, b, c = matrix @ axes.T
    if not len(structure) or not np.isfinite(structure.frac_coords).all():
        raise ValueError(
            "Stacking requires a nonempty layer with finite sites."
        )

    # Reverse the c basis vector and its fractional coordinate together for
    # a left-handed input. Rotating Cartesian positions preserves chirality.
    z = structure.frac_coords[:, 2]
    if c[2] < 0:
        c = -c
        z = -z
    wrapped = np.mod(z, 1.0)
    start = _unwrap_fractional_z(z)
    images = (wrapped < start).astype(int) - np.floor(z)
    unwrapped = z + images
    mid = (unwrapped.min() + unwrapped.max()) / 2
    # Choose the same whole-slab image at the seam under rotation round-off.
    images -= np.floor(mid + 8 * np.finfo(float).eps)
    positions = structure.cart_coords @ axes.T + images[:, None] * c
    positions[:, 2] -= (positions[:, 2].min() + positions[:, 2].max()) / 2

    return Structure(
        [[a[0], 0, 0], [b[0], b[1], 0], [0, 0, c[2]]],
        structure.species_and_occu,
        positions,
        coords_are_cartesian=True,
        labels=structure.labels,
        site_properties=structure.site_properties,
    )


def _read_layer(path: str) -> Structure:
    """Read the prepared CIF without snapping near-special fractional sites."""
    try:
        structure = read_structure_sites(path, p1=True)
    except (np.linalg.LinAlgError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid single-layer CIF lattice: {path}") from exc
    if SITE_ID in structure.site_properties:
        rows = site_map(
            structure.site_properties[SITE_ID],
            [s.specie.symbol for s in structure],
        )
        if rows.shape[1] != 1:
            raise ValueError(
                "Stacking matrix input must contain a single layer."
            )
        structure = Structure.from_sites(
            [structure[row] for row in rows[:, 0]]
        )
    return _prepare_layer(structure)


def _stack_layer(
    layer: Structure,
    height: float,
    slip: float,
    direction: np.ndarray,
    mode: str,
) -> Structure:
    """Place one or two intact copies with wrapping in the final cell only."""
    if not math.isfinite(height) or height <= 0:
        raise ValueError("Stacking requires a positive, finite ILD.")
    coords = layer.cart_coords
    thickness = np.ptp(coords[:, 2])
    if height < thickness:
        raise ValueError(
            f"New ILD {height:.4f} Å < slab thickness {thickness:.4f} Å; cannot fit."
        )
    coords[:, 2] += height / 2
    step = slip * direction + [0, 0, height]
    a, b, _ = layer.lattice.matrix
    species = layer.species_and_occu
    properties = layer.site_properties
    repeat = step
    if mode == "serr":
        repeat = np.array([0, 0, 2 * height])
        # Match the existing supercell order: both copies of each input site.
        coords = np.stack((coords, coords + step), axis=1).reshape(-1, 3)
        species = [sp for sp in species for _ in range(2)]
        properties = {
            key: [v for v in values for _ in range(2)]
            for key, values in properties.items()
        }
    copies = 2 if mode == "serr" else 1
    labels = [
        site_label(site.specie.symbol, parent, copy, len(layer), copies)
        for parent, site in enumerate(layer)
        for copy in range(copies)
    ]
    properties[SITE_ID] = labels
    return Structure(
        [a, b, repeat],
        species,
        coords,
        coords_are_cartesian=True,
        to_unit_cell=True,
        labels=labels,
        site_properties=properties,
    )


def _slip_scan(
    layer: Structure,
    topo: str,
    slip_path: str | None,
    start: float,
    end: float | None,
    step: float,
    angle: float | None,
    *,
    print_shift: bool,
) -> tuple[list[float], np.ndarray]:
    """Resolve independent angle and endpoint overrides in the standard frame."""
    path = _validate_slip_path(topo, slip_path)
    automatic_end = end is None
    if end is None or angle is None:
        length, phi = _topology_shift(
            layer.lattice.matrix, topo, path, print_shift=print_shift
        )
        if end is None:
            end = length
        if angle is None:
            angle = phi
    radians = math.radians(angle)
    direction = np.array([math.cos(radians), math.sin(radians), 0.0])
    return _slip_lengths(
        start, end, step, automatic_end=automatic_end
    ), direction


def _write_slip_folder(
    input_folder: str,
    output_folder: str,
    topo: str,
    mode: str,
    cof_name: str | None,
    start: float,
    end: float | None,
    step: float,
    angle: float | None,
    slip_path: str | None,
    *,
    print_shift: bool,
) -> None:
    """Write the standalone ILS scan using the first CIF's scan settings."""
    _validate_slip_range(start, end, step)
    files = list_cifs(input_folder)
    first = _read_layer(files[0])
    lengths, direction = _slip_scan(
        first,
        topo,
        slip_path,
        start,
        end,
        step,
        angle,
        print_shift=print_shift,
    )
    target = Path(output_folder)
    target.mkdir(parents=True, exist_ok=True)
    for path in files:
        layer = first if path == files[0] else _read_layer(path)
        base = Path(path).stem
        if cof_name:
            match = re.search(r"_z\d+$", base)
            prefix = cof_name + (match[0] if match else "")
            suffix = f"_{mode}"
        else:
            prefix, suffix = f"{base}_{mode[:3]}", ""
        for slip in lengths:
            stack = _stack_layer(layer, layer.lattice.c, slip, direction, mode)
            write_structure_sites(
                target / f"{prefix}_L{_slug(slip)}{suffix}.cif", stack
            )


class ChangeIld:
    """Generate structures with systematically varied interlayer distance.

    The interlayer distance (ILD) is varied by rescaling the lattice vector
    associated with the layer separation while preserving the in-plane lattice
    vectors. Atomic positions are transformed consistently and the layer is
    recentered in the modified unit cell.

    The initial framework builder uses this operation to set the vacuum height.
    """

    def run(
        self,
        input_folder: str,
        output_folder: str,
        ild_start: float = 3.0,
        ild_end: float = 4.5,
        ild_step: float = 0.1,
    ) -> None:
        """Generate a scan over interlayer distance values.

        For every CIF structure in ``input_folder``, structures are generated from
        ``ild_start`` to ``ild_end`` using ``ild_step``.

        Args:
            input_folder: Folder containing input CIF structures.
            output_folder: Destination folder for ILD-modified CIF structures.
            ild_start: Minimum interlayer distance in Å. Defaults to ``3.0``.
            ild_end: Maximum interlayer distance in Å. Defaults to ``4.5``.
            ild_step: Interlayer-distance step size in Å. Defaults to ``0.1``.

        Raises:
            ValueError: If a requested interlayer distance is smaller than the layer
                thickness and therefore cannot contain the structure.
        """
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        z_values = _generate_values(ild_start, ild_end, ild_step)

        if len({_slug(value) for value in z_values}) != len(z_values):
            raise ValueError(
                "Duplicate target filename: this grid has multiple values with the same 0.1 Å filename tag."
            )

        for input_file in list_cifs(input_folder):
            base = os.path.splitext(os.path.basename(input_file))[0]
            for new_z in z_values:
                outname = f"{base}_{_z_tag(new_z)}.cif"
                outpath = os.path.join(output_folder, outname)
                self._change_interlayer_distance(
                    input_file, outpath, float(new_z)
                )

    def _change_interlayer_distance(
        self, input_file: str, output_file: str, new_z: float
    ) -> None:
        """Write one CIF with a rescaled $z$ lattice vector.

        Args:
            input_file: Path to the source CIF.
            output_file: Output CIF path.
            new_z: Target interlayer distance in Å.

        Raises:
            ValueError: If the requested ILD cannot accommodate the slab.
        """
        struct = Structure.from_file(input_file)
        lat_old = struct.lattice
        a_vec, b_vec, c_vec_old = lat_old.matrix

        z_len_old = _calculate_ild(lat_old)

        fz = struct.frac_coords[:, 2]
        z0 = _unwrap_fractional_z(fz)
        fz_unwrapped = np.mod(fz - z0, 1.0)
        thickness = (np.max(fz_unwrapped) - np.min(fz_unwrapped)) * z_len_old

        if new_z < thickness:
            raise ValueError(
                f"New ILD {new_z:.4f} Å < slab thickness {thickness:.4f} Å; cannot fit."
            )

        scale_factor = new_z / z_len_old
        new_c_vec = c_vec_old * scale_factor
        lat_new = Lattice([a_vec, b_vec, new_c_vec])

        frac_raw = lat_new.get_fractional_coords(struct.cart_coords)
        fz_new = frac_raw[:, 2]
        zmin_f = np.min(fz_new)
        zmax_f = np.max(fz_new)
        z_mid_f = (zmin_f + zmax_f) / 2
        delta_f = 0.5 - z_mid_f
        fz_centered = fz_new + delta_f

        fx = np.mod(frac_raw[:, 0], 1.0)
        fy = np.mod(frac_raw[:, 1], 1.0)
        frac_final = np.column_stack([fx, fy, fz_centered])

        new_struct = Structure(
            lattice=lat_new,
            species=struct.species,
            coords=frac_final.tolist(),
            coords_are_cartesian=False,
        )
        CifWriter(new_struct).write_file(output_file, mode="wt")


class IlsSerr:
    r"""Generate serrated interlayer-slipping structures.

    For serrated stacking, a $2\times$ supercell is generated along the stacking
    direction and one layer is displaced laterally relative to the other. This
    preserves a bilayer representation while scanning the interlayer slipping
    (ILS) magnitude along a fixed in-plane direction.

    If the maximum ILS value or slip direction is not supplied explicitly, the
    default values are derived automatically from the parent unit cell.
    """

    def run(
        self,
        input_folder: str,
        output_folder: str,
        topo: str,
        cof_name: str | None = None,
        ils_length_step: float = 1.0,
        ils_length_start: float = 0.0,
        ils_length_end: float | None = None,
        ils_angle: float | None = None,
        print_shift: bool = False,
        slip_path: str | None = None,
    ) -> None:
        """Generate serrated ILS variants for all input structures.

        The lateral displacement is scanned from ``ils_length_start`` to
        ``ils_length_end`` using ``ils_length_step``. The shift direction is defined by
        ``ils_angle``.

        When ``ils_length_end`` or ``ils_angle`` is omitted, the corresponding
        default is derived from the first input structure. An automatic endpoint
        replaces the preceding grid point if their separation is below 0.1 Å.

        Args:
            input_folder: Folder containing ILD-modified CIF structures.
            output_folder: Destination folder for serrated structures.
            topo: Topology selector used to determine the default ILS shift. Allowed
                values are ``"hcb"``, ``"sql"``, ``"sql_ab"``, ``"hcb_ab"``, and ``"kgm"``.
            cof_name: Optional COF name used for standardized output filenames.
                Defaults to ``None``.
            ils_length_step: Positive slip increment in Å. Defaults to ``1.0``.
            ils_length_start: Nonnegative starting slip magnitude in Å. Defaults to ``0.0``.
            ils_length_end: Nonnegative endpoint magnitude in Å. Defaults to
                the topology-derived length when omitted.
            ils_angle: Degrees counterclockwise from a, viewed from +a × b.
                Defaults to the topology direction. Add 180° to reverse a scan.
            print_shift: Whether to print automatically determined shift parameters.
                Defaults to ``False``.
            slip_path: SQL endpoint: ``"a/2"``, ``"b/2"`` or ``"(a+b)/2"``.
                Defaults to ``"(a+b)/2"`` for ``sql`` and ``"a/2"`` for ``sql_ab``.
                Other topologies use their usual shift. Explicit ``ils_length_end``
                and ``ils_angle`` override the corresponding defaults.

        Raises:
            ValueError: If a slip bound is negative, the step is nonpositive,
                or the topology or slip path is unsupported.
        """
        _write_slip_folder(
            input_folder,
            output_folder,
            topo,
            "serr",
            cof_name,
            ils_length_start,
            ils_length_end,
            ils_length_step,
            ils_angle,
            slip_path,
            print_shift=print_shift,
        )


class IlsIncl:
    """Generate inclined interlayer-slipping structures.

    For inclined stacking, interlayer slipping (ILS) is encoded directly in the
    lattice geometry by adding in-plane components to the stacking lattice vector.
    This produces a continuous lateral offset between periodically repeated layers
    without explicitly constructing a bilayer supercell.

    If the maximum ILS value or slip direction is not supplied explicitly, the
    default values are derived automatically from the parent unit cell.
    """

    def run(
        self,
        input_folder: str,
        output_folder: str,
        topo: str,
        cof_name: str | None = None,
        ils_length_start: float = 0.0,
        ils_length_end: float | None = None,
        ils_length_step: float = 1.0,
        ils_angle: float | None = None,
        print_shift: bool = False,
        slip_path: str | None = None,
    ) -> None:
        """Generate inclined ILS variants for all input structures.

        The lateral displacement is scanned from ``ils_length_start`` to
        ``ils_length_end`` using ``ils_length_step``. The shift direction is defined by
        ``ils_angle``.

        When ``ils_length_end`` or ``ils_angle`` is omitted, the corresponding
        default is derived from the first input structure. An automatic endpoint
        replaces the preceding grid point if their separation is below 0.1 Å.

        Args:
            input_folder: Folder containing ILD-modified CIF structures.
            output_folder: Destination folder for inclined structures.
            topo: Topology selector used to determine the default ILS shift. Allowed
                values are ``"hcb"``, ``"sql"``, ``"sql_ab"``, ``"hcb_ab"``, and ``"kgm"``.
            cof_name: Optional COF name used for standardized output filenames.
                Defaults to ``None``.
            ils_length_start: Nonnegative starting slip magnitude in Å. Defaults to ``0.0``.
            ils_length_end: Nonnegative endpoint magnitude in Å. Defaults to
                the topology-derived length when omitted.
            ils_length_step: Positive slip increment in Å. Defaults to ``1.0``.
            ils_angle: Degrees counterclockwise from a, viewed from +a × b.
                Defaults to the topology direction. Add 180° to reverse a scan.
            print_shift: Whether to print automatically determined shift parameters.
                Defaults to ``False``.
            slip_path: SQL endpoint: ``"a/2"``, ``"b/2"`` or ``"(a+b)/2"``.
                Defaults to ``"(a+b)/2"`` for ``sql`` and ``"a/2"`` for ``sql_ab``.
                Other topologies use their usual shift. Explicit ``ils_length_end``
                and ``ils_angle`` override the corresponding defaults.

        Raises:
            ValueError: If a slip bound is negative, the step is nonpositive,
                or the topology or slip path is unsupported.
        """
        _write_slip_folder(
            input_folder,
            output_folder,
            topo,
            "incl",
            cof_name,
            ils_length_start,
            ils_length_end,
            ils_length_step,
            ils_angle,
            slip_path,
            print_shift=print_shift,
        )


class CreateMatrix:
    """Generate the ILD/ILS stacking matrix used for energy-landscape screening.

    ``CreateMatrix`` combines a systematic interlayer-distance (ILD) scan with an
    interlayer-slipping (ILS) scan to generate the reduced-dimensional structure
    matrix used by COF-Landscaper.

    Two stacking representations are supported:

    - ``"serr"``: a serrated bilayer in which one layer is displaced laterally;
    - ``"incl"``: an inclined unit cell in which the lateral offset is encoded in
        the stacking lattice vector.

    ``mode="both"`` generates both representations.

    The default ILD scan spans 3.0–4.0 Å in 0.1 Å steps. The ILS scan begins at
    0 Å and, unless overridden, extends to the automatically determined default ILS
    shift for the selected topology. If this endpoint is less than 0.1 Å beyond
    the preceding sample, only the endpoint is kept. At 0.1 Å both are kept.
    Each SQL run scans one ``slip_path``. The default is ``"(a+b)/2"`` for
    ``sql`` and ``"a/2"`` for ``sql_ab``. Use separate workflow roots for different
    directions because the filenames encode slip magnitude but omit the angle.
    Opposite slips can produce distinct inclined stacks for asymmetric or
    nonplanar layers. For serrated stacks of identical layers, reversing the
    slip exchanges the two layers under a periodic translation.

    Generated structures are written to
    ``{cof_name}/2_{cof_name}_matrix/{serr|incl}`` and are intended for subsequent
    single-point energy evaluation.
    """

    def __init__(
        self,
        ild_start: float = 3.0,
        ild_end: float = 4.0,
        ild_step: float = 0.1,
        ils_length_start: float = 0.0,
        ils_length_end: float | None = None,
        ils_length_step: float = 1.0,
        ils_angle: float | None = None,
        print_shift: bool = False,
        slip_path: str | None = None,
    ) -> None:
        """Configure the ILD/ILS stacking scan.

        Args:
            ild_start: Minimum interlayer distance in Å. Defaults to ``3.0``.
            ild_end: Maximum interlayer distance in Å. Defaults to ``4.0``.
            ild_step: Interlayer-distance step size in Å. Defaults to ``0.1``.
            ils_length_start: Nonnegative starting slip magnitude in Å. Defaults to ``0.0``.
            ils_length_end: Nonnegative endpoint magnitude in Å. Defaults to
                the topology-derived length when omitted.
            ils_length_step: Positive slip increment in Å. Defaults to ``1.0``.
            ils_angle: Degrees counterclockwise from a, viewed from +a × b.
                Defaults to the topology direction. Add 180° to reverse a scan.
            print_shift: Whether to print automatically determined ILS-shift parameters.
                Defaults to ``False``.
            slip_path: SQL endpoint: ``"a/2"``, ``"b/2"`` or ``"(a+b)/2"``.
                Defaults to ``"(a+b)/2"`` for ``sql`` and ``"a/2"`` for ``sql_ab``.
                Other topologies use their usual shift. Explicit ``ils_length_end``
                and ``ils_angle`` override the corresponding defaults.

        Raises:
            ValueError: If a slip bound is negative or the step is nonpositive.
        """
        _validate_slip_range(ils_length_start, ils_length_end, ils_length_step)
        self._ild_start = ild_start
        self._ild_end = ild_end
        self._ild_step = ild_step
        self._ils_length_start = ils_length_start
        self._ils_length_end = ils_length_end
        self._ils_length_step = ils_length_step
        self._ils_angle = ils_angle
        self._print_shift = print_shift
        self._slip_path = slip_path

    def run(
        self,
        cof_name: str,
        topo: str,
        mode: str = "both",
        input_cif: str | None = None,
        output_base_folder: str | None = None,
    ) -> None:
        """Generate the ILD/ILS matrix for a COF.

        The method starts from the preoptimized single-layer structure, generates the
        requested interlayer-distance scan, and then applies serrated and/or inclined
        interlayer slipping according to ``mode``.

        By default, the input structure is read from
        ``{cof_name}/1_{cof_name}_single_layer/{cof_name}_preopt.cif`` and generated
        structures are written under
        ``{cof_name}/2_{cof_name}_matrix/{serr|incl}``.

        Args:
            cof_name: COF name used for default workflow folder and file naming.
            topo: Topology selector used to determine the default ILS shift.
                Allowed values are ``"hcb"``, ``"sql"``, ``"sql_ab"``, ``"hcb_ab"``, and ``"kgm"``.
            mode: Stacking modes to generate. Defaults to ``"both"``.
            input_cif: Optional preoptimized input CIF path. Defaults to
                ``{cof_name}/1_{cof_name}_single_layer/{cof_name}_preopt.cif``.
            output_base_folder: Optional matrix output-base override. Defaults to
                ``{cof_name}/2_{cof_name}_matrix``.

        The input must contain one isolated layer. Its vacuum cell shear is
        removed after unwrapping, preserving corrugation and basal geometry.
        For a sheared cell the full basal endpoint can change the final filename
        or point count relative to an older Cartesian XY-projected matrix.

        Existing CIFs are retained if their cell and ordered sites agree within
        CIF writing precision. Use separate workflow roots for distinct layer
        geometries, slip directions, grids or calculator settings.

        Raises:
            ValueError: If a filename collides, existing CIFs conflict, or a selector is invalid.
            FileNotFoundError: If the resolved preoptimized input CIF is missing.
        """
        mode = mode.lower()
        if mode not in {"incl", "serr", "both"}:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")

        input_preopt = input_cif or os.path.join(
            cof_name,
            f"1_{cof_name}_single_layer",
            f"{cof_name}_preopt.cif",
        )
        if not os.path.exists(input_preopt):
            raise FileNotFoundError(f"Missing input CIF: {input_preopt}")
        output_base_folder_used = output_base_folder or f"2_{cof_name}_matrix"
        output_base_path = Path(output_base_folder_used)
        if not output_base_path.is_absolute() and (
            not output_base_path.parts or output_base_path.parts[0] != cof_name
        ):
            output_base_path = Path(cof_name) / output_base_path

        layer = _read_layer(input_preopt)
        heights = _generate_values(
            self._ild_start, self._ild_end, self._ild_step
        )
        if len({_z_tag(h) for h in heights}) != len(heights):
            raise ValueError(
                "Duplicate target filename: this grid has multiple values with the same 0.1 Å filename tag."
            )
        slips, direction = _slip_scan(
            layer,
            topo,
            self._slip_path,
            self._ils_length_start,
            self._ils_length_end,
            self._ils_length_step,
            self._ils_angle,
            print_shift=self._print_shift,
        )
        modes = ["incl", "serr"] if mode == "both" else [mode]
        with tempfile.TemporaryDirectory() as pending_dir:
            for tag in modes:
                pending = Path(pending_dir) / tag
                pending.mkdir()
                for height in heights:
                    for slip in slips:
                        name = f"{cof_name}_{_z_tag(height)}_L{_slug(slip)}_{tag}.cif"
                        stack = _stack_layer(
                            layer, height, slip, direction, tag
                        )
                        write_structure_sites(pending / name, stack)

            # Preflight both modes before publishing any files.
            for tag in modes:
                pending = Path(pending_dir) / tag
                for old in (output_base_path / tag).glob("*.cif"):
                    new = pending / old.name
                    if not new.is_file() or not _same_matrix_cif(old, new):
                        raise ValueError(
                            f"Incompatible existing matrix CIF {old}. Use a separate workflow root for different layer geometries, grids, slip directions or calculators. "
                            "To rerun a bundled example, copy the notebook and its input folders into a fresh directory."
                        )
            for tag in modes:
                target = output_base_path / tag
                target.mkdir(parents=True, exist_ok=True)
                for new in (Path(pending_dir) / tag).glob("*.cif"):
                    if not (target / new.name).exists():
                        shutil.copy2(new, target / new.name)
