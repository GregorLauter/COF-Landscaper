"""Construct single-layer 2D COF structures from node and linker XYZ inputs.

This module prepares PORMAKE-compatible molecular building blocks, assembles
single-layer covalent organic frameworks for the supported topologies, and
writes unoptimized CIF structures for subsequent geometry preoptimization and
stacking-landscape generation.

Connection points in the input XYZ fragments are marked with helium atoms
(``He``), which are converted internally into PORMAKE-compatible connection
sites during preprocessing.
"""

import os
import shutil
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, cast

import ase.io
import numpy as np
from ase.atoms import Atoms
from ase.neighborlist import NeighborList, natural_cutoffs
from pymatgen.core import Structure

from ._pormake import BuildingBlock, Framework, Topology, pm
from .ild_ils_matrix import ChangeIld
from .ild_ils_utils import _unwrap_fractional_z

DEFAULT_X_SCALE = 0.8
# Relative conditioning threshold for the molecular plane and projected triangle area.
_PLANE_RTOL = 1e-6
_NODE_RMSD_ATOL = 1e-12
_DIRECTION_TOL = 1e-12
TOPOLOGY_INPUT_COUNTS = {
    "hcb": {"nodes": 1, "linkers": 1, "node_sites": 3},
    "sql": {"nodes": 1, "linkers": 1, "node_sites": 4},
    "sql_ab": {"nodes": 2, "linkers": 0, "node_sites": 4},
    "hcb_ab": {"nodes": 2, "linkers": 0, "node_sites": 3},
    "kgm": {"nodes": 1, "linkers": 1, "node_sites": 4},
}


def _package_topology_dir() -> Path:
    """Return the package-local topology directory path.

    Returns:
        Path to the directory containing bundled topology files.
    """
    return Path(__file__).resolve().parent.parent / "database" / "topologies"


def _topology_cache_dir() -> Path:
    """Return the first writable topology cache directory path."""
    roots: list[Path] = []
    cache_root = os.environ.get("XDG_CACHE_HOME")
    if cache_root:
        roots.append(Path(cache_root))
    roots.append(Path.home() / ".cache")
    roots.append(Path(tempfile.gettempdir()))

    attempted: list[Path] = []
    for root in roots:
        candidate = root / "coflandscaper" / "topologies"
        attempted.append(candidate)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            marker = candidate / ".write_check"
            marker.write_text("ok", encoding="utf-8")
            marker.unlink()
        except OSError:
            continue
        return candidate

    attempted_text = ", ".join(str(path) for path in attempted)
    raise PermissionError(
        "Unable to create a writable topology cache directory. Tried: "
        f"{attempted_text}"
    )


def _sync_topology_cache(cache_dir: Path, source_dir: Path) -> None:
    """Sync packaged topology files into a writable cache directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    patterns = ("*.cgd", "*.pickle")
    for pattern in patterns:
        for src in source_dir.glob(pattern):
            dst = cache_dir / src.name
            should_copy = True
            if dst.exists():
                try:
                    if (
                        src.stat().st_mtime <= dst.stat().st_mtime
                        and src.read_bytes() == dst.read_bytes()
                    ):
                        should_copy = False
                except OSError:
                    should_copy = True
            if should_copy:
                shutil.copy2(src, dst)


class PackageDatabase(pm.Database):
    """PORMAKE database wrapper using the topology files bundled with COF-Landscaper.

    Bundled topology files are copied to a writable cache directory before being
    used by PORMAKE. A custom topology or building-block directory can be supplied
    when required.

    Args:
        topo_dir: Optional topology-directory override. Defaults to ``None``,
            which uses the topology files bundled with COF-Landscaper.
        bb_dir: Optional PORMAKE building-block directory. Defaults to ``None``.

    Returns:
        None.
    """

    def __init__(
        self,
        topo_dir: str | os.PathLike[str] | None = None,
        bb_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if topo_dir is None:
            cache_dir = _topology_cache_dir()
            _sync_topology_cache(cache_dir, _package_topology_dir())
            default_topo_dir = cache_dir
        else:
            default_topo_dir = topo_dir
        super().__init__(topo_dir=default_topo_dir, bb_dir=bb_dir)


def _clockwise_node_order(topology: Topology, slot: int) -> np.ndarray:
    """Order periodic half-edges clockwise from −a as viewed from +a × b."""
    a, b = topology.atoms.cell[:2]
    normal = np.cross(a, b)
    length = np.linalg.norm(normal)
    if length <= _DIRECTION_TOL * np.linalg.norm(a) * np.linalg.norm(b):
        raise ValueError(f"Undefined topology plane at node slot {slot}.")
    x = a / np.linalg.norm(a)
    y = np.cross(normal / length, x)
    rays = np.asarray(
        [n.distance_vector for n in topology.neighbor_list[slot]]
    )
    horizontal, vertical = -rays @ x, rays @ y
    if np.any(
        np.hypot(horizontal, vertical)
        <= _DIRECTION_TOL * np.linalg.norm(rays, axis=1)
    ):
        raise ValueError(f"Undefined in-plane direction at node slot {slot}.")
    angles = np.arctan2(vertical, horizontal)
    # Both sides of the branch cut on -a must denote the first ray.
    angles[np.abs(angles) <= _DIRECTION_TOL] = 0
    angles %= 2 * np.pi
    order = np.argsort(angles)
    gaps = np.diff(angles[order], append=angles[order[0]] + 2 * np.pi)
    if np.any(gaps <= _DIRECTION_TOL):
        raise ValueError(
            f"Indistinguishable outgoing directions at node slot {slot}."
        )
    return order


def _node_permutation(
    topology: Topology,
    slot: int,
    block: BuildingBlock,
    supplied: Sequence[int] | None = None,
) -> list[int]:
    """Choose a proper rigid fit, breaking numerical ties in lattice order.

    A permutation maps PORMAKE's native neighbour rows to marker ordinals.
    The tie-break uses the markers' original atom indices. An explicit
    assignment restricts the fit to that permutation.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        target = topology.local_structure(slot).positions
        markers = block.local_structure().positions
    count = len(target)
    if count not in (3, 4) or markers.shape != (count, 3):
        raise ValueError(
            f"Incompatible node marker count at slot {slot}: expected {count}, found {len(markers)}."
        )
    if not (np.isfinite(target).all() and np.isfinite(markers).all()):
        raise ValueError(
            f"Undefined connection direction at node slot {slot}."
        )

    if supplied is None:
        choices = np.array(list(permutations(range(count))))
    else:
        indices = np.asarray(supplied)
        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or not np.array_equal(np.sort(indices), np.arange(count))
        ):
            raise ValueError(
                f"Invalid explicit permutation at node slot {slot}: {supplied}."
            )
        choices = indices[None, :]

    # Batched Kabsch fits for row vectors. Correct the last singular axis
    # to exclude reflections, then score the rotated coordinates directly.
    paired = markers[choices]
    left, singular, right = np.linalg.svd(paired.transpose(0, 2, 1) @ target)
    handedness = np.sign(np.linalg.det(left @ right))
    left[:, :, -1] *= handedness[:, None]
    residual = paired @ (left @ right) - target
    rmsd = np.sqrt(np.sum(residual**2, axis=(1, 2)) / count)
    tied = np.flatnonzero(rmsd <= rmsd.min() + _NODE_RMSD_ATOL)
    winner = tied[0]
    if len(tied) > 1:
        order = _clockwise_node_order(topology, slot)
        winner = min(
            tied,
            key=lambda i: tuple(
                block.connection_point_indices[choices[i, order]]
            ),
        )

    # Two independent axes determine a proper rotation, including for planar
    # nodes. A reflected fit also needs a unique least singular axis.
    s1, s2, s3 = singular[winner]
    if s2 + handedness[winner] * s3 <= _DIRECTION_TOL * s1:
        raise ValueError(
            f"Rank-deficient or unresolved node orientation at slot {slot}."
        )
    if len(tied) > 1 and any(
        np.linalg.norm(markers[i] - markers[j]) <= _DIRECTION_TOL
        for i, j in combinations(range(count), 2)
    ):
        raise ValueError(
            f"Indistinguishable marker directions at node slot {slot}; "
            "supply an explicit permutation."
        )
    return choices[winner].tolist()


class CofLandscaperBuilder(pm.Builder):
    """PORMAKE builder with deterministic node assignments and linker planes.

    After normal framework assembly, linker building blocks are rotated about their
    connection axes so that their molecular planes are aligned consistently with
    the plane of the 2D topology.
    """

    def build(
        self,
        topology: Topology,
        bbs: Sequence[BuildingBlock | None],
        permutations: Mapping[int, Sequence[int]] | None = None,
        **kwargs: Any,
    ) -> Framework:
        """Build a PORMAKE framework and apply linker-plane alignment.

        Three- and four-connected nodes use best-fit proper rotations. Fits
        within 1e-12 dimensionless RMSD of the best are resolved by input
        marker order clockwise from −a, viewed from +a × b. Explicit slot
        permutations take precedence. PORMAKE then assembles the framework. A
        COF-Landscaper postprocessing step then aligns each explicit linker's
        best-fit plane using the real-atom order of its prepared fragment.
        Collinear linkers on the connection axis need no rotation.

        Args:
            topology: PORMAKE topology used for framework construction.
            bbs: Building blocks assigned to topology slots.
            permutations: Optional connection-point permutations. Defaults to ``None``.
            **kwargs: Additional keyword arguments passed to ``pm.Builder.build``.

        Returns:
            Constructed framework after linker-plane alignment.

        Raises:
            ValueError: A node assignment or rotation is unresolved, or a
                linker needs a roll but its plane, ordered triangle
                or projected normal is numerically unresolved.
        """
        assignments = dict(permutations or {})
        for slot in topology.node_indices:
            node = bbs[slot]
            if node is None:
                raise ValueError(
                    f"Missing node building block at slot {slot}."
                )
            assignments[slot] = _node_permutation(
                topology, slot, node, assignments.get(slot)
            )

        # PORMAKE rotates copies of these blocks without reordering their atoms.
        triangles = {}
        for edge in topology.edge_indices:
            block = bbs[edge]
            if block is not None:
                triangles[edge] = self._linker_triangle(block)
        framework = super().build(
            topology=topology,
            bbs=bbs,
            permutations=assignments,
            **kwargs,
        )
        self._post_align_linker_planes(framework, triangles)
        return framework

    @staticmethod
    def _plane_normal(points: np.ndarray) -> np.ndarray:
        """Fit all prepared coordinates, rejecting an unresolved normal direction."""
        centered = points - points.mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        if len(s) < 3 or s[1] - s[2] <= _PLANE_RTOL * s[0]:
            raise ValueError(
                "Linker has no well-defined best-fit molecular plane."
            )
        return vt[-1]

    @classmethod
    def _linker_triangle(
        cls, block: BuildingBlock
    ) -> tuple[int, int, int] | None:
        """Select an ordered real-atom triangle on the prepared, unplaced block.

        Only an axial fragment can omit alignment: rolling it moves no atom.
        Otherwise the triangle must span a numerically resolved area when
        projected onto the SVD plane, relative to the squared size of the block.
        """
        points = block.atoms.positions
        first, second = points[block.connection_point_indices]
        axis = second - first
        length = np.linalg.norm(axis)
        if length < 1e-8:
            raise ValueError("Linker connection markers coincide.")
        offsets = points - first
        span = np.linalg.norm(offsets, axis=1).max()
        radii = np.linalg.norm(np.cross(offsets, axis / length), axis=1)
        if radii.max() <= 1e-12 * span:
            return None

        normal = cls._plane_normal(points)
        real_indices = np.flatnonzero(block.atoms.numbers).tolist()
        for i, j, k in combinations(real_indices, 3):
            triangle = np.cross(points[j] - points[i], points[k] - points[i])
            if abs(triangle @ normal) > _PLANE_RTOL * span**2:
                return i, j, k
        raise ValueError(
            "Linker needs a well-conditioned triangle of real atoms "
            "to orient its molecular plane."
        )

    @staticmethod
    def _rotate_about_axis(
        positions: np.ndarray,
        axis_point: np.ndarray,
        axis_dir: np.ndarray,
        angle: float,
    ) -> np.ndarray:
        """Rotate positions around an axis using Rodrigues' rotation formula.

        Args:
            positions: Array of Cartesian positions to rotate.
            axis_point: A point on the rotation axis.
            axis_dir: Rotation axis direction vector.
            angle: Rotation angle in radians.

        Returns:
            Rotated Cartesian positions.
        """
        axis = axis_dir / np.linalg.norm(axis_dir)
        x, y, z = axis
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        ident = np.eye(3)
        rot = ident + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
        return axis_point + (positions - axis_point) @ rot.T

    @classmethod
    def _align_edge_to_plane(
        cls,
        edge_positions: np.ndarray,
        r1: np.ndarray,
        r2: np.ndarray,
        target_normal: np.ndarray,
        triangle: tuple[int, int, int],
    ) -> np.ndarray:
        """Rotate one edge building block so its plane matches a target normal.

        Args:
            edge_positions: Cartesian atom positions of the edge building block.
            r1: First point defining the alignment axis.
            r2: Second point defining the alignment axis.
            target_normal: Unit normal to the topology plane.
            triangle: Real-atom indices in prepared fragment order. The fitted
                normal points opposite their ordered cross product.

        Returns:
            Aligned edge positions.
        """
        axis = r2 - r1
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-8:
            raise ValueError("Cannot align a linker on a zero-length edge.")
        axis_u = axis / axis_norm

        edge_normal = cls._plane_normal(edge_positions)
        i, j, k = triangle
        winding = np.cross(
            edge_positions[j] - edge_positions[i],
            edge_positions[k] - edge_positions[i],
        )
        if edge_normal @ winding > 0:
            edge_normal = -edge_normal

        def _proj(v: np.ndarray) -> np.ndarray:
            return v - np.dot(v, axis_u) * axis_u

        a = _proj(edge_normal)
        b = _proj(target_normal)
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)
        if a_norm < 1e-8 or b_norm < 1e-8:
            raise ValueError(
                "Plane normal parallel to the linker axis; roll is undefined."
            )
        angle = np.arctan2(axis_u @ np.cross(a, b), a @ b)

        return cls._rotate_about_axis(edge_positions, r1, axis_u, angle)

    @staticmethod
    def _topology_plane_normal(cell: np.ndarray) -> np.ndarray | None:
        """Compute a unit normal from the topology a and b lattice vectors.

        Args:
            cell: Lattice matrix with row vectors `(a, b, c)`.

        Returns:
            Unit normal to the a-b plane, or `None` if degenerate.
        """
        a = cell[0]
        b = cell[1]
        n = np.cross(a, b)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-8:
            return None
        return n / n_norm

    @staticmethod
    def _find_matched_atom_indices(
        topology: Topology,
        located_bbs: Sequence[BuildingBlock | None],
        permutations: Sequence[np.ndarray | None],
        e: int,
    ) -> tuple[int, int]:
        """Find the two connection atom indices matched to a topology edge."""
        n1, n2 = topology.neighbor_list[e]
        i1 = n1.index
        i2 = n2.index

        bb1 = located_bbs[i1]
        bb2 = located_bbs[i2]
        if bb1 is None or bb2 is None:
            raise ValueError(f"Missing building block for topology edge {e}.")

        a1: int | None = None
        a2: int | None = None

        for o, n in enumerate(topology.neighbor_list[i1]):
            s = n.distance_vector + n1.distance_vector
            if np.linalg.norm(s) < 0.01:
                perm = permutations[i1]
                if perm is None:
                    raise ValueError(
                        f"Missing permutation for topology slot {i1}."
                    )
                a1 = int(bb1.connection_point_indices[perm][o])
                break

        for o, n in enumerate(topology.neighbor_list[i2]):
            s = n.distance_vector + n2.distance_vector
            if np.linalg.norm(s) < 0.01:
                perm = permutations[i2]
                if perm is None:
                    raise ValueError(
                        f"Missing permutation for topology slot {i2}."
                    )
                a2 = int(bb2.connection_point_indices[perm][o])
                break

        if a1 is None or a2 is None:
            raise ValueError(
                f"Could not find matched atom indices for edge {e}."
            )

        return a1, a2

    @staticmethod
    def _calc_image(topology, ni, nj, invc: np.ndarray) -> np.ndarray:
        """Calculate the periodic image vector between two topology neighbors.

        Args:
            topology: Topology object containing atomic positions.
            ni: First neighbor descriptor.
            nj: Second neighbor descriptor.
            invc: Inverse cell matrix.

        Returns:
            Fractional image shift vector from `ni` to `nj`.
        """
        i = ni.index
        j = nj.index

        d = nj.distance_vector - ni.distance_vector

        ri = topology.atoms.positions[i]
        rj = topology.atoms.positions[j]

        return (d - (rj - ri)) @ invc

    def _post_align_linker_planes(
        self, framework, triangles: Mapping[int, tuple[int, int, int] | None]
    ) -> None:
        """Apply post-build linker plane alignment directly on framework atoms.

        Args:
            framework: Built framework object with pormake metadata in `info`.
            triangles: Input-order anchor for each explicit linker, or None
                when all its atoms lie on its connection axis.
        """
        info = framework.info
        topology = info["topology"]
        located_bbs = info["located_bbs"]
        permutations = info["permutations"]

        topo_normal = self._topology_plane_normal(topology.atoms.cell)
        if topo_normal is None:
            if any(anchor is not None for anchor in triangles.values()):
                raise ValueError(
                    "Cannot orient linkers in a degenerate topology plane."
                )
            return

        cell = topology.atoms.cell
        invc = np.linalg.inv(cell)

        for e in topology.edge_indices:
            edge_bb = located_bbs[e]
            if edge_bb is None:
                continue
            triangle = triangles[e]
            if triangle is None:
                continue

            n1, n2 = topology.neighbor_list[e]
            i1 = n1.index
            i2 = n2.index

            bb1 = located_bbs[i1]
            bb2 = located_bbs[i2]

            a1, a2 = self._find_matched_atom_indices(
                topology, located_bbs, permutations, e
            )
            r1 = bb1.atoms.positions[a1]
            r2 = bb2.atoms.positions[a2]

            image = self._calc_image(topology, n1, n2, invc)
            d = r2 - r1 + image @ cell

            edge_bb.atoms.positions[:] = self._align_edge_to_plane(
                edge_bb.atoms.positions,
                r1,
                r1 + d,
                topo_normal,
                triangle,
            )

        bb_atoms_list = [v.atoms for v in located_bbs if v is not None]
        if not bb_atoms_list:
            return

        updated_atoms = bb_atoms_list[0].copy()
        for bb_atoms in bb_atoms_list[1:]:
            updated_atoms += bb_atoms
        updated_atoms.set_pbc(True)
        updated_atoms.set_cell(topology.atoms.cell)
        del updated_atoms[[a.symbol == "X" for a in updated_atoms]]

        if len(updated_atoms) != len(framework.atoms):
            raise ValueError(
                "Aligned atom count mismatch after removing connection atoms."
            )

        framework.atoms.positions[:] = updated_atoms.positions


def _replace_atoms(
    atoms: Atoms, from_symbol: str, to_symbol: str
) -> tuple[Atoms, list[int]]:
    """Replace one element symbol and return updated atoms plus indices.

    Args:
        atoms: ASE atoms object to read.
        from_symbol: Element symbol to replace.
        to_symbol: Replacement element symbol.

    Returns:
        Tuple of updated atoms and replaced atom indices.
    """
    x_indices: list[int] = []
    updated = atoms.copy()

    for i, atom in enumerate(updated):
        if atom.symbol == from_symbol:
            atom.symbol = to_symbol
            x_indices.append(i)

    return updated, x_indices


def _infer_connectivity(
    atoms: Atoms,
    mult: float = 1.1,
) -> list[tuple[int, int]]:
    """Infer undirected atom connectivity using ASE covalent-radius cutoffs."""
    cutoffs = natural_cutoffs(atoms, mult=mult)
    nl = NeighborList(cutoffs, self_interaction=False, bothways=True)
    nl.update(atoms)

    bonds: set[tuple[int, int]] = set()
    for i in range(len(atoms)):
        indices, _offsets = nl.get_neighbors(i)
        for j in indices:
            a, b = sorted((i, int(j)))
            if a != b:
                bonds.add((a, b))
    return sorted(bonds)


def _write_xyz_with_bonds(
    atoms: Atoms,
    x_indices: list[int],
    bonds: list[tuple[int, int]],
    out_path: str,
) -> None:
    """Write a pormake-style XYZ file with bond records.

    Args:
        atoms: ASE atoms containing coordinates and symbols.
        x_indices: Atom indices to mark as connection sites.
        bonds: List of bonded atom index pairs.
        out_path: Destination XYZ file path.
    """
    x_index_set = set(x_indices)
    neighbor_map: dict[int, list[int]] = {i: [] for i in x_indices}
    for i, j in bonds:
        if i in neighbor_map:
            neighbor_map[i].append(j)
        if j in neighbor_map:
            neighbor_map[j].append(i)

    positions = atoms.get_positions()

    with open(out_path, "w") as xyz_file:
        xyz_file.write(f"{len(atoms)}\n")
        xyz_file.write("Molecule\n")

        for i, atom in enumerate(atoms):
            pos = positions[i].copy()
            if i in x_index_set:
                symbol = "X"
                neighbors = neighbor_map.get(i)
                if neighbors:
                    connected_idx = neighbors[0]
                    connected_pos = positions[connected_idx]
                    vector = pos - connected_pos
                    pos = connected_pos + DEFAULT_X_SCALE * vector
            else:
                symbol = atom.symbol

            xyz_file.write(f"{symbol} {pos[0]} {pos[1]} {pos[2]}\n")

        xyz_file.writelines(
            f"{atom1}    {atom2}    S\n" for atom1, atom2 in bonds
        )


def _prepare_xyz_files(
    xyz_files: list[str],
    output_folder: str,
    *,
    expected_markers: int | None = None,
    label: str = "Building block",
) -> list[str]:
    """Prepare explicit XYZ file paths into pormake-compatible XYZ files.

    Args:
        xyz_files: Absolute or relative paths to input .xyz files.
        output_folder: Folder to write prepared XYZ files.
        expected_markers: Required He marker count when known for this slot.
        label: Slot name used in validation errors.

    Returns:
        The list of processed XYZ input file paths.
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    for path in xyz_files:
        atoms = cast("Atoms", ase.io.read(path))
        updated_atoms, x_indices = _replace_atoms(atoms, "He", "H")
        if expected_markers is not None and len(x_indices) != expected_markers:
            raise ValueError(
                f"{label} requires exactly {expected_markers} connection markers (He); "
                f"found {len(x_indices)} in {path}."
            )
        if not x_indices or "X" in atoms.get_chemical_symbols():
            raise ValueError(
                f"Use He atoms to mark connection sites in {path}."
            )
        bonds = _infer_connectivity(updated_atoms)

        base_filename = os.path.basename(os.path.splitext(path)[0] + ".xyz")
        out_path = os.path.join(output_folder, base_filename)
        _write_xyz_with_bonds(updated_atoms, x_indices, bonds, out_path)

    return xyz_files


def _copy_xyz_file_to_folder(input_file: str, output_folder: str) -> str:
    """Copy a single XYZ file into a destination folder.

    Args:
        input_file: Source `.xyz` file path.
        output_folder: Destination directory.

    Returns:
        Path to the copied file in the destination directory.

    Raises:
        FileNotFoundError: If `input_file` does not exist or is not `.xyz`.
    """
    path = Path(input_file)
    if (
        not path.exists()
        or not path.is_file()
        or path.suffix.lower() != ".xyz"
    ):
        raise FileNotFoundError(f"Input xyz file not found: {input_file}")
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    target = Path(output_folder) / path.name
    target.write_text(path.read_text())
    return str(target)


def _normalize_edge_pair(pair: Sequence[int] | np.ndarray) -> tuple[int, int]:
    """Normalize one edge pair into a tuple of two integers.

    Args:
        pair: Edge pair as a sequence or numpy array.

    Returns:
        A tuple of two integers.

    Raises:
        ValueError: If the input cannot be coerced into a 2-element pair.
    """
    arr = np.array(pair, dtype=int).ravel()
    if arr.size != 2:
        raise ValueError(f"Unexpected edge type shape: {pair}")
    return (int(arr[0]), int(arr[1]))


def _normalize_edge_types(
    edge_types: Sequence[Sequence[int]] | np.ndarray,
) -> np.ndarray:
    """Normalize edge-type data into an `(n, 2)` integer array.

    Args:
        edge_types: Edge type data from a topology.

    Returns:
        A numpy array of shape (n, 2) with integer pairs.
    """
    try:
        arr = np.array(edge_types, dtype=int)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr
    except Exception:
        pass
    return np.array([_normalize_edge_pair(p) for p in edge_types], dtype=int)


def _sanitize_edge_types_inplace(
    edge_types: Sequence[Sequence[int]] | np.ndarray,
) -> Sequence[Sequence[int]] | np.ndarray:
    """Convert list-based edge entries to tuple form in place.

    Args:
        edge_types: Edge type data from a topology.

    Returns:
        The sanitized edge types.
    """
    if isinstance(edge_types, np.ndarray):
        if edge_types.dtype == object:
            for idx, val in np.ndenumerate(edge_types):
                if isinstance(val, list):
                    edge_types[idx] = tuple(val)
        return edge_types
    if isinstance(edge_types, list):
        for i, val in enumerate(edge_types):
            if isinstance(val, list):
                edge_types[i] = tuple(val)
            elif isinstance(val, np.ndarray):
                edge_types[i] = tuple(val.tolist())
        return edge_types
    return edge_types


def _center_structure_slab_z(struct: Structure) -> Structure:
    """Center a slab so its midpoint lies at fractional `z = 0.5`.

    Args:
        struct: Input periodic structure.

    Returns:
        Centered structure with symmetric vacuum around the slab.
    """
    lat = struct.lattice
    frac = np.array([site.frac_coords for site in struct.sites], dtype=float)
    fz = frac[:, 2]

    z0 = _unwrap_fractional_z(fz)
    fz_unwrapped = np.mod(fz - z0, 1.0)

    zmin = float(np.min(fz_unwrapped))
    zmax = float(np.max(fz_unwrapped))
    z_mid = 0.5 * (zmin + zmax)

    dz_frac = 0.5 - z_mid
    fz_centered = np.mod(fz_unwrapped + dz_frac, 1.0)
    frac_centered = frac.copy()
    frac_centered[:, 2] = fz_centered

    return Structure(
        lattice=lat,
        species=struct.species,
        coords=frac_centered.tolist(),
        coords_are_cartesian=False,
    )


def _build_cof(
    topo: str,
    node_paths: Sequence[str],
    linker_paths: Sequence[str],
    output_folder: str,
    cof_name: str | None = None,
) -> str:
    """Build one COF structure and write the unoptimized CIF to disk.

    Args:
        topo: Topology name.
        node_paths: Paths to node XYZ files.
        linker_paths: Paths to linker XYZ files.
        output_folder: Output folder for CIF.
        cof_name: Optional COF name for output filename. Defaults to `None`
            (filename falls back to node/linker stems).

    Returns:
        Path to the written CIF file.
    """
    database = PackageDatabase()
    topology = database.get_topo(topo)
    _sanitize_edge_types_inplace(topology.edge_types)
    builder = CofLandscaperBuilder()
    if topo == "sql_ab":
        node_bbs = {
            node_type: pm.BuildingBlock(path)
            for node_type, path in enumerate(node_paths)
        }
        node_indices = np.asarray(topology.node_indices, dtype=int)
        if (
            len(node_indices) != 2
            or set(np.asarray(topology.node_types)[node_indices]) != {0, 1}
            or not np.all(np.asarray(topology.cn)[node_indices] == 4)
        ):
            raise ValueError(
                "Invalid sql_ab scaffold: expected two 4-connected node types."
            )
        cof = builder.build_by_type(topology=topology, node_bbs=node_bbs)
    elif topo == "hcb_ab":
        node_a = pm.BuildingBlock(node_paths[0])
        node_b = pm.BuildingBlock(node_paths[1])
        bbs: list[BuildingBlock | None] = [None] * topology.n_slots
        bbs[0] = node_a
        bbs[1] = node_b
        cof = builder.build(topology=topology, bbs=bbs)
    else:
        edgetype_raw = _normalize_edge_types(topology.edge_types)
        filtered_edge = edgetype_raw[(edgetype_raw != -1).any(axis=1)]
        unique_pairs = set()
        edgetype_filtered = []
        for pair in filtered_edge:
            key = _normalize_edge_pair(pair)
            if key not in unique_pairs:
                unique_pairs.add(key)
                edgetype_filtered.append(key)

        node = pm.BuildingBlock(node_paths[0])
        linker = pm.BuildingBlock(linker_paths[0])
        node_types = np.array(topology.node_types, dtype=int).ravel()
        unique_node_types = sorted({int(t) for t in node_types if t >= 0})
        node_bbs = dict.fromkeys(unique_node_types, node)
        edge_bbs = dict.fromkeys(edgetype_filtered, linker)

        cof = builder.build_by_type(
            topology=topology,
            node_bbs=node_bbs,
            edge_bbs=edge_bbs,
        )

    if cof_name:
        filename = f"{cof_name}_unopt.cif"
    elif linker_paths:
        node_name = Path(node_paths[0]).stem
        linker_name = Path(linker_paths[0]).stem
        filename = f"{node_name}_{linker_name}.cif"
    else:
        node_name_a = Path(node_paths[0]).stem
        node_name_b = Path(node_paths[1]).stem
        filename = f"{node_name_a}_{node_name_b}.cif"

    output_filename = os.path.join(output_folder, filename)
    cof.write_cif(output_filename)
    if topo == "sql":
        centered = _center_structure_slab_z(
            Structure.from_file(output_filename)
        )
        centered.to(filename=output_filename)
    return output_filename


class BuildCOF2D:
    """Construct a single-layer 2D COF from node and linker fragments.

    ``BuildCOF2D`` is the public structure-generation interface of COF-Landscaper.
    Input molecular fragments are supplied as XYZ files with helium atoms (``He``)
    marking the intended connection points. During preprocessing, these markers are
    converted into PORMAKE-compatible connection sites and connectivity information
    is generated automatically.

    Supported topologies are ``"hcb"``, ``"sql"``, ``"sql_ab"``, ``"kgm"``,
    and ``"hcb_ab"``.

    Topology input requirements are:

    - ``hcb``: one 3-connected node and one 2-connected linker;
    - ``sql``: one 4-connected node and one 2-connected linker;
    - ``sql_ab``: two 4-connected node types and no separate linker;
    - ``kgm``: one 4-connected node and one 2-connected linker;
    - ``hcb_ab``: two 3-connected node types and no separate linker.

    For ``sql_ab``, the first node input is A and the second is B; folder
    inputs use alphabetical filename order. Each must have four He markers.

    Unless explicit paths are supplied, node and linker inputs are read from
    ``0_node/`` and ``0_linker/``. The assembled framework is written to
    ``{cof_name}/1_{cof_name}_single_layer/{cof_name}_unopt.cif`` and its
    interlayer distance is set to 15 Å for subsequent single-layer preoptimization.
    """

    def build(
        self,
        topo: str,
        cof_name: str,
        input_nodes: Sequence[str | os.PathLike[str]] | None = None,
        input_linkers: Sequence[str | os.PathLike[str]] | None = None,
        output_folder: str | None = None,
    ) -> list[str]:
        """Build one unoptimized single-layer COF structure.

        The method resolves topology-specific node and linker inputs, preprocesses
        helium-marked XYZ fragments into PORMAKE-compatible building blocks, assembles
        the framework, and writes the resulting CIF to the single-layer workflow
        directory.

        When explicit input paths are not provided, files are read from ``0_node/`` and
        ``0_linker/``. Only the exact number of node and linker files required by the
        selected topology is accepted.

        After construction, the interlayer distance is set to 15 Å before the structure
        is passed to the subsequent geometry preoptimization stage.

        Args:
            topo: Topology selector: ``"hcb"``, ``"sql"``, ``"sql_ab"``, ``"hcb_ab"``, or
                ``"kgm"``.
            cof_name: COF identifier used for workflow folder and file naming.
            input_nodes: Optional explicit node XYZ paths. Defaults to ``None``, which
                reads node files from ``0_node/``.
            input_linkers: Optional explicit linker XYZ paths. Defaults to ``None``,
                which reads linker files from ``0_linker/`` when the topology requires
                linkers. Use an empty list for topologies requiring no linker.
            output_folder: Optional output-directory override. Defaults to
                ``{cof_name}/1_{cof_name}_single_layer``.

        Returns:
            List containing the path to the generated
            ``{cof_name}_unopt.cif`` structure.

        Raises:
            ValueError: If ``topo`` is unsupported or the resolved number of node or
                linker files or He connection markers does not match the topology requirements.
            FileNotFoundError: If explicitly supplied input XYZ files cannot be read.
        """
        if topo not in TOPOLOGY_INPUT_COUNTS:
            raise ValueError(
                "topo must be 'hcb', 'sql', 'sql_ab', 'hcb_ab', or 'kgm'"
            )

        required_nodes = TOPOLOGY_INPUT_COUNTS[topo]["nodes"]
        required_linkers = TOPOLOGY_INPUT_COUNTS[topo]["linkers"]

        def input_paths(
            paths: Sequence[str | os.PathLike[str]] | None, folder: str
        ) -> list[Path]:
            if paths is not None:
                return [Path(path) for path in paths]
            return sorted(
                path for path in Path(folder).glob("*.xyz") if path.is_file()
            )

        nodes = input_paths(input_nodes, "0_node")
        linkers = input_paths(input_linkers, "0_linker")
        if input_linkers is None and not required_linkers and linkers:
            warnings.warn(
                f"Topology '{topo}' ignores linker files in 0_linker/.",
                stacklevel=2,
            )
            linkers = []
        if len(nodes) != required_nodes or len(linkers) != required_linkers:
            raise ValueError(
                f"Topology '{topo}' requires exactly {required_nodes} node file(s) "
                f"and {required_linkers} linker file(s). Found {len(nodes)} node "
                f"file(s) and {len(linkers)} linker file(s). Either keep only "
                "the required files in 0_node/ and 0_linker/, or pass explicit "
                "paths via input_nodes=[...] and input_linkers=[...]."
            )

        with tempfile.TemporaryDirectory() as scratch:
            prepared = []
            for i, path in enumerate([*nodes, *linkers]):
                # Preserve distinct fragments with the same filename.
                slot = Path(scratch) / str(i)
                slot.mkdir()
                is_node = i < required_nodes
                _prepare_xyz_files(
                    [str(path)],
                    str(slot),
                    expected_markers=TOPOLOGY_INPUT_COUNTS[topo]["node_sites"]
                    if is_node
                    else 2,
                    label=f"Topology '{topo}' node {i + 1}"
                    if is_node
                    else f"Topology '{topo}' linker",
                )
                prepared.append(str(slot / f"{path.stem}.xyz"))
            node_paths = prepared[:required_nodes]
            linker_paths = prepared[required_nodes:]

            output_folder_used = output_folder or os.path.join(
                cof_name, f"1_{cof_name}_single_layer"
            )

            Path(output_folder_used).mkdir(parents=True, exist_ok=True)
            output = _build_cof(
                topo,
                node_paths,
                linker_paths,
                output_folder_used,
                cof_name=cof_name,
            )
            ChangeIld()._change_interlayer_distance(
                input_file=output,
                output_file=output,
                new_z=15.0,
            )

            return [output]
