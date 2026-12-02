"""Site lineage in fully expanded, ordered P1 stacking CIFs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read
from ase.io.cif import parse_cif
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter

from .ild_ils_utils import _basal_frame
from .utilities import positive_layer_count

SITE_ID = "cof_site_id"
_PATTERN = re.compile(
    r"([A-Z][a-z]?)CL(0|[1-9]\d*)L(0|[1-9]\d*)P([1-9]\d*)N([1-9]\d*)"
)


def site_label(
    symbol: str, parent: int, layer: int, parents: int, layers: int
) -> str:
    """Encode copy lineage and expected cell cardinality in an existing CIF label."""
    return f"{symbol}CL{parent}L{layer}P{parents}N{layers}"


def site_map(labels, symbols) -> np.ndarray:
    """Return raw row indices indexed by (parent, layer), checking the complete map."""
    if len(labels) != len(symbols):
        raise ValueError(
            "Missing stacking identities for explicit atomic sites."
        )
    entries = []
    shape = None
    for label, symbol in zip(labels, symbols, strict=True):
        match = _PATTERN.fullmatch(str(label))
        if match is None or match[1] != symbol:
            raise ValueError(
                f"Missing or invalid stacking identity {label!r} for {symbol}."
            )
        p, layer, parents, layers = map(int, match.groups()[1:])
        if (shape and shape != (parents, layers)) or parents * layers != len(
            labels
        ):
            raise ValueError(
                "Incomplete or inconsistent stacking identity dimensions."
            )
        shape = parents, layers
        if p >= parents or layer >= layers:
            raise ValueError(
                "Stacking identity outside declared parent/layer range."
            )
        entries.append((p, layer))
    if shape is None or len(set(entries)) != len(entries):
        raise ValueError("Empty or duplicate stacking identities.")
    index = np.empty(shape, dtype=int)
    index[tuple(np.array(entries).T)] = np.arange(len(entries))
    elements = np.asarray(symbols)[index]
    if np.any(elements != elements[:, :1]):
        raise ValueError(
            "Inconsistent element for corresponding parent sites."
        )
    return index


def layer_count(atoms: Atoms) -> int:
    """Count layers only from complete, verified parent/layer identities."""
    return site_map(
        atoms.arrays.get(SITE_ID, []), atoms.get_chemical_symbols()
    ).shape[1]


def prepare_opt_layers(atoms: Atoms, target: int) -> Atoms:
    """Periodically extend the full stored c vector for stage-4 optimisation."""
    target = positive_layer_count(target, "target_layers")
    layers = layer_count(atoms)
    if target % layers:
        raise ValueError(
            f"Requested {target} layers must be an integer multiple of the verified input count {layers}."
        )
    if target == layers:
        return atoms
    structure: Structure = AseAtomsAdaptor.get_structure(atoms)
    return AseAtomsAdaptor.get_atoms(
        identified_supercell(structure, (1, 1, target // layers))
    )


def check_existing_layers(path: Path, expected: int) -> None:
    """Protect an existing result against incompatible or unverified multiplicity."""
    if path.exists():
        try:
            actual = layer_count(read_sites(path, required=True))
            if actual != expected:
                raise ValueError(
                    f"existing cell has {actual} layers, requested {expected}"
                )
        except ValueError as exc:
            raise ValueError(
                f"{path}: {exc}. Use a fresh calculation directory or explicitly remove the previous results."
            ) from exc


def read_sites(
    path: str | Path, *, p1: bool = False, required: bool = False
) -> Atoms:
    """Read explicit CIF atom rows without symmetry expansion for identified structures."""
    if Path(path).suffix.lower() != ".cif" and not (p1 or required):
        return cast("Atoms", read(path))
    blocks = [
        b for b in parse_cif(str(path), reader="ase") if b.has_structure()
    ]
    if len(blocks) > 1 and not (p1 or required):
        blocks = blocks[-1:]  # Match the ordinary ASE read() selection.
    if len(blocks) != 1:
        raise ValueError(f"Expected one explicit structure in {path}.")
    b = blocks[0]
    labels = b.get("_atom_site_label", [])
    identified = any(
        re.match(r"^[A-Z][a-z]?CL\d", str(label)) for label in labels
    )
    if not (p1 or required or identified):
        return b.get_atoms()
    names = (
        "_space_group_name_h-m_alt",
        "_symmetry_space_group_name_h-m",
        "_space_group_name_hall",
        "_space_group_name_h-m",
        "_symmetry_space_group_name_hall",
    )
    numbers = (
        "_space_group_it_number",
        "_space_group.it_number",
        "_symmetry_int_tables_number",
    )
    operations = (
        "_space_group_symop_operation_xyz",
        "_space_group_symop.operation_xyz",
        "_symmetry_equiv_pos_as_xyz",
    )
    if (
        not any(k in b for k in (*names, *numbers, *operations))
        or any(
            str(b[k]).replace(" ", "").lower() != "p1" for k in names if k in b
        )
        or any(str(b[k]) != "1" for k in numbers if k in b)
        or any(
            [
                str(op).replace(" ", "").lower()
                for op in np.atleast_1d(b[k]).tolist()
            ]
            != ["x,y,z"]
            for k in operations
            if k in b
        )
        or np.any(
            np.asarray(b.get("_atom_site_symmetry_multiplicity", [1]), float)
            != 1
        )
    ):
        raise ValueError(f"Expected fully expanded P1 sites in {path}.")
    if np.any(np.asarray(b.get("_atom_site_occupancy", [1]), float) != 1):
        raise ValueError(f"Stacking requires full occupancy in {path}.")
    symbols = b.get("_atom_site_type_symbol", [])
    if not symbols or any(
        s not in atomic_numbers or s == "X" for s in symbols
    ):
        raise ValueError(
            f"Missing or invalid _atom_site_type_symbol in {path}."
        )
    atoms = b.get_unsymmetrized_structure()
    atoms.pbc = True
    _basal_frame(atoms.cell.array)
    if not np.isfinite(atoms.positions).all():
        raise ValueError(f"Invalid lattice or coordinates in {path}.")
    if identified or required:
        site_map(labels, symbols)
        atoms.new_array(SITE_ID, np.asarray(labels, dtype=str))
    return atoms


def write_sites(path: str | Path, atoms: Atoms) -> None:
    """Serialize atom-aligned identities explicitly when ASE writes a CIF."""
    if SITE_ID in atoms.arrays and Path(path).suffix.lower() == ".cif":
        labels = atoms.arrays[SITE_ID].tolist()
        site_map(labels, atoms.get_chemical_symbols())
        atoms.write(path, labels=[labels])
    else:
        atoms.write(path)


def read_structure_sites(path: str | Path, *, p1: bool = False) -> Structure:
    """Retain both pymatgen site labels and transferable per-atom properties."""
    atoms = read_sites(path, p1=p1)
    if SITE_ID in atoms.arrays:
        struct: Structure = AseAtomsAdaptor.get_structure(atoms)
        for site, label in zip(struct, atoms.arrays[SITE_ID], strict=True):
            site.label = str(label)
    else:
        struct = Structure.from_file(path, frac_tolerance=0)
        if p1 and len(struct) != len(atoms):
            raise ValueError(
                "Single-layer CIF sites were merged during parsing."
            )
    return struct


def write_structure_sites(path: str | Path, struct: Structure) -> None:
    """Encode the native site property even after an ASE–pymatgen conversion."""
    writer = CifWriter(struct)
    labels = struct.site_properties.get(SITE_ID)
    if labels is not None:
        site_map(labels, [s.species_string for s in struct])
        # The default full-P1 writer iterates sites in structure order. Set
        # its label column explicitly, including for sites carrying magmoms.
        block = next(iter(writer.cif_file.data.values()))
        block.data["_atom_site_label"] = [str(label) for label in labels]
    writer.write_file(path)


def identified_supercell(
    structure: Structure, size: tuple[int, int, int]
) -> Structure:
    """Propagate parent and layer IDs through positive diagonal replication."""
    labels = structure.site_properties.get(SITE_ID, structure.labels)
    if not any(_PATTERN.fullmatch(str(s)) for s in labels):
        return structure * size
    if any(n < 1 for n in size):
        raise ValueError(
            "Identified supercells require positive replication factors."
        )
    index = site_map(labels, [s.species_string for s in structure])
    parents, layers = index.shape
    lookup = {
        labels[i]: (parent, layer, i)
        for (parent, layer), i in np.ndenumerate(index)
    }
    source = structure.copy()
    source.add_site_property(SITE_ID, labels)
    result = source * size
    new_labels = []
    for site in result:
        parent, layer, i = lookup[site.properties[SITE_ID]]
        images = (
            np.rint(site.frac_coords * size - structure[i].frac_coords).astype(
                int
            )
            % size
        )
        ia, ib, ic = images
        label = site_label(
            site.species_string,
            parent + parents * (ia + size[0] * ib),
            layer + layers * ic,
            parents * size[0] * size[1],
            layers * size[2],
        )
        site.label = label
        new_labels.append(label)
    result.add_site_property(SITE_ID, new_labels)
    return result
