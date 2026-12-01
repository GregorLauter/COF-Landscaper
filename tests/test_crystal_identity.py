from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from coflandscaper import CrystalOpt
from coflandscaper._internal import dft
from coflandscaper._internal.site_identity import (
    SITE_ID,
    read_sites,
    write_sites,
)


def fraction_block(frac: np.ndarray, order: list[int]) -> list[str]:
    return [
        "LATTICE PARAMETERS (ANGSTROMS AND DEGREES)",
        "A B C ALPHA BETA GAMMA",
        "10 10 8 90 90 90",
        "ATOMS IN THE ASYMMETRIC UNIT 4 - ATOMS IN THE UNIT CELL: 4",
        "ATOM X/A Y/B Z/C",
        "*****",
        *[f"{i + 1} T 6 C " + " ".join(map(str, frac[i])) for i in order],
        "",
    ]


def cart_block(frac: np.ndarray, order: list[int]) -> list[str]:
    xyz = frac * [10, 10, 8]
    return [
        "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS (ANGSTROM)",
        "X Y Z",
        "10 0 0",
        "0 10 0",
        "0 0 8",
        "",
        "CARTESIAN COORDINATES - PRIMITIVE CELL",
        "****",
        "ATOM X Y Z",
        "****",
        *[f"{i + 1} 6 C " + " ".join(map(str, xyz[i])) for i in order],
        "",
    ]


@pytest.mark.parametrize("cartesian", [True, False])
def test_identified_crystal_job(tmp_path: Path, *, cartesian: bool) -> None:
    frac = np.array(
        [
            [0.1, 0.2, 0.1],
            [0.23, 0.31, 0.6],
            [0.42, 0.51, 0.08],
            [0.55, 0.62, 0.58],
        ]
    )
    atoms = Atoms("C4", cell=[10, 10, 8], pbc=True, scaled_positions=frac)
    labels = ["CCL0L0P2N2", "CCL0L1P2N2", "CCL1L0P2N2", "CCL1L1P2N2"]
    atoms.new_array(SITE_ID, np.array(labels))
    source = tmp_path / "s.cif"
    write_sites(source, atoms[[3, 0, 1, 2]])
    reader = CrystalOpt()
    job = reader._convert_one(source)
    title = job.read_text().splitlines()[0]
    initial = fraction_block(frac, [2, 0, 1, 3])
    final = frac + np.array(
        [[0.025, 0, 0], [0, 0, 0], [-0.07, 0.02, 0], [0, 0, -0.01]]
    )
    orders = [1, 3, 2, 0]
    lines = [
        title,
        *initial,
        "FINAL OPTIMIZED GEOMETRY",
        *fraction_block(final, orders),
    ]
    if cartesian:
        lines += cart_block(final, orders[::-1])
    out = tmp_path / "s.out"
    out.write_text("\n".join(lines))
    (path,) = reader.extract_structures(
        str(tmp_path), str(tmp_path / "results")
    )
    result = read_sites(path, required=True)
    assert result.arrays[SITE_ID].tolist() == labels
    np.testing.assert_allclose(
        result.get_scaled_positions(), final, atol=1e-12
    )
    for broken in (
        [
            title,
            *fraction_block(frac[[1, 0, 2, 3]], list(range(4))),
            *lines[1 + len(initial) :],
        ],
        [
            title,
            *initial,
            "FINAL OPTIMIZED GEOMETRY",
            *fraction_block(final, [0, 1, 1, 3]),
        ],
        [
            title,
            *initial,
            "FINAL OPTIMIZED GEOMETRY",
            *fraction_block(final, [1, 2, 3]),
        ],
        [s.replace("T 6 C", "T 7 C") for s in lines],
        ["wrong title", *lines[1:]],
    ):
        with pytest.raises(ValueError, match="CRYSTAL"):
            dft._extract_identified_geometry(broken, job)
    job.write_text(job.read_text().replace("6 0.100000000", "6 0.120000000"))
    with pytest.raises(ValueError, match="original indexed input"):
        dft._extract_identified_geometry(lines, job)


def test_archived_crystal23_cartesian_and_fractional_serials() -> None:
    # Unmodified final geometry block from direct DFT COF-LZU-1_z34_L020_serr.
    path = (
        Path(__file__).parent
        / "fixtures/cof-lzu-1/crystal23-final-geometry.txt"
    )
    lines = path.read_text().splitlines()
    a = dft._parse_primary_structure(lines)
    b = dft._parse_fallback_structure(lines)
    assert a is not None
    assert b is not None
    for atoms in (a, b):
        np.testing.assert_array_equal(
            atoms.arrays["crystal_index"], np.arange(1, 133)
        )
        np.testing.assert_allclose(
            atoms.get_scaled_positions(wrap=False)[0] % 1,
            [0.5071785663048, 0.3000519513772, 0.2675835456429],
            atol=1e-10,
            rtol=0,
        )
    np.testing.assert_allclose(
        a.get_scaled_positions(), b.get_scaled_positions(), atol=2e-11, rtol=0
    )
