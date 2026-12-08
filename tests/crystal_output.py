"""Small CRYSTAL23 test outputs using the archived optimisation records."""

from pathlib import Path

import numpy as np
from ase.data import chemical_symbols

from coflandscaper._internal import dft


def fraction_block(
    frac: np.ndarray,
    order: list[int],
    cell: str = "10 10 8 90 90 90",
    numbers: list[int] | None = None,
) -> list[str]:
    numbers = numbers or [6] * len(frac)
    return [
        "LATTICE PARAMETERS (ANGSTROMS AND DEGREES)",
        "A B C ALPHA BETA GAMMA",
        cell,
        f"ATOMS IN THE ASYMMETRIC UNIT {len(frac)} - ATOMS IN THE UNIT CELL: {len(frac)}",
        "ATOM X/A Y/B Z/C",
        "*****",
        *[
            f"{i + 1} T {numbers[i]} {chemical_symbols[numbers[i]]} "
            + " ".join(map(str, frac[i]))
            for i in order
        ],
        "",
    ]


def terminal_text(
    initial, point_geometry, final_geometry, energy, reason="four_tests"
) -> str:
    point = 1 if reason == "first_point_gradient" else 2
    verdict = "CONVERGED"
    checks = [
        "MAX GRADIENT 0.000076 THRESHOLD 0.000450 CONVERGED YES",
        "RMS GRADIENT 0.000023 THRESHOLD 0.000300 CONVERGED YES",
        "MAX DISPLAC. 0.000888 THRESHOLD 0.001800 CONVERGED YES",
        "RMS DISPLAC. 0.000126 THRESHOLD 0.001200 CONVERGED YES",
    ]
    tests = [
        f"CONVERGENCE TESTS SATISFIED AFTER {point} ENERGY AND GRADIENT CALCULATIONS"
    ]
    footer = [
        "TTTTTTTTTT END         TELAPSE 23351.61 TCPU 1196696.54",
        "EEEEEEEEEE TERMINATION  DATE 20 10 2026 TIME 04:49:18.5",
    ]
    if reason == "max_geometry_cycles":
        verdict = "FAILED"
        checks[2] = "MAX DISPLAC. 0.023226 THRESHOLD 0.006000 CONVERGED NO"
        tests = [tests[0].replace("SATISFIED", "UNSATISFIED")]
        footer = [
            "ERROR **** f90main **** GEOMETRY OPTIMIZATION FAILED",
            "TTTTTTTTTT ERR         TELAPSE 108551.66 TCPU 6261752.69",
        ]
    elif reason == "energy_stagnation":
        checks = checks[:2]
        tests.insert(
            0, "CONVERGENCE ON GRADIENT - NO CHANGE IN ENERGY FOR   2 STEPS"
        )
    elif reason == "first_point_gradient":
        checks = checks[:2]
        tests = [
            "CONVERGENCE ON GRADIENTS SATISFIED AFTER THE FIRST OPTIMIZATION CYCLE",
            "GEOMETRY OPTIMIZATION STOPPED",
        ]
    previous = (
        []
        if point == 1
        else [
            "COORDINATE AND CELL OPTIMIZATION - POINT 1",
            "TOTAL ENERGY + DISP + GCP (AU) -1.123456789",
        ]
    )
    return "\n".join(
        [
            *initial,
            f"MAXIMUM ALLOWED NUMBER OF STEPS  {point if verdict == 'FAILED' else 100}",
            *previous,
            f"COORDINATE AND CELL OPTIMIZATION - POINT {point}",
            *point_geometry,
            f"TOTAL ENERGY(DFT)(AU)(  6) {energy:.13f}     DE (AU) -1.000E-06",
            *checks,
            *tests,
            f"* OPT END - {verdict} * E(AU):  {energy:.12f}  POINTS {point} *",
            "FINAL OPTIMIZED GEOMETRY",
            *final_geometry,
            *footer,
            "",
        ]
    )


def completed_output(
    job: Path, energy: float, *, reason: str = "four_tests"
) -> None:
    lines, parents, layers = dft._identified_job(job)
    n = parents * layers
    rows = [row.split() for row in lines[6 : 6 + n]]
    numbers = [int(row[0]) for row in rows]
    frac = np.array([row[1:] for row in rows], float)
    order = list(reversed(range(n)))
    initial = fraction_block(frac, order, lines[4], numbers)
    final = fraction_block(
        frac + np.array([0.01, 0, 0]), order, lines[4], numbers
    )
    job.with_suffix(".out").write_text(
        terminal_text([lines[0], *initial], final, final, energy, reason)
    )
