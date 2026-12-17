"""Peak-position geometry and input integrity, independent of MACE."""

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import LBFGS
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure

import coflandscaper as cl
from coflandscaper._internal._peak_cell import (
    _fit_cell,
    _indexed_regions,
    _reflections,
)
from coflandscaper._internal.site_identity import (
    SITE_ID,
    prepare_opt_layers,
    read_sites,
    site_label,
    write_sites,
)

WAVE = 1.5406


def metric(n=1) -> np.ndarray:
    return np.array([[9.0, 0.0, 0.0], [2.0, 7.0, 0.0], [0.75, -0.31, 5.9 * n]])


def crystal(cell) -> Structure:
    return Structure(
        Lattice(cell), ["C", "O"], [[0.11, 0.22, 0.1], [0.38, 0.31, 0.16]]
    )


def bragg(cell, h) -> float:
    return np.degrees(
        2 * np.arcsin(WAVE * np.linalg.norm(np.linalg.solve(cell, h)) / 2)
    )


def target(cell, scale, angle, height) -> np.ndarray:
    trial = cell.copy()
    trial[:2] *= scale
    gamma = np.radians(Lattice(cell).gamma + angle)
    trial[1] = np.linalg.norm(trial[1]) * np.array(
        [np.cos(gamma), np.sin(gamma), 0]
    )
    trial[2, 2] *= height
    return trial


@pytest.mark.parametrize(
    ("model", "scale", "angle", "height", "basal", "stack", "n"),
    [
        ("scale", 1.023, 0, 1.011, [1, 2], [3], 1),
        ("scale", 1.023, 0, 1.0, [1, 2], [], 2),
        ("angle", 1.0, 2.0, 1.017, [1, 2], [3], 2),
        ("angle", 1.0, -2.0, 1.0, [1, 2], [], 1),
        ("scale", 1.0, 0, 0.973, [], [3], 2),
    ],
)
def test_known_coupled_metric(
    model, scale, angle, height, basal, stack, n
) -> None:
    cell = metric(n)
    want = target(cell, scale, angle, height)
    rows = []
    for i, hkl in enumerate([(1, 0, 0), (1, 1, 0), (0, 0, n)], 1):
        rows.extend(
            [
                (i, "sim", bragg(cell, hkl), hkl),
                (i, "exp", bragg(want, hkl), None),
            ]
        )
    data = pd.DataFrame(rows, columns=["region", "source", "two_theta", "hkl"])
    fit, info = _fit_cell(
        crystal(cell),
        data,
        model,
        basal,
        stack,
        XRDCalculator(wavelength=WAVE),
    )
    np.testing.assert_allclose(fit, want, atol=1e-8, rtol=0)
    assert info["rmse_after_deg"] < 1e-8
    assert not info["warnings"]
    # Rotate the whole cell; the corrected matrix follows the same proper rotation.
    rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    moved, _ = _fit_cell(
        crystal(cell @ rot),
        data,
        model,
        basal,
        stack,
        XRDCalculator(wavelength=WAVE),
    )
    np.testing.assert_allclose(moved, want @ rot, atol=1e-8)


def test_native_powder_split_intensities() -> None:
    # Non-equivalent chemical decorations give different I(hkl) even at equal d.
    s = crystal(np.diag([8.0, 8.0, 8.0]))
    calc = XRDCalculator(wavelength=WAVE)
    group = _indexed_regions(s, [(10.0, 12.0)], calc)
    assert len(group) == 3
    hs = [h for _, h, _ in group]
    native = calc.get_pattern(s, scaled=False, two_theta_range=(10.0, 12.0))
    np.testing.assert_allclose(sum(i for _, _, i in group), native.y[0])
    new = np.diag([8.25, 8.1, 8.0])
    q, i = _reflections(s, new, hs, calc)
    fresh = calc.get_pattern(
        crystal(new), scaled=False, two_theta_range=(10.0, 12.0)
    )
    np.testing.assert_allclose(q[np.argsort(q)], fresh.x)
    np.testing.assert_allclose(i[np.argsort(q)], fresh.y)
    assert not np.allclose(
        i / i.sum(),
        np.array([v for _, _, v in group]) / sum(v for _, _, v in group),
    )
    # A real weak reflection is not discarded by the old 10% filter.
    weak = Structure(
        Lattice.cubic(8), ["C", "C"], np.array([[0, 0, 0], [0.49, 0.1, 0]])
    )
    w = _indexed_regions(weak, [(10.0, 12.0)], calc)
    assert 0 < min(v for _, _, v in w) < 0.1 * max(v for _, _, v in w)


def test_fixed_membership_when_coincident_peak_splits() -> None:
    # The original narrow window includes all three axes. After expansion,
    # 001 moves outside it, while 100/010 remain exactly coincident.
    s = crystal(np.eye(3) * 8)
    calc = XRDCalculator(wavelength=WAVE)
    start = bragg(s.lattice.matrix, [0, 0, 1])
    window = (start - 0.02, start + 0.02)
    group = _indexed_regions(s, [window], calc)
    want = np.diag([8.0, 8.0, 8.3])
    native = calc.get_pattern(
        crystal(want), scaled=False, two_theta_range=(10, 12)
    )
    assert len(native.x) == 2
    assert min(native.x) < window[0]
    centre = np.average(native.x, weights=native.y)
    rows = [(1, "exp", centre, None), *((1, "sim", q, h) for q, h, _ in group)]
    data = pd.DataFrame(rows, columns=["region", "source", "two_theta", "hkl"])
    fitted, report = _fit_cell(s, data, "scale", [], [1], calc)
    np.testing.assert_allclose(fitted, want, atol=1e-8)
    region = report["regions"][0]
    assert len(region["hkls"]) == 3
    assert region["original_span_deg"] == pytest.approx(0, abs=1e-10)
    assert region["corrected_span_deg"] == pytest.approx(np.ptp(native.x))
    for line in region["reflections"]:
        assert line["original_deg"] == pytest.approx(start)
        assert line["corrected_deg"] == pytest.approx(bragg(want, line["hkl"]))
        assert (line["corrected_deg"] < window[0]) == (
            line["hkl"] == (0, 0, 1)
        )
    assert report["rmse_after_deg"] < 1e-8


def setup_case(tmp_path, n=2, *, scale=1.017) -> tuple:
    root = tmp_path / "cof"
    d = root / "input"
    d.mkdir(parents=True, exist_ok=True)
    a = Atoms(
        "CO",
        scaled_positions=[[0.11, 0.22, 0.1], [0.38, 0.31, 0.16]],
        cell=metric(1),
        pbc=True,
    )
    a.new_array(
        SITE_ID,
        np.array(
            [
                site_label(s, i, 0, 2, 1)
                for i, s in enumerate(a.get_chemical_symbols())
            ]
        ),
    )
    a = prepare_opt_layers(a, n)
    src = d / "sample.cif"
    write_sites(src, a)
    cell = a.cell.array
    exp = d / "measured.xy"
    q = bragg(cell, [1, 0, 0])
    wanted = bragg(target(cell, scale, 0, 1.0), [1, 0, 0])
    x = np.linspace(q - 0.6, q + 0.6, 121)
    y = cl.PXRD._pseudo_voigt_with_baseline(
        x, 120, wanted, 0.14, 0.37, 0.3, 5.0
    )
    np.savetxt(exp, np.c_[x, y])
    return root, src, exp, [(q - 0.6, q + 0.6)]


@pytest.mark.parametrize(
    ("n", "notebook"), [(1, False), (2, False), (4, False), (4, True)]
)
def test_candidate_roundtrip_and_fixed_cell(
    tmp_path, n, notebook, monkeypatch, capsys
) -> None:
    root, src, exp, regions = setup_case(tmp_path, n)
    monkeypatch.chdir(root)
    px = cl.PXRD(wavelength=WAVE)
    args = {1: ("basal", regions[0])}
    monkeypatch.setattr(cl.utilities, "_in_notebook", lambda: notebook)
    with warnings.catch_warnings(record=True) as caught:
        table = px.generate_corrected_cif(peak_regions=args)
    r = json.loads((root / "analysis/sample_scale.json").read_text())
    assert table.structure.tolist() == ["sample"]
    assert table.model.tolist() == ["scale"]
    assert table.rmse_after_deg[0] == r["rmse_after_deg"]
    assert table.ILD_A[0] == pytest.approx(5.9)
    assert table.loc[
        0, ["a_A", "b_A", "c_A", "alpha_deg", "beta_deg", "gamma_deg"]
    ].tolist() == pytest.approx(r["corrected"]["cell"])
    assert r["cif_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (
        r["experimental_sha256"]
        == hashlib.sha256(exp.read_bytes()).hexdigest()
    )
    assert "optimization_provenance_sha256" not in r
    assert r["peak_position_summary"]["n_comparable"] == 1
    c = Path(r["cif"])
    assert c == root / "corrected/sample_scale.cif"
    assert r["corrected_sha256"] == hashlib.sha256(c.read_bytes()).hexdigest()
    assert json.loads(Path(r["report"]).read_text())["layers"] == n
    orig, changed = (read_sites(p, required=True) for p in [src, c])
    np.testing.assert_array_equal(
        orig.arrays[SITE_ID], changed.arrays[SITE_ID]
    )
    np.testing.assert_allclose(
        orig.get_scaled_positions(), changed.get_scaled_positions(), atol=1e-10
    )
    assert r["rmse_after_deg"] < 1e-6
    assert Path(r["original_plot"]).read_bytes().startswith(b"%PDF")
    assert Path(r["corrected_plot"]).read_bytes().startswith(b"%PDF")
    if n > 2:
        native = [str(v.message) for v in caught if "ILS" in str(v.message)]
        if notebook:
            assert not native
            assert (
                capsys.readouterr().out
                == "⚠ sample\n\n  Scale: ILS unavailable for 4 layers.\n"
            )
            assert "<td>—</td>" in table._repr_html_()
        else:
            assert native == ["sample (scale): ILS unavailable for 4 layers."]
        assert r["corrected"]["ils_A"] is None
        assert "more than two layers" in table.warnings[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            FileExistsError, match="Existing correction output"
        ):
            px.generate_corrected_cif(peak_regions=args)
    monkeypatch.setattr(LBFGS, "run", lambda *_, **__: True)
    out = tmp_path / "relaxed"
    cl.GeometryOpt(calculator=EMT()).run_fixed(
        input_folder=c.parent, output_folder=out
    )
    b = read_sites(out / c.name, required=True)
    np.testing.assert_allclose(b.cell, changed.cell)
    np.testing.assert_array_equal(b.arrays[SITE_ID], changed.arrays[SITE_ID])


def test_notebook_correction_summary(tmp_path, monkeypatch, capsys) -> None:
    root, _, _, windows = setup_case(tmp_path, scale=0.96)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cl.utilities, "_in_notebook", lambda: True)
    with warnings.catch_warnings(record=True) as caught:
        table = cl.PXRD(wavelength=WAVE).generate_corrected_cif(
            peak_regions={1: ("basal", windows[0])}
        )
    assert not caught
    output = capsys.readouterr()
    assert (
        output.out
        == "⚠ sample\n\n  Scale: Basal contraction of 4.00%. Check structure.\n"
    )
    assert not output.err
    report = json.loads(Path("analysis/sample_scale.json").read_text())
    assert table.warnings[0] == " ".join(report["warnings"])
    assert "layer buckling" in table.warnings[0]
    assert (
        table.loc[
            0, ["a_A", "b_A", "c_A", "alpha_deg", "beta_deg", "gamma_deg"]
        ].tolist()
        == report["corrected"]["cell"]
    )
    assert table.rmse_before_deg[0] == report["rmse_before_deg"]
    assert table.rmse_after_deg[0] == report["rmse_after_deg"]
    a, b, c, _, _, gamma = report["corrected"]["cell"]
    expected = pd.DataFrame(
        {
            "Structure": ["sample"],
            "Model": ["scale"],
            "a (Å)": [f"{a:.3f}"],
            "b (Å)": [f"{b:.3f}"],
            "c (Å)": [f"{c:.3f}"],
            "\N{GREEK SMALL LETTER GAMMA} (°)": [f"{gamma:.2f}"],
            "ILD (Å)": ["5.900"],
            "ILS (Å)": [f"{report['corrected']['ils_A']:.3f}"],
            "RMSE before (°)": [f"{report['rmse_before_deg']:.3f}"],
            "RMSE after (°)": [f"{report['rmse_after_deg']:.3f}"],
        }
    )
    assert table._repr_html_() == expected.to_html(index=False)


@pytest.mark.parametrize(
    ("notebook", "fail_angle"), [(True, False), (True, True), (False, False)]
)
def test_grouped_correction_warnings(
    tmp_path, monkeypatch, capsys, notebook, fail_angle
) -> None:
    from coflandscaper._internal import pxrd as module

    root, _, _, windows = setup_case(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cl.utilities, "_in_notebook", lambda: notebook)
    monkeypatch.setattr(module, "_classify_windows", lambda *_, **__: {})

    def fit(structure, _peaks, model, *_args: Any):
        if fail_angle and model == "angle":
            raise ValueError("angle fit failed")
        cell = structure.lattice.matrix.copy()
        if model == "scale":
            cell[:2] *= 0.88
        return cell, {
            "warnings": [],
            "regions": [],
            "rmse_before_deg": 0.2,
            "rmse_after_deg": 0.1,
        }

    monkeypatch.setattr(module, "_fit_cell", fit)
    px = cl.PXRD(wavelength=WAVE)
    regions = {3: ("basal", windows[0])}
    shared = "Region 3 does not meet the automatic basal classification. Check the manual assignment."
    if fail_angle:
        with pytest.raises(ValueError, match="angle fit failed"):
            px.generate_corrected_cif(peak_regions=regions, model="both")
        assert not Path("corrected").exists()
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            candidates = px.generate_corrected_cif(
                peak_regions=regions, model="both"
            )
        for row in candidates.itertuples():
            report = json.loads(
                Path(f"analysis/sample_{row.model}.json").read_text()
            )
            assert shared in report["warnings"]
            assert row.warnings == " ".join(report["warnings"])
            assert ("Large correction exceeding 10%" in row.warnings) == (
                row.model == "scale"
            )
        if not notebook:
            classification = "Region 3 fails automatic basal classification. Check assignment."
            assert [str(w.message) for w in caught] == [
                f"sample (scale): {classification}",
                "sample (scale): Large basal contraction of 12.00%. Check structure.",
                f"sample (angle): {classification}",
            ]
            assert all(
                w.category is UserWarning
                and Path(w.filename) == Path(__file__)
                for w in caught
            )
            assert not capsys.readouterr().out
            return
        assert not caught
    label = "Scale" if fail_angle else "Scale and angle"
    assert capsys.readouterr().out == (
        f"⚠ sample\n\n  {label}: {shared}\n\n"
        "  Scale: Large basal contraction of 12.00%. Check structure.\n"
    )


def test_missing_and_ambiguous_information(tmp_path) -> None:
    root, _, _, regions = setup_case(tmp_path)
    px = cl.PXRD(wavelength=WAVE)
    kwargs: dict[str, Any]
    for kwargs in (
        {"peak_regions": {}},
        {"peak_regions": {1: ("basal", regions[0])}, "model": "combined"},
        {"peak_regions": {0: ("basal", regions[0])}},
        {"peak_regions": {1: ("unknown", regions[0])}},
        {
            "peak_regions": {
                1: ("basal", regions[0]),
                2: ("basal", regions[0]),
            }
        },
    ):
        with pytest.raises(ValueError, match=r"(?i)region|model"):
            px.generate_corrected_cif(input_folder=root / "input", **kwargs)
    s = crystal(metric())
    h = (0, 0, 1)
    t = pd.DataFrame(
        [
            (k, src, bragg(metric(), h), h if src == "sim" else None)
            for k in [1]
            for src in ["sim", "exp"]
        ],
        columns=["region", "source", "two_theta", "hkl"],
    )
    _, r = _fit_cell(s, t, "scale", [1], [], XRDCalculator(wavelength=WAVE))
    assert r["jacobian_rank"] == 0
    assert "Ambiguous" in r["warnings"][0]


@pytest.mark.parametrize("what", ["cif", "scan", "wavelength", "identity"])
def test_input_protection(tmp_path, monkeypatch, what) -> None:
    root, src, exp, regions = setup_case(tmp_path)
    if what == "identity":
        a = read_sites(src)
        del a.arrays[SITE_ID]
        write_sites(src, a)
    px = cl.PXRD(wavelength=WAVE)
    # The combined call authenticates the files it actually measured. A
    # concurrent change before publication must invalidate both candidates.
    from coflandscaper._internal import pxrd as module

    fit = module._fit_cell

    def change_during_fit(*args: Any):
        result = fit(*args)
        if what in {"cif", "scan"}:
            with {"cif": src, "scan": exp}[what].open("a") as f:
                f.write("\n")
        elif what == "wavelength":
            px._wavelength = "CuKa"
        return result

    monkeypatch.setattr(module, "_fit_cell", change_during_fit)
    with pytest.raises(ValueError, match=r"changed|site|identit|label"):
        px.generate_corrected_cif(
            input_folder=root / "input",
            peak_regions={1: ("basal", regions[0])},
            exp_xy_file=exp,
            model="both",
        )
    if what == "scan":
        with pytest.raises(ValueError, match="Experimental scan"):
            px.plot_sim_vs_exp(input_folder=root / "input", exp_xy_file=exp)
    assert not (root / "corrected").exists()


@pytest.mark.parametrize(
    ("factor", "level"),
    [
        (0.8999, "10%"),
        (0.90, "3%"),
        (0.9699, "3%"),
        (0.97, None),
        (1.03, None),
        (1.0301, "3%"),
        (1.10, "3%"),
        (1.1001, "10%"),
    ],
)
def test_warning_boundaries(factor, level) -> None:
    from coflandscaper._internal._peak_cell import _basal_warning

    note = _basal_warning(factor)
    compact = _basal_warning(factor, compact=True)
    if level is None:
        assert note is None
        assert compact is None
    else:
        assert note is not None
        assert level in note
        assert "buckling" in note
        assert compact is not None
        assert ("Large" in compact) == (level == "10%")
        assert ("contraction" if factor < 1 else "expansion") in compact


def test_standard_diagnostics_preserve_shared_stems(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root, src, exp, regions = setup_case(tmp_path)
    for mode in ("incl", "serr"):
        folder = root / "4_cof_optimization" / mode
        folder.mkdir(parents=True)
        (folder / src.name).write_bytes(src.read_bytes())
    px = cl.PXRD(wavelength=WAVE)
    px.run("cof")
    diagnostics, summary = px.peak_position_diagnostics(
        "cof", "both", peak_regions=regions, exp_xy_file=exp
    )
    assert set(summary["mode"]) == {"incl", "serr"}
    assert len(diagnostics) == 2
    paths = px.plot_sim_vs_exp("cof", xlim="region[1]", show=False)
    assert set(map(Path, paths)) == {
        Path("cof/5_cof_analysis/pxrd_plots") / tag / "sample_region1.pdf"
        for tag in ("incl", "serr")
    }
    with pytest.raises(ValueError, match="Experimental scan"):
        px.plot_sim_vs_exp(
            "cof", exp_xy_file=tmp_path / "other.xy", show=False
        )


def test_invalid_trial_and_solver_failure(tmp_path, monkeypatch) -> None:
    from scipy.optimize import OptimizeResult

    from coflandscaper._internal import _peak_cell

    with pytest.raises(ValueError, match="Bragg domain"):
        _reflections(
            crystal(metric()),
            np.eye(3),
            [(3, 0, 0)],
            XRDCalculator(wavelength=WAVE),
        )
    root, _, exp, regions = setup_case(tmp_path)
    px = cl.PXRD(wavelength=WAVE)
    monkeypatch.setattr(
        _peak_cell,
        "least_squares",
        lambda *_args, **_kwargs: OptimizeResult(
            success=False, message="Iteration limit reached."
        ),
    )
    with pytest.raises(ValueError, match="Iteration limit reached"):
        px.generate_corrected_cif(
            input_folder=root / "input",
            peak_regions={1: ("basal", regions[0])},
            exp_xy_file=exp,
        )
    assert not (root / "corrected").exists()


@pytest.mark.parametrize(
    ("include_stacking", "enable_ild"),
    [(True, True), (True, False), (False, True)],
)
def test_region_preview_on_noisy_background(
    tmp_path, monkeypatch, include_stacking, enable_ild
) -> None:
    import matplotlib.pyplot as plt
    from pymatgen.analysis.diffraction.core import DiffractionPattern

    from coflandscaper._internal import pxrd as module

    root, _, exp, _ = setup_case(tmp_path)
    x = np.arange(2, 30, 0.02)
    rng = np.random.default_rng(129)
    y = 30 + 0.4 * x + 2 * np.sin(x / 5) + rng.normal(0, 0.23, len(x))
    for centre, amplitude in [
        (5.12, 23),
        (8.03, 13),
        (11.8, 9),
        (15, 8),
        (24.9, 5 if include_stacking else 0),
    ]:
        y += amplitude * np.exp(-0.5 * ((x - centre) / 0.12) ** 2)
    np.savetxt(exp, np.c_[x, y])
    # Third feature is mixed-index, fourth has no calculated line.
    lines = [
        (5.0, (1, 0, 0), 100),
        (8.2, (1, 1, 0), 65),
        (11.8, (1, 0, 1), 12),
        (25.0, (0, 0, 2), 14),
    ]
    monkeypatch.setattr(
        module.PXRD,
        "_simulate_pattern",
        lambda *_: DiffractionPattern(
            [r[0] for r in lines], [r[2] for r in lines], [], []
        ),
    )
    monkeypatch.setattr(module, "_indexed_regions", lambda *_: lines)
    markers: list[str] = []
    monkeypatch.setattr(
        plt,
        "show",
        lambda: markers.extend(t.get_text() for t in plt.gca().texts),
    )
    preview = tmp_path / "suggestions.pdf"
    px = cl.PXRD(wavelength=WAVE)
    with warnings.catch_warnings(record=True) as messages:
        suggestions = px.suggest_peak_regions(
            input_folder=root / "input",
            refine_ild=enable_ild,
            preview_file=preview,
        )
    assert any(
        "ILD will remain unchanged" in str(w.message) for w in messages
    ) == (enable_ild and not include_stacking)
    expected = ["basal", "basal"] + (
        ["stacking"] if include_stacking and enable_ild else []
    )
    active = [r for r in suggestions.values() if r is not None]
    assert len(active) == len(suggestions)
    assert [f for f, _ in active] == expected
    assert markers == [str(k) for k in suggestions]
    assert preview.read_bytes().startswith(b"%PDF")
    for (_, (lo, hi)), measured, calculated in zip(
        active,
        [5.12, 8.03, 24.9][: len(expected)],
        [5, 8.2, 25][: len(expected)],
        strict=True,
    ):
        assert lo < min(measured, calculated) <= max(measured, calculated) < hi

    if enable_ild and include_stacking:
        markers.clear()
        limited = px.suggest_peak_regions(
            input_folder=root / "input",
            n_basal_regions=1,
            refine_ild=True,
            show=False,
        )
        assert list(limited.values()) == [suggestions[1], suggestions[3]]
        assert not markers
        with pytest.warns(
            UserWarning, match="Requested 3 basal regions but found 2"
        ):
            assert (
                len(
                    px.suggest_peak_regions(
                        input_folder=root / "input",
                        n_basal_regions=3,
                        show=False,
                    )
                )
                == 2
            )
        count: Any
        for count in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="n_basal_regions"):
                px.suggest_peak_regions(
                    input_folder=root / "input", n_basal_regions=count
                )
        # One different CIF supports only the first basal and the stacking group.
        other = root / "input" / "second.cif"
        other.write_bytes((root / "input/sample.cif").read_bytes())
        groups = iter((lines, [lines[0], (8.2, (0, 0, 1), 65), lines[-1]]))
        monkeypatch.setattr(
            module, "_indexed_regions", lambda *_: next(groups)
        )
        with pytest.warns(
            UserWarning,
            match="Incompatible reflection assignments.*second.cif",
        ):
            common = px.suggest_peak_regions(
                input_folder=root / "input", refine_ild=True, show=False
            )
        assert common == limited


def test_review_and_raw_fit_reuse(tmp_path, monkeypatch) -> None:
    root, _, exp, manual = setup_case(tmp_path)
    px = cl.PXRD(wavelength=WAVE)
    suggested = px.suggest_peak_regions(
        input_folder=root / "input", exp_xy_file=exp, show=False
    )
    assert list(suggested) == [1]
    assert suggested[1] is not None
    assert suggested[1][0] == "basal"
    raw_x, raw_y = np.loadtxt(exp).T
    fitter = px._fit_exp_peak

    def check_raw(x, y, region):
        np.testing.assert_array_equal(x, raw_x)
        np.testing.assert_array_equal(y, raw_y)
        assert region == manual[0]
        return fitter(x, y, region)

    monkeypatch.setattr(px, "_fit_exp_peak", check_raw)
    legacy = root / "analysis/sample_regions.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("archived manual run")
    suggested[7] = suggested[1]
    suggested[1] = None
    suggested[7] = ("basal", manual[0])
    px.generate_corrected_cif(
        input_folder=root / "input", peak_regions=suggested, exp_xy_file=exp
    )
    result = json.loads((root / "analysis/sample_scale.json").read_text())
    assert legacy.read_text() == "archived manual run"
    assert result["regions"][0]["region"] == 7
    assert result["n_parameters"] == 1
    assert result["rmse_after_deg"] < 1e-6
    assert all(
        not line["outside_original_window"]
        for line in result["regions"][0]["reflections"]
    )


def test_no_window_across_missing_scan_data(
    tmp_path, monkeypatch, capsys
) -> None:
    root, _, exp, _ = setup_case(tmp_path)
    x = np.r_[np.arange(3, 6, 0.025), np.arange(20, 22, 0.025)]
    np.savetxt(exp, np.c_[x, np.full_like(x, 40)])
    px = cl.PXRD(wavelength=WAVE)
    with pytest.warns(UserWarning, match="ILD will remain unchanged"):
        assert (
            px.suggest_peak_regions(
                input_folder=root / "input", refine_ild=True, show=False
            )
            == {}
        )
    monkeypatch.setattr(cl.utilities, "_in_notebook", lambda: True)
    regions = px.suggest_peak_regions(
        input_folder=root / "input",
        n_basal_regions=2,
        refine_ild=True,
        show=False,
    )
    assert regions == {}
    assert capsys.readouterr().out.splitlines() == [
        "⚠ Requested 2 basal regions but found 0 common to all structures.",
        "⚠ No common stacking region detected. ILD will remain unchanged unless you assign a suitable region manually.",
    ]
    with pytest.raises(ValueError, match="No reviewed regions"):
        px.generate_corrected_cif(
            input_folder=root / "input", peak_regions={}, exp_xy_file=exp
        )


def test_report_flags_only_the_departing_component(tmp_path) -> None:
    root, src, exp, _ = setup_case(tmp_path, n=1)
    atoms = read_sites(src, required=True)
    atoms.set_cell(np.eye(3) * 8, scale_atoms=True)
    write_sites(src, atoms)
    # A single measured feature lies between the split 001 and 100/010 lines.
    new = np.diag([8, 8, 8.3])
    reference = Structure(
        Lattice(new),
        atoms.get_chemical_symbols(),
        atoms.get_scaled_positions(),
    )
    pattern = XRDCalculator(wavelength=WAVE).get_pattern(
        reference, two_theta_range=(10, 12)
    )
    centre = np.average(pattern.x, weights=pattern.y)
    lo, hi = (float((pattern.x[0] + centre) / 2), float(pattern.x[-1] + 0.1))
    x = np.linspace(lo, hi, 101)
    np.savetxt(
        exp,
        np.c_[
            x,
            cl.PXRD._pseudo_voigt_with_baseline(
                x, 90, centre, 0.05, 0.4, 0.1, 15
            ),
        ],
    )
    px = cl.PXRD(wavelength=WAVE)
    with pytest.warns(UserWarning, match="automatic stacking classification"):
        px.generate_corrected_cif(
            input_folder=root / "input",
            peak_regions={2: ("stacking", (lo, hi))},
            exp_xy_file=exp,
        )
    region = json.loads((root / "analysis/sample_scale.json").read_text())[
        "regions"
    ][0]
    assert region["original_span_deg"] == pytest.approx(0, abs=1e-10)
    assert region["corrected_span_deg"] == pytest.approx(np.ptp(pattern.x))
    assert [
        r["hkl"] for r in region["reflections"] if r["outside_original_window"]
    ] == [[0, 0, 1]]
    assert all(lo <= r["original_deg"] <= hi for r in region["reflections"])


def test_both_models_use_one_assignment_and_match_individual_fits(
    tmp_path, monkeypatch
) -> None:
    from coflandscaper._internal import pxrd as module

    root, _, exp, windows = setup_case(tmp_path / "paired")
    px = cl.PXRD(wavelength=WAVE)
    args = {4: ("basal", windows[0])}
    counters = {"fit": 0, "index": 0}
    fit, index = px._fit_exp_peak, module._indexed_regions

    def measured(*args: Any):
        counters["fit"] += 1
        return fit(*args)

    def indexed(*args: Any):
        counters["index"] += 1
        return index(*args)

    monkeypatch.setattr(px, "_fit_exp_peak", measured)
    monkeypatch.setattr(module, "_indexed_regions", indexed)
    paired = px.generate_corrected_cif(
        input_folder=root / "input",
        peak_regions=args,
        model="both",
        exp_xy_file=exp,
    )
    assert counters == {"fit": 1, "index": 1}
    assert set(paired.model) == {"angle", "scale"}
    assert {p.name for p in (root / "corrected").iterdir()} == {
        "sample_scale.cif",
        "sample_angle.cif",
    }
    for model in ("angle", "scale"):
        other_root, _, scan, _ = setup_case(tmp_path / model)
        kw = {"peak_regions": args, "exp_xy_file": scan}
        individual = px.generate_corrected_cif(
            input_folder=other_root / "input", model=model, **kw
        )
        assert individual.model.tolist() == [model]
        reference = json.loads(
            (other_root / f"analysis/sample_{model}.json").read_text()
        )
        candidate = json.loads(
            (root / f"analysis/sample_{model}.json").read_text()
        )
        for field in (
            "original",
            "corrected",
            "regions",
            "rmse_before_deg",
            "rmse_after_deg",
            "peak_position_summary",
        ):
            assert candidate[field] == reference[field]
        # A collision with either model must leave the entire output set intact.
        stage = other_root
        files = {p: p.read_bytes() for p in stage.rglob("*") if p.is_file()}
        with pytest.raises(
            FileExistsError, match="Existing correction output"
        ):
            px.generate_corrected_cif(
                input_folder=other_root / "input", model="both", **kw
            )
        assert {
            p: p.read_bytes() for p in stage.rglob("*") if p.is_file()
        } == files


def test_standalone_discovery_and_manual_conflict(
    tmp_path, monkeypatch
) -> None:
    root, src, exp, windows = setup_case(tmp_path)
    monkeypatch.chdir(root)
    px = cl.PXRD(wavelength=WAVE)
    duplicate = exp.with_name("other.xy")
    duplicate.write_bytes(exp.read_bytes())
    for call in (px.suggest_peak_regions, px.plot_sim_vs_exp):
        with pytest.raises(ValueError, match="exactly one"):
            call(show=False)
    duplicate.unlink()
    with (
        pytest.warns(
            UserWarning, match=r"sample \(scale\): Incompatible stacking"
        ),
        pytest.raises(ValueError, match="region 4"),
    ):
        px.generate_corrected_cif(peak_regions={4: ("stacking", windows[0])})
    assert not Path("corrected").exists()
    exp.unlink()
    for call in (px.suggest_peak_regions, cl.PXRD().plot_sim_vs_exp):
        with pytest.raises(FileNotFoundError, match="No experimental"):
            call(show=False)
    src.unlink()
    with pytest.raises(FileNotFoundError, match=r"No \.cif"):
        px.suggest_peak_regions()


def test_shared_scan_independent_indices_and_flat_outputs(
    tmp_path, monkeypatch
) -> None:
    import matplotlib.pyplot as plt

    from coflandscaper._internal import pxrd as module

    root, src, exp, _ = setup_case(tmp_path)
    monkeypatch.chdir(root)
    # Change the in-plane basis. The same feature is 100 in one cell and 010 in the other.
    other = src.with_name("a.b 01.cif")
    atoms = read_sites(src, required=True)
    a, b, c = atoms.cell
    atoms.set_cell([b, -a, c])
    write_sites(other, atoms)
    inputs = {p: p.read_bytes() for p in (src, other, exp)}
    px = cl.PXRD(wavelength=WAVE)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    paths = px.plot_sim_vs_exp()
    assert len(shown) == 2
    assert {Path(p).name for p in paths} == {
        "original_a.b 01.pdf",
        "original_sample.pdf",
    }
    assert all(Path(p).with_suffix(".xy").is_file() for p in paths)
    with pytest.raises(FileExistsError, match="Existing comparison"):
        px.plot_sim_vs_exp(show=False)
    detect = module._feature_windows
    calls = []

    def count(*args: Any):
        calls.append(1)
        return detect(*args)

    monkeypatch.setattr(module, "_feature_windows", count)
    with pytest.warns(
        UserWarning, match="ILD will remain unchanged|Requested 2"
    ) as caught:
        regions = px.suggest_peak_regions(n_basal_regions=2, refine_ild=True)
    assert any("ILD will remain unchanged" in str(w.message) for w in caught)
    assert any("found 1" in str(w.message) for w in caught)
    assert calls == [1]
    assert len(shown[-1].axes[0].lines) == 3
    assert len(regions) == 1
    diag, summary = px.peak_position_diagnostics(peak_regions=regions)
    assert set(summary.structure) == {src.stem, other.stem}
    assert len(set(diag.experimental_two_theta_deg)) == 1
    assert not Path("corrected").exists()
    px.plot_sim_vs_exp(xlim="region[1]", show=False, save=False)
    table = px.generate_corrected_cif(peak_regions=regions, model="both")
    assert len(table) == 4
    assert set(table.model) == {"scale", "angle"}
    assert set(table.structure) == {src.stem, other.stem}
    assert table.rmse_after_deg.max() < 1e-6
    for source, hkl in [(src, [1, 0, 0]), (other, [0, 1, 0])]:
        for model in ("scale", "angle"):
            stem = f"{source.stem}_{model}"
            report = json.loads(Path(f"analysis/{stem}.json").read_text())
            assert report["regions"][0]["hkls"] == [hkl]
            assert report["layers"] == 2
            assert Path(f"corrected/{stem}.cif").is_file()
    monkeypatch.setattr(LBFGS, "run", lambda *_, **__: True)
    assert len(cl.GeometryOpt(calculator=EMT()).run_fixed()) == 4
    result = cl.AnalyzeStacking().analyze_folder("optimized")
    assert set(result.filename) == {
        p.name for p in Path("corrected").iterdir()
    }
    final = px.plot_sim_vs_exp(input_folder="optimized")
    assert len(final) == 4
    assert all(Path(p).name.startswith("optimized_") for p in final)
    assert all(Path(p).is_file() for p in [*paths, *final])
    assert not any(
        p.is_dir()
        for d in ["analysis", "corrected", "optimized"]
        for p in Path(d).iterdir()
    )
    assert {p: p.read_bytes() for p in inputs} == inputs
