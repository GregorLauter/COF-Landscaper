import csv
import hashlib
import importlib
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.io import write
from matplotlib.figure import Figure

import coflandscaper as cl


@pytest.mark.unit
def test_resolve_modes() -> None:
    """This test ensures PXRD mode parsing accepts supported options and rejects invalid ones."""
    pxrd = cl.PXRD()
    assert pxrd._resolve_modes("incl") == ["incl"]
    assert pxrd._resolve_modes("serr") == ["serr"]
    assert pxrd._resolve_modes("both") == ["serr", "incl"]

    with pytest.raises(ValueError, match="mode must be"):
        pxrd._resolve_modes("bad")


@pytest.mark.unit
def test_run_default_routing_both_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures default PXRD run routing targets expected input and output folders."""
    pxrd = cl.PXRD()
    calls: list[tuple[Path, Path]] = []

    def fake_produce_xy(
        _self: cl.PXRD,
        input_folder: str | Path,
        output_folder: str | Path | None = None,
        **_options: object,
    ) -> str:
        assert output_folder is not None
        in_path = Path(input_folder)
        out_path = Path(output_folder)
        calls.append((in_path, out_path))
        return str(out_path)

    monkeypatch.setattr(cl.PXRD, "produce_xy", fake_produce_xy)

    outputs = pxrd.run(cof_name="cof-a", mode="both")

    assert outputs == {
        "serr": "cof-a/5_cof-a_analysis/pxrd_xy/serr",
        "incl": "cof-a/5_cof-a_analysis/pxrd_xy/incl",
    }
    assert calls == [
        (
            Path("cof-a/4_cof-a_optimization/serr"),
            Path("cof-a/5_cof-a_analysis/pxrd_xy/serr"),
        ),
        (
            Path("cof-a/4_cof-a_optimization/incl"),
            Path("cof-a/5_cof-a_analysis/pxrd_xy/incl"),
        ),
    ]


@pytest.mark.unit
def test_run_custom_parent_folder_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures custom parent folders are respected for DFT PXRD run routing."""
    pxrd = cl.PXRD()
    calls: list[tuple[Path, Path]] = []

    def fake_produce_xy(
        _self: cl.PXRD,
        input_folder: str | Path,
        output_folder: str | Path | None = None,
        **_options: object,
    ) -> str:
        assert output_folder is not None
        in_path = Path(input_folder)
        out_path = Path(output_folder)
        calls.append((in_path, out_path))
        return str(out_path)

    monkeypatch.setattr(cl.PXRD, "produce_xy", fake_produce_xy)

    outputs = pxrd.run(
        cof_name="cof-a",
        mode="both",
        input_folder="my_inputs",
        output_folder="my_outputs",
    )

    assert outputs == {
        "serr": "my_outputs/serr",
        "incl": "my_outputs/incl",
    }
    assert calls == [
        (Path("my_inputs/serr"), Path("my_outputs/serr")),
        (Path("my_inputs/incl"), Path("my_outputs/incl")),
    ]


@pytest.mark.unit
def test_run_single_mode_uses_mode_output_subfolder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures run always appends the selected mode to output roots."""
    pxrd = cl.PXRD()
    calls: list[tuple[Path, Path]] = []

    def fake_produce_xy(
        _self: cl.PXRD,
        input_folder: str | Path,
        output_folder: str | Path | None = None,
        **_options: object,
    ) -> str:
        assert output_folder is not None
        in_path = Path(input_folder)
        out_path = Path(output_folder)
        calls.append((in_path, out_path))
        return str(out_path)

    monkeypatch.setattr(cl.PXRD, "produce_xy", fake_produce_xy)

    default_outputs = pxrd.run(cof_name="cof-a", mode="incl")
    custom_outputs = pxrd.run(
        cof_name="cof-a",
        mode="incl",
        output_folder="my_outputs",
    )

    assert default_outputs == {"incl": "cof-a/5_cof-a_analysis/pxrd_xy/incl"}
    assert custom_outputs == {"incl": "my_outputs/incl"}
    assert calls == [
        (
            Path("cof-a/4_cof-a_optimization/incl"),
            Path("cof-a/5_cof-a_analysis/pxrd_xy/incl"),
        ),
        (
            Path("cof-a/4_cof-a_optimization/incl"),
            Path("my_outputs/incl"),
        ),
    ]


@pytest.fixture
def exported_xy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """Read back an SW-08 export made from three known reflections."""
    (tmp_path / "pattern.cif").touch()
    monkeypatch.setattr(
        cl.PXRD, "_simulate_pattern", lambda *_args: _FakePattern()
    )
    folder = Path(cl.PXRD().produce_xy(tmp_path))
    return np.loadtxt(folder / "pattern.xy")


@pytest.fixture
def shown_figures(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    figures: list[Figure] = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    return figures


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "stage"),
    [
        ("opt", "5_cof-b_analysis"),
        ("postopt", "7_cof-b_postanalysis"),
    ],
)
def test_plot_sim_default_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_xy: np.ndarray,
    shown_figures: list[Figure],
    source: str,
    stage: str,
) -> None:
    """Plot each mode's complete exported profile at the requested limits."""
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    root = Path("cof-b") / stage
    for selected_mode in ("serr", "incl"):
        xy_dir = root / "pxrd_xy" / selected_mode
        xy_dir.mkdir(parents=True)
        np.savetxt(xy_dir / "structure-a.xy", exported_xy)

    outputs = pxrd.plot_sim(
        cof_name="cof-b",
        source=source,
        xlim=(4, 6),
        show_stacking_values=False,
    )

    assert outputs == [
        str(root / "pxrd_plots/simulated" / mode / "structure-a.pdf")
        for mode in ("serr", "incl")
    ]
    for figure, output in zip(shown_figures, outputs, strict=True):
        ax = figure.axes[0]
        (line,) = ax.lines
        np.testing.assert_array_equal(line.get_xydata(), exported_xy)
        assert not ax.collections
        assert ax.get_xlim() == (4, 6)
        assert Path(output).is_file()


@pytest.mark.unit
def test_plot_sim_vs_exp_default_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_xy: np.ndarray,
    shown_figures: list[Figure],
) -> None:
    """This test ensures plot_sim_vs_exp uses the default exp and simulated folder layout."""
    monkeypatch.chdir(tmp_path)

    exp_dir = tmp_path / "experimental_pxrd"
    exp_dir.mkdir()
    np.savetxt(
        exp_dir / "sample.xy",
        np.array([[5.0, 10.0], [10.0, 18.0], [15.0, 6.0]]),
    )

    sim_serr_dir = tmp_path / "cof-c" / "5_cof-c_analysis" / "pxrd_xy" / "serr"
    sim_incl_dir = tmp_path / "cof-c" / "5_cof-c_analysis" / "pxrd_xy" / "incl"
    sim_serr_dir.mkdir(parents=True)
    sim_incl_dir.mkdir(parents=True)
    np.savetxt(sim_serr_dir / "sim_1.xy", exported_xy)
    np.savetxt(sim_incl_dir / "sim_2.xy", exported_xy)

    pxrd = cl.PXRD()
    output = pxrd.plot_sim_vs_exp(
        cof_name="cof-c",
        xlim=(4, 6),
        save=False,
    )

    assert output == [
        "cof-c/5_cof-c_analysis/pxrd_plots/serr/sim_1.pdf",
        "cof-c/5_cof-c_analysis/pxrd_plots/incl/sim_2.pdf",
    ]
    for figure, path in zip(shown_figures, output, strict=True):
        ax = figure.axes[0]
        exp_line, sim_line = ax.lines
        np.testing.assert_array_equal(
            exp_line.get_xydata(), [[5, 4], [10, 12], [15, 0]]
        )
        np.testing.assert_array_equal(sim_line.get_xdata(), exported_xy[:, 0])
        # Only the first reflection (10) and experimental point (4) are visible.
        np.testing.assert_allclose(
            np.asarray(sim_line.get_ydata()), exported_xy[:, 1] * 4 / 10
        )
        assert not ax.collections
        assert ax.get_xlim() == (4, 6)
        legend = ax.get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == [
            "Experimental",
            "Simulated",
        ]
        assert not Path(path).exists()


@pytest.mark.unit
def test_comparison_requires_one_experimental_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    compare = cl.PXRD().plot_sim_vs_exp
    with pytest.raises(
        FileNotFoundError, match="Experimental folder not found"
    ):
        compare("sample")
    folder = Path("experimental_pxrd")
    folder.mkdir()
    (folder / "directory.xy").mkdir()
    with pytest.raises(FileNotFoundError, match=r"No experimental \.xy files"):
        compare("sample")
    for name in ("scan-a.xy", "scan-b.xy"):
        (folder / name).touch()
    with pytest.raises(
        ValueError, match=r"exactly one experimental \.xy file"
    ):
        compare("sample")


class _FakePattern:
    def __init__(self) -> None:
        self.x = np.array([5.0, 10.0, 15.0])
        self.y = np.array([10.0, 25.0, 5.0])


class _FakeCalculator:
    def __init__(self, wavelength: str) -> None:
        self.wavelength = wavelength

    def get_pattern(
        self,
        _structure: object,
        two_theta_range: tuple[float, float],
    ) -> _FakePattern:
        assert two_theta_range == (1.5, 30.0)
        return _FakePattern()


@pytest.mark.unit
def test_produce_xy_writes_xy_for_each_cif(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures one XY pattern file is produced for each discovered CIF input."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.cif").write_text("data_a\n", encoding="utf-8")
    (input_dir / "b.cif").write_text("data_b\n", encoding="utf-8")
    output_dir = tmp_path / "xy"

    module = importlib.import_module(cl.PXRD.__module__)
    monkeypatch.setattr(module, "XRDCalculator", _FakeCalculator)
    monkeypatch.setattr(module.Structure, "from_file", lambda _path: object())

    pxrd = cl.PXRD()
    output = pxrd.produce_xy(input_folder=input_dir, output_folder=output_dir)

    assert output == str(output_dir)
    assert (output_dir / "a.xy").exists()
    assert (output_dir / "b.xy").exists()
    assert not list(output_dir.glob("*.csv"))
    xy = np.loadtxt(output_dir / "a.xy")
    np.testing.assert_array_equal(xy[[0, -1]], [[1.5, 0.0], [30.0, 0.0]])
    np.testing.assert_array_equal(xy[xy[:, 1] > 0, 0], _FakePattern().x)


@pytest.mark.unit
@pytest.mark.parametrize("is_3d", [False, True])
def test_optional_hkl_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_3d: bool
) -> None:
    """Select by intensity before sorting by angle, retaining each indexed family."""
    from pymatgen.analysis.diffraction.core import DiffractionPattern

    angles = np.arange(3.0, 15.0) + 0.012345678901234
    intensities = np.array([1, 40, 14, 5, 80, 22, 90, 6, 88, 22, 100, 5])
    families = [[{"hkl": (i, 1, 0), "multiplicity": 1}] for i in range(12)]
    families[8].append({"hkl": (-1, 2, -1, 0), "multiplicity": 3})
    pattern = DiffractionPattern(angles, intensities, families, np.ones(12))
    calls = []

    def calculate(_self, _structure, two_theta_range):
        calls.append(two_theta_range)
        return pattern

    module = importlib.import_module(cl.PXRD.__module__)
    monkeypatch.setattr(module.XRDCalculator, "get_pattern", calculate)
    monkeypatch.setattr(module.Structure, "from_file", lambda _path: object())
    (tmp_path / "sample.cif").touch()
    output = tmp_path / "xy"
    if is_3d:
        folder = Path(
            cl.PXRD3D().run(
                "cof", tmp_path, output, export_hkl=True, max_reflections=3
            )
        )
        expected = [6, 8, 10]
    else:
        folder = Path(
            cl.PXRD().run(
                "cof",
                "incl",
                input_folder=tmp_path,
                output_folder=output,
                export_hkl=True,
            )["incl"]
        )
        expected = list(range(1, 11))
    assert calls == [(1.5, 30.0)]
    with (folder / "sample_hkl.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        positions, indices = csv.reader(stream)
    np.testing.assert_array_equal(
        np.asarray(positions, dtype=float), angles[expected]
    )
    assert indices == [
        "(8 1 0) | (-1 2 -1 0)" if i == 8 else f"({i} 1 0)" for i in expected
    ]
    with pytest.warns(UserWarning, match="HKL files"):
        cl.PXRD().produce_xy(tmp_path, folder)
    assert (folder / "sample_hkl.csv").exists()
    xy = np.loadtxt(folder / "sample.xy")
    np.testing.assert_array_equal(xy[xy[:, 1] > 0, 0], angles)


@pytest.mark.unit
def test_continuous_xy_preserves_exact_reflections(tmp_path: Path) -> None:
    """Off-grid, grid-aligned and overlapping peaks survive a text round trip."""
    off_grid = 5.102281234567891
    peaks = np.array(
        [
            [5.14, 22.98765432109876],
            [off_grid + 0.008, 1.234567891234567e-7],
            [off_grid, 97.12345678901234],
        ]
    )
    xy_file = tmp_path / "sample.xy"
    cl.PXRD(two_theta_range=(5.08, 5.14))._continuous_xy(
        peaks, output_path=xy_file
    )
    xy = np.loadtxt(xy_file)
    assert xy.shape[1] == 2
    assert np.all(np.diff(xy[:, 0]) > 0)
    np.testing.assert_array_equal(xy[xy[:, 1] > 0], peaks[[2, 1, 0]])
    np.testing.assert_allclose(
        xy[xy[:, 1] == 0, 0],
        [
            5.08,
            5.09,
            off_grid - 0.008,
            off_grid + 0.008 + 0.008,
            5.12,
            5.13,
            5.14 - 0.008,
            5.14 + 0.008,
        ],
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.unit
def test_produce_xy_raises_for_missing_folder() -> None:
    """This test ensures produce_xy fails clearly when the input CIF folder is missing."""
    pxrd = cl.PXRD()
    with pytest.raises(FileNotFoundError, match="CIF folder not found"):
        pxrd.produce_xy("/definitely/not/there")


@pytest.mark.unit
def test_produce_xy_raises_for_empty_folder(tmp_path: Path) -> None:
    """This test ensures produce_xy rejects empty folders with no CIF files."""
    pxrd = cl.PXRD()
    with pytest.raises(FileNotFoundError, match=r"No \.cif files found"):
        pxrd.produce_xy(tmp_path)


@pytest.mark.unit
def test_plot_xy_creates_output(
    tmp_path: Path, exported_xy: np.ndarray, shown_figures: list[Figure]
) -> None:
    """This test ensures plot_xy writes a non-empty stacked image from XY inputs."""
    xy_dir = tmp_path / "xy"
    xy_dir.mkdir()
    for name in ("first", "second"):
        np.savetxt(xy_dir / f"{name}.xy", exported_xy)
    output = tmp_path / "plots" / "stacked.png"

    pxrd = cl.PXRD()
    out_path = pxrd.plot_xy(xy_folder=xy_dir, output_path=output)

    (figure,) = shown_figures
    for ax, name in zip(figure.axes, ("first", "second"), strict=True):
        (line,) = ax.lines
        np.testing.assert_array_equal(line.get_xydata(), exported_xy)
        assert not ax.collections
        assert ax.texts[0].get_text() == name
    assert out_path == str(output)
    assert output.exists()
    assert output.stat().st_size > 0


@pytest.mark.unit
def test_extract_peaks_single_mode_default_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures extract_peaks uses default XY routing for one mode."""
    xy_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "serr"
    xy_dir.mkdir(parents=True)
    np.savetxt(xy_dir / "sample.xy", np.array([[5.0, 10.0], [10.0, 20.0]]))
    monkeypatch.chdir(tmp_path)

    pxrd = cl.PXRD()
    outputs = pxrd.extract_peaks(
        cof_name="cof-a",
        mode="serr",
        print_peaks=False,
        save_csv=True,
    )

    assert list(outputs.keys()) == ["serr"]
    df = outputs["serr"]
    assert list(df.columns) == [
        "structure",
        "rank",
        "two_theta_deg",
        "relative_intensity",
    ]
    assert (
        tmp_path
        / "cof-a"
        / "5_cof-a_analysis"
        / "pxrd_peaks"
        / "serr"
        / "sample_all.csv"
    ).exists()


@pytest.mark.unit
def test_extract_peaks_both_writes_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures extract_peaks writes per-mode CSV outputs."""
    serr_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "serr"
    incl_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "incl"
    serr_dir.mkdir(parents=True)
    incl_dir.mkdir(parents=True)
    np.savetxt(serr_dir / "serr.xy", np.array([[5.0, 10.0], [10.0, 20.0]]))
    np.savetxt(incl_dir / "incl.xy", np.array([[5.0, 10.0], [10.0, 20.0]]))
    monkeypatch.chdir(tmp_path)

    pxrd = cl.PXRD()
    pxrd.extract_peaks(
        cof_name="cof-a",
        mode="both",
        print_peaks=False,
        save_csv=True,
    )

    assert (
        tmp_path
        / "cof-a"
        / "5_cof-a_analysis"
        / "pxrd_peaks"
        / "serr"
        / "serr_all.csv"
    ).exists()
    assert (
        tmp_path
        / "cof-a"
        / "5_cof-a_analysis"
        / "pxrd_peaks"
        / "incl"
        / "incl_all.csv"
    ).exists()


@pytest.mark.unit
def test_extract_peaks_single_mode_uses_custom_mode_subfolders(
    tmp_path: Path,
) -> None:
    """This test ensures extract_peaks treats custom folders as mode roots."""
    xy_root = tmp_path / "xy"
    xy_dir = xy_root / "incl"
    xy_dir.mkdir(parents=True)
    np.savetxt(xy_dir / "sample.xy", np.array([[5.0, 10.0], [10.0, 20.0]]))
    output_root = tmp_path / "peaks"

    outputs = cl.PXRD().extract_peaks(
        cof_name="cof-a",
        mode="incl",
        xy_folder=xy_root,
        output_folder=output_root,
        print_peaks=False,
    )

    assert list(outputs) == ["incl"]
    assert (output_root / "incl" / "sample_all.csv").exists()


@pytest.mark.unit
def test_extract_peaks_filters_and_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures extract_peaks filters, ranks, and caps peak lists."""
    xy_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "serr"
    xy_dir.mkdir(parents=True)
    two_theta = np.arange(5.0, 17.0)
    intensity = np.r_[np.arange(100.0, 0.0, -10.0), [5.0, 0.5]]
    np.savetxt(xy_dir / "sample.xy", np.column_stack([two_theta, intensity]))
    monkeypatch.chdir(tmp_path)

    pxrd = cl.PXRD()
    outputs = pxrd.extract_peaks(
        cof_name="cof-a",
        mode="serr",
        max_peaks=10,
        min_relative_intensity=1.0,
        print_peaks=False,
        save_csv=False,
    )
    df = outputs["serr"]

    assert len(df) == 10
    assert df["rank"].tolist() == list(range(1, 11))
    assert df["two_theta_deg"].tolist() == list(np.arange(5.0, 15.0))
    assert 15.0 not in df["two_theta_deg"].tolist()
    assert 16.0 not in df["two_theta_deg"].tolist()
    assert df["relative_intensity"].iloc[0] == pytest.approx(100.0)
    assert df["relative_intensity"].iloc[-1] == pytest.approx(10.0)


@pytest.mark.unit
def test_peak_extraction_ignores_zero_baseline(tmp_path: Path) -> None:
    """Whole-pattern and region extraction exclude zeros even with no cutoff."""
    folder = tmp_path / "incl"
    folder.mkdir()
    pxrd = cl.PXRD(two_theta_range=(3.8, 4.2))
    pxrd._continuous_xy(
        np.array([[4.0, 70.0], [4.05, 0.001]]),
        output_path=folder / "sample.xy",
    )
    peaks = cl.PXRD3D().extract_peaks(
        "sample",
        xy_folder=folder,
        min_relative_intensity=0,
        max_peaks=0,
        save_csv=False,
    )
    np.testing.assert_array_equal(peaks["two_theta_deg"], [4, 4.05])
    for bounds, expected in [((3.9, 4.1), [4, 4.05]), ((4.1, 4.2), [])]:
        regional = pxrd._extract_sim_peaks(
            "sample", "incl", bounds, xy_folder=tmp_path
        )
        np.testing.assert_array_equal(regional["two_theta_deg"], expected)


@pytest.mark.unit
def test_extract_peaks_raises_for_missing_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures extract_peaks fails clearly for missing folders."""
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    with pytest.raises(FileNotFoundError, match="XY folder not found"):
        pxrd.extract_peaks(
            cof_name="cof-a",
            mode="serr",
            print_peaks=False,
            save_csv=False,
        )


@pytest.mark.unit
def test_extract_peaks_raises_for_empty_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures extract_peaks rejects folders without XY files."""
    xy_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "serr"
    xy_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    with pytest.raises(FileNotFoundError, match=r"No \.xy files found"):
        pxrd.extract_peaks(
            cof_name="cof-a",
            mode="serr",
            print_peaks=False,
            save_csv=False,
        )


@pytest.mark.unit
def test_postopt_run_routing_and_source_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures postopt PXRD routing uses its dedicated stage folders."""
    calls: list[tuple[Path, Path]] = []

    def fake_produce_xy(
        _self: cl.PXRD,
        input_folder: str | Path,
        output_folder: str | Path | None,
        **_options: object,
    ) -> str:
        assert output_folder is not None
        calls.append((Path(input_folder), Path(output_folder)))
        return str(output_folder)

    monkeypatch.setattr(cl.PXRD, "produce_xy", fake_produce_xy)
    pxrd = cl.PXRD()
    assert pxrd.run("cof-a", mode="serr", source="postopt") == {
        "serr": "cof-a/7_cof-a_postanalysis/pxrd_xy/serr"
    }
    assert calls == [
        (
            Path("cof-a/6_cof-a_scaling/postopt/serr"),
            Path("cof-a/7_cof-a_postanalysis/pxrd_xy/serr"),
        )
    ]
    with pytest.raises(ValueError, match="source must be"):
        pxrd.run("cof-a", source="invalid")


@pytest.mark.unit
def test_extract_peak_regions_normalizes_per_region_and_tracks_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures regional peaks use local normalization and source-aware state."""
    xy_dir = tmp_path / "cof-a" / "7_cof-a_postanalysis" / "pxrd_xy" / "serr"
    xy_dir.mkdir(parents=True)
    np.savetxt(xy_dir / "sample.xy", [[3.0, 0.011], [3.5, 14.006], [8.0, 5.0]])
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    monkeypatch.setattr(
        pxrd,
        "_fit_exp_peak",
        lambda **_kwargs: {"two_theta": 3.4, "intensity": 10.0, "sigma": 0.1},
    )
    peak_data = pxrd.extract_peak_regions(
        cof_name="cof-a",
        mode="serr",
        peak_regions=[(2.5, 4.0), (7.5, 8.5)],
        source="postopt",
    )
    assert (
        peak_data["sample"] is pxrd._peak_data_by_structure["serr", "sample"]
    )
    assert pxrd._peak_workflow == (Path("cof-a").resolve(), "postopt")
    structure_data = peak_data["sample"]
    assert list(structure_data.columns) == [
        "region",
        "region_min",
        "region_max",
        "source",
        "two_theta",
        "intensity",
        "relative_intensity",
    ]
    exp_rows = structure_data[structure_data["source"] == "exp"]
    assert len(exp_rows) == 2
    assert exp_rows["intensity"].isna().all()
    assert exp_rows["relative_intensity"].isna().all()
    sim_rows = structure_data[structure_data["source"] == "sim"]
    assert len(sim_rows) == 2
    assert sim_rows.loc[
        sim_rows["two_theta"] == 3.5, "relative_intensity"
    ].item() == pytest.approx(100.0)
    assert sim_rows.loc[
        sim_rows["two_theta"] == 8.0, "relative_intensity"
    ].item() == pytest.approx(100.0)
    assert (
        tmp_path
        / "cof-a"
        / "7_cof-a_postanalysis"
        / "pxrd_peaks"
        / "serr"
        / "sample_regions.csv"
    ).exists()


@pytest.mark.unit
def test_peak_position_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use extracted regions, including blends and structures with no matches."""
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    with pytest.raises(ValueError, match="extract_peak_regions"):
        pxrd.peak_position_diagnostics()

    folder = Path("patterns/incl")
    folder.mkdir(parents=True)
    np.savetxt(folder / "layer.xy", [[4.0, 10.0], [4.4, 30.0], [9.8, 20.0]])
    np.savetxt(folder / "unmatched.xy", [[2, 100]])
    bounds = [(3.0, 5.0), (9.0, 11.0), (24.0, 26.0)]
    monkeypatch.setattr(
        pxrd,
        "_fit_exp_peak",
        lambda *, peak_range, **_kw: {"two_theta": np.mean(peak_range)},
    )
    stored = pxrd.extract_peak_regions(
        "cof", "incl", bounds, xy_folder="patterns"
    )
    original = {name: frame.copy() for name, frame in stored.items()}
    monkeypatch.setattr(
        pxrd, "_fit_exp_peak", lambda **_kw: pytest.fail("unexpected refit")
    )
    regions, summary = pxrd.peak_position_diagnostics()
    layer = regions[regions["structure"] == "layer"]
    assert layer["region"].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(layer[["region_min", "region_max"]], bounds)
    np.testing.assert_allclose(
        layer["experimental_two_theta_deg"], [4, 10, 25]
    )
    np.testing.assert_allclose(
        layer["simulated_centroid_deg"], [4.3, 9.8, np.nan]
    )
    np.testing.assert_allclose(
        layer["delta_two_theta_deg"], [0.3, -0.2, np.nan]
    )
    assert layer["n_reflections"].tolist() == [2, 1, 0]
    unmatched = regions[regions["structure"] == "unmatched"]
    assert unmatched["region"].tolist() == [1, 2, 3]
    assert unmatched["delta_two_theta_deg"].isna().all()
    summary = summary.set_index("structure")
    assert summary.loc["layer", "n_comparable"] == 2
    assert summary.loc["unmatched", "n_comparable"] == 0
    stats = ["mean_delta_deg", "min_delta_deg", "max_delta_deg"]
    np.testing.assert_allclose(summary.loc["layer", stats], [0.05, -0.2, 0.3])
    assert summary.loc["unmatched", stats].isna().all()
    for name, frame in original.items():
        pd.testing.assert_frame_equal(stored[name], frame)
    assert not list(tmp_path.rglob("*.cif"))


@pytest.mark.unit
def test_sim_peak_centroid_and_median_scale_factor() -> None:
    """This test ensures PXRD centroids and Bragg-law median scaling remain deterministic."""
    pxrd = cl.PXRD()
    two_peaks = pd.DataFrame(
        {
            "two_theta_deg": [3.8846, 3.8948],
            "relative_intensity": [100.0, 99.97],
        }
    )
    assert pxrd._sim_peak_centroid(two_peaks) == pytest.approx(
        3.8897, abs=0.0001
    )
    assert pxrd._sim_peak_centroid(two_peaks.iloc[:1]) == pytest.approx(3.8846)
    with pytest.raises(ValueError, match="No retained"):
        pxrd._sim_peak_centroid(two_peaks.iloc[:0])

    factors = [1.0245, 1.0152, 1.0230, 1.0246]
    rows: list[dict[str, float | int | str]] = []
    for region, factor in enumerate(factors, start=1):
        exp_theta = 4.0
        sim_theta = np.degrees(
            2 * np.arcsin(factor * np.sin(np.radians(exp_theta / 2)))
        )
        rows.extend(
            [
                {
                    "region": region,
                    "source": "exp",
                    "two_theta": exp_theta,
                    "relative_intensity": np.nan,
                },
                {
                    "region": region,
                    "source": "sim",
                    "two_theta": sim_theta,
                    "relative_intensity": 100.0,
                },
            ]
        )
    assert pxrd._median_scale_factor(pd.DataFrame(rows)) == pytest.approx(
        1.02375, abs=0.0001
    )
    with pytest.raises(ValueError, match="No valid"):
        pxrd._median_scale_factor(
            pd.DataFrame(
                columns=["region", "source", "two_theta", "relative_intensity"]
            )
        )


def _ase_stage(folder: Path) -> None:
    (folder / "optimization_provenance.json").write_text(
        '{"route":"ASE","calculator":"ase.calculators.emt.EMT","settings":{"parameters":{"asap_cutoff":false}}}'
    )


def _record_scaling_inputs(
    pxrd: cl.PXRD, root: Path, tag: str, stem: str
) -> None:
    _ase_stage(root / f"4_{root.name}_optimization")
    cif = root / f"4_{root.name}_optimization" / tag / f"{stem}.cif"
    xy = root / f"5_{root.name}_analysis" / "pxrd_xy" / tag / f"{stem}.xy"
    xy.parent.mkdir(parents=True, exist_ok=True)
    xy.write_text("4 100")
    pxrd._scaling_inputs[tag, stem] = (
        hashlib.sha256(
            (cif.parent.parent / "optimization_provenance.json").read_bytes()
        ).digest(),
        hashlib.sha256(cif.read_bytes()).digest(),
        hashlib.sha256(xy.read_bytes()).digest(),
    )


@pytest.mark.unit
@pytest.mark.parametrize("layers", [1, 4])
def test_generate_scaled_cif_scales_in_plane_vectors(
    layers: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This test ensures scaled CIF generation changes only in-plane cell vectors."""
    monkeypatch.chdir(tmp_path)
    source_dir = tmp_path / "cof-a" / "4_cof-a_optimization" / "serr"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "original_structure.cif"
    original = Atoms(
        "C", positions=[[1.0, 2.0, 3.0]], cell=[10.0, 20.0, 30.0], pbc=True
    )
    from coflandscaper._internal.site_identity import (
        SITE_ID,
        prepare_opt_layers,
        read_sites,
        write_sites,
    )

    original.new_array(SITE_ID, np.array(["CCL0L0P1N1"]))
    original = prepare_opt_layers(original, layers)
    write_sites(source_path, original)
    pxrd = cl.PXRD()
    pxrd._peak_workflow = (tmp_path / "cof-a", "opt")
    pxrd._peak_data_by_structure = {
        ("serr", "original_structure"): pd.DataFrame(
            {
                "region": [1],
                "source": ["exp"],
                "two_theta": [4.0],
                "relative_intensity": [np.nan],
            }
        )
    }
    _record_scaling_inputs(
        pxrd, tmp_path / "cof-a", "serr", "original_structure"
    )
    monkeypatch.setattr(pxrd, "_median_scale_factor", lambda _data: 1.0237)
    with pytest.warns(UserWarning, match="interlayer spacing"):
        output = Path(
            pxrd.generate_scaled_cif("cof-a", "serr")["original_structure"]
        )
    scaled = read_sites(output, required=True)
    np.testing.assert_array_equal(
        scaled.arrays[SITE_ID], original.arrays[SITE_ID]
    )
    assert output == Path(
        "cof-a/6_cof-a_scaling/scaling/serr/original_structure_1.0237.cif"
    )
    assert scaled.cell.lengths() == pytest.approx(
        [10.237, 20.474, 30.0 * layers]
    )
    assert scaled.positions[0] == pytest.approx([1.0237, 2.0474, 3.0])
    assert capsys.readouterr().out == ""
    with pytest.warns(UserWarning, match="interlayer spacing"):
        pxrd.generate_scaled_cif("cof-a", "serr", print_scale_factor=True)
    assert capsys.readouterr().out == (
        "Applied in-plane scale factor: 1.0237 (+2.37%)\n"
    )

    from ase.calculators.emt import EMT
    from ase.optimize import LBFGS

    monkeypatch.setattr(LBFGS, "run", lambda *_args, **_kwargs: True)
    cl.GeometryOpt(calculator=EMT()).run_fixed("cof-a", "serr")
    relaxed = read_sites(
        Path("cof-a/6_cof-a_scaling/postopt/serr") / output.name, required=True
    )
    np.testing.assert_allclose(relaxed.cell.array, scaled.cell.array)
    np.testing.assert_array_equal(
        relaxed.arrays[SITE_ID], scaled.arrays[SITE_ID]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("factor", "level"),
    [
        (0.8999, "exceeding 10%"),
        (0.90, "exceeds 3%"),
        (0.9699, "exceeds 3%"),
        (0.97, None),
        (1.03, None),
        (1.0301, "exceeds 3%"),
        (1.10, "exceeds 3%"),
        (1.1001, "exceeding 10%"),
    ],
)
def test_scaling_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factor: float,
    level: str | None,
) -> None:
    """Both warning levels are advisory and use strict percentage thresholds."""
    monkeypatch.chdir(tmp_path)
    folder = Path("cof/4_cof_optimization/incl")
    folder.mkdir(parents=True)
    write(folder / "sample.cif", Atoms("C", cell=[10, 10, 15], pbc=True))
    pxrd = cl.PXRD()
    pxrd._peak_workflow = (tmp_path / "cof", "opt")
    pxrd._peak_data_by_structure = {
        ("incl", "sample"): pd.DataFrame({"region": [1]})
    }
    _record_scaling_inputs(pxrd, tmp_path / "cof", "incl", "sample")
    monkeypatch.setattr(pxrd, "_median_scale_factor", lambda _data: factor)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = pxrd.generate_scaled_cif("cof", "incl")["sample"]
    assert Path(output).is_file()
    advisory, *corrections = caught
    assert "scale_regions" in str(advisory.message)
    assert "keeping c fixed" in str(advisory.message)
    assert "interlayer spacing" in str(advisory.message)
    assert "All extracted regions" in str(advisory.message)
    if level is None:
        assert not corrections
    else:
        (warning,) = corrections
        message = str(warning.message)
        assert level in message
        assert f"{factor} ({(factor - 1) * 100:+.2f}%)" in message
        assert "Visually inspect" in message
        assert "bond distortion and layer buckling" in message


@pytest.mark.unit
def test_generate_scaled_cif_requires_peak_data_and_explicit_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures scaled CIF selection uses current peak-data state."""
    monkeypatch.chdir(tmp_path)
    source_dir = tmp_path / "cof-a" / "4_cof-a_optimization" / "serr"
    source_dir.mkdir(parents=True)
    _ase_stage(source_dir.parent)
    pxrd = cl.PXRD()
    pxrd._peak_workflow = (tmp_path / "cof-a", "opt")
    pxrd._peak_data_by_structure = {
        ("serr", "b"): pd.DataFrame({"region": [1]}),
    }
    with (
        pytest.warns(UserWarning, match="interlayer spacing"),
        pytest.raises(FileNotFoundError, match="No CIF files"),
    ):
        pxrd.generate_scaled_cif("cof-a", "serr")
    for name in ["a.cif", "b.cif"]:
        write(source_dir / name, Atoms("C", cell=[5, 5, 5], pbc=True))
    _record_scaling_inputs(pxrd, tmp_path / "cof-a", "serr", "b")
    monkeypatch.setattr(pxrd, "_median_scale_factor", lambda _data: 1.0)
    with pytest.warns(UserWarning, match="interlayer spacing"):
        assert (
            Path(
                pxrd.generate_scaled_cif("cof-a", "serr", source_cif="b.cif")[
                    "b"
                ]
            ).name
            == "b_1.0000.cif"
        )


@pytest.mark.unit
def test_generate_scaled_cif_uses_selected_scale_regions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures only selected extracted regions reach scaling."""
    pxrd = cl.PXRD()
    peak_data = pd.DataFrame(
        {
            "region": [1, 2],
            "source": ["exp", "exp"],
            "two_theta": [4.0, 5.0],
            "relative_intensity": [np.nan, np.nan],
        }
    )
    pxrd._peak_workflow = (tmp_path / "cof-a", "opt")
    pxrd._peak_data_by_structure = {("serr", "structure"): peak_data}
    captured: list[pd.DataFrame] = []

    def capture_scale_factor(data: pd.DataFrame) -> float:
        captured.append(data)
        return 1.0

    monkeypatch.setattr(pxrd, "_median_scale_factor", capture_scale_factor)
    source_dir = tmp_path / "cof-a" / "4_cof-a_optimization" / "serr"
    source_dir.mkdir(parents=True)
    write(source_dir / "structure.cif", Atoms("C", cell=[1, 1, 1], pbc=True))
    monkeypatch.chdir(tmp_path)
    _record_scaling_inputs(pxrd, tmp_path / "cof-a", "serr", "structure")
    with pytest.warns(UserWarning, match="interlayer spacing") as caught:
        pxrd.generate_scaled_cif("cof-a", "serr", scale_regions=[2])
    assert len(caught) == 1
    assert "All extracted regions" not in str(caught[0].message)
    assert captured[0]["region"].unique().tolist() == [2]


@pytest.mark.unit
def test_plot_sim_vs_exp_rejects_stale_peak_data_source() -> None:
    """This test ensures postopt plots never annotate peak data extracted from opt."""
    pxrd = cl.PXRD()
    pxrd._peak_data_by_structure = {
        ("serr", "sample"): pd.DataFrame({"region": [1]})
    }
    pxrd._peak_workflow = (Path("cof-a").resolve(), "opt")
    with pytest.raises(ValueError, match="different COF or structure source"):
        pxrd.plot_sim_vs_exp(
            "cof-a", mode="serr", source="postopt", show=False
        )


@pytest.mark.unit
def test_plot_region_selector_requires_current_peak_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures region selectors use stored regions and reject invalid state."""
    pxrd = cl.PXRD()
    with pytest.raises(ValueError, match="No peak-region data"):
        pxrd.plot_sim_vs_exp(
            "cof-a", mode="serr", xlim="region[1]", show=False
        )
    xy_dir = tmp_path / "cof-a" / "5_cof-a_analysis" / "pxrd_xy" / "serr"
    xy_dir.mkdir(parents=True)
    np.savetxt(xy_dir / "sample.xy", [[3.0, 1.0]])
    exp_file = tmp_path / "experimental.xy"
    np.savetxt(exp_file, [[3.0, 1.0]])
    monkeypatch.chdir(tmp_path)
    pxrd._peak_data_by_structure = {
        ("serr", "sample"): pd.DataFrame(
            {"region": [1], "region_min": [3.0], "region_max": [5.0]}
        )
    }
    pxrd._peak_workflow = (Path("cof-a").resolve(), "opt")
    with pytest.raises(ValueError, match="does not exist"):
        pxrd.plot_sim_vs_exp(
            "cof-a",
            mode="serr",
            xlim="region[2]",
            exp_xy_file=exp_file,
            show=False,
        )
    with pytest.raises(ValueError, match="must use the form"):
        pxrd.plot_sim_vs_exp("cof-a", mode="serr", xlim="region-1", show=False)


@pytest.mark.unit
def test_extract_peaks_postopt_uses_postanalysis_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This test ensures postopt peak CSV extraction uses postanalysis input and output roots."""
    xy_dir = tmp_path / "cof-a" / "7_cof-a_postanalysis" / "pxrd_xy" / "incl"
    xy_dir.mkdir(parents=True)
    np.savetxt(xy_dir / "sample.xy", [[5.0, 1.0]])
    monkeypatch.chdir(tmp_path)
    cl.PXRD().extract_peaks(
        "cof-a", mode="incl", source="postopt", print_peaks=False
    )
    assert (
        tmp_path
        / "cof-a"
        / "7_cof-a_postanalysis"
        / "pxrd_peaks"
        / "incl"
        / "sample_all.csv"
    ).exists()


@pytest.mark.unit
def test_pxrd3d_flat_default_and_custom_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3D diffraction keeps a single input/output route without mode folders."""
    calls: list[tuple[Path, Path]] = []

    def fake_produce_xy(
        _self, input_folder, output_folder=None, **_options
    ) -> str:
        assert output_folder is not None
        calls.append((Path(input_folder), Path(output_folder)))
        return str(output_folder)

    monkeypatch.setattr(cl.PXRD, "produce_xy", fake_produce_xy)
    pxrd = cl.PXRD3D()
    assert pxrd.run("cof-a") == "cof-a/3_cof-a_analysis/pxrd_xy"
    assert (
        pxrd.run(
            "cof-a", input_folder="custom-cifs", output_folder="custom-xy"
        )
        == "custom-xy"
    )
    assert calls == [
        (
            Path("cof-a/2_cof-a_optimization"),
            Path("cof-a/3_cof-a_analysis/pxrd_xy"),
        ),
        (Path("custom-cifs"), Path("custom-xy")),
    ]


@pytest.mark.unit
def test_pxrd3d_extracts_flat_peak_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Peak normalization, ranking, and CSV export use the framework layout."""
    monkeypatch.chdir(tmp_path)
    xy_folder = Path("cof-a/3_cof-a_analysis/pxrd_xy")
    xy_folder.mkdir(parents=True)
    np.savetxt(
        xy_folder / "cof-a_opt.xy",
        np.array([[4, 2], [8, 8], [12, 0.01]], dtype=float),
    )
    peaks = cl.PXRD3D().extract_peaks("cof-a", max_peaks=1)
    assert list(peaks.columns) == [
        "structure",
        "rank",
        "two_theta_deg",
        "relative_intensity",
    ]
    assert peaks.to_dict("records") == [
        {
            "structure": "cof-a_opt",
            "rank": 1,
            "two_theta_deg": 8.0,
            "relative_intensity": 100.0,
        }
    ]
    csv_path = Path("cof-a/3_cof-a_analysis/pxrd_peaks/cof-a_opt_all.csv")
    assert csv_path.is_file()
    assert "Stacking" not in csv_path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_pxrd3d_plots_without_stacking_annotations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_xy: np.ndarray,
    shown_figures: list[Figure],
) -> None:
    """Both plot types export PDFs without attempting layer metric lookup."""
    monkeypatch.chdir(tmp_path)
    xy_folder = Path("cof-a/3_cof-a_analysis/pxrd_xy")
    xy_folder.mkdir(parents=True)
    np.savetxt(xy_folder / "cof-a_opt.xy", exported_xy)
    exp_folder = Path("experimental_pxrd")
    exp_folder.mkdir()
    np.savetxt(exp_folder / "sample.xy", [[4, 1], [8, 5], [12, 2]])

    def fail_stacking_lookup(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("3D plotting must not request ILD or ILS")

    monkeypatch.setattr(cl.PXRD, "_load_stacking_values", fail_stacking_lookup)
    pxrd = cl.PXRD3D()
    simulated = pxrd.plot_sim("cof-a")
    compared = pxrd.plot_sim_vs_exp("cof-a")
    sim_figure, comparison_figure = shown_figures
    (sim_line,) = sim_figure.axes[0].lines
    np.testing.assert_array_equal(sim_line.get_xydata(), exported_xy)
    exp_line, comparison_line = comparison_figure.axes[0].lines
    np.testing.assert_array_equal(exp_line.get_ydata(), [0, 4, 1])
    np.testing.assert_array_equal(
        comparison_line.get_xdata(), exported_xy[:, 0]
    )
    np.testing.assert_allclose(
        np.asarray(comparison_line.get_ydata()), exported_xy[:, 1] * 4 / 25
    )
    assert simulated == [
        "cof-a/3_cof-a_analysis/pxrd_plots/simulated/cof-a_opt.pdf"
    ]
    assert compared == ["cof-a/3_cof-a_analysis/pxrd_plots/cof-a_opt.pdf"]
    assert all(
        Path(path).is_file() and Path(path).stat().st_size > 0
        for path in simulated + compared
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "export_xy", "intensities", "expected_heights"),
    [
        ("both", False, [10, 10, 10], [15, 15, 15]),
        ("incl", True, [10], [15]),
        ("serr", True, [10, 25, 5], [6, 15, 3]),
    ],
)
def test_screen_landscape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shown_figures: list[Figure],
    mode: str,
    export_xy: bool,
    intensities: list[int],
    expected_heights: list[int],
) -> None:
    """Check matrix pages against the standard comparison and unscaled XY export."""
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(cl.PXRD.__module__)
    exp = Path("experimental_pxrd")
    exp.mkdir()
    (exp / "exp.xy").write_text("5 9\n10 19\n15 4\n")
    tags = ["serr", "incl"] if mode == "both" else [mode]
    configurations = [
        (slip, height)
        for slip in (100, -20)
        for height in (100, 35, 32, 38, 40)
    ]
    for tag in tags:
        matrix = Path("cof/2_cof_matrix") / tag
        matrix.mkdir(parents=True)
        for slip, height in configurations:
            (matrix / f"cof_z{height}_L{slip}_{tag}.cif").touch()

    monkeypatch.setattr(module, "XRDCalculator", _FakeCalculator)
    monkeypatch.setattr(module.Structure, "from_file", lambda _path: object())
    pattern = _FakePattern()
    pattern.x = pattern.x[: len(intensities)]
    pattern.y = np.array(intensities, dtype=float)
    monkeypatch.setattr(
        _FakeCalculator, "get_pattern", lambda *_args, **_kwargs: pattern
    )

    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "sample.cif").touch()
    pxrd = cl.PXRD()
    xy_dir = pxrd.produce_xy(reference)
    xy = np.loadtxt(Path(xy_dir) / "sample.xy")
    pxrd.plot_sim_vs_exp(
        "cof", mode=tags[0], simulated_xy_folder=xy_dir, save=False
    )
    (figure,) = shown_figures
    comparison = np.asarray(figure.axes[0].lines[1].get_xydata())
    np.testing.assert_array_equal(comparison[:, 0], xy[:, 0])
    np.testing.assert_allclose(comparison[xy[:, 1] > 0, 1], expected_heights)
    pages = []
    save = module.PdfPages.savefig

    def capture_page(pdf, fig, **kwargs):
        assert len(fig.axes) == 9
        panels = [ax for ax in fig.axes if ax.get_visible()]
        pages.append([ax.get_title() for ax in panels])
        for ax in panels:
            experimental, simulated = ax.lines
            assert not ax.collections
            np.testing.assert_array_equal(experimental.get_ydata(), [5, 15, 0])
            np.testing.assert_array_equal(simulated.get_xydata(), comparison)
            assert ax.get_xlim() == (1.5, 30.0)
        save(pdf, fig, **kwargs)

    monkeypatch.setattr(module.PdfPages, "savefig", capture_page)
    if export_xy:
        results = pxrd.screen_landscape("cof", mode, export_xy=True)
    else:
        stale = Path("cof/3_cof_landscape/pxrd") / tags[0] / "xy/old.xy"
        stale.parent.mkdir(parents=True)
        stale.write_text("old data")
        with pytest.warns(UserWarning, match="landscape XY"):
            results = pxrd.screen_landscape("cof", mode)
        assert stale.read_text() == "old data"

    labels = [
        f"ILS {s / 10:g} Å   ILD {h / 10:g} Å"
        for s, h in sorted(configurations)
    ]
    assert pages == [labels[:9], labels[9:]] * len(tags)
    assert list(results) == tags
    for tag, report in results.items():
        folder = Path("cof/3_cof_landscape/pxrd") / tag
        assert Path(report) == folder / f"cof_{tag}.pdf"
        assert Path(report).read_bytes().startswith(b"%PDF")
        assert not list(folder.rglob("*.csv"))
        files = sorted(folder.rglob("*.xy"))
        if export_xy:
            assert len(files) == len(configurations)
            np.testing.assert_array_equal(np.loadtxt(files[0], ndmin=2), xy)
            np.testing.assert_array_equal(
                xy[xy[:, 1] > 0], np.column_stack((pattern.x, pattern.y))
            )
            np.testing.assert_array_equal(
                xy[[0, -1]], [[1.5, 0.0], [30.0, 0.0]]
            )
        else:
            assert files == ([stale] if tag == tags[0] else [])


@pytest.mark.unit
def test_screen_landscape_requires_labelled_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    exp = Path("measured.xy")
    exp.write_text("3 1\n5 2\n")
    pxrd = cl.PXRD()
    with pytest.raises(FileNotFoundError, match="No matrix CIFs"):
        pxrd.screen_landscape("sample", "incl", exp_xy_file=exp)
    folder = Path("sample/2_sample_matrix/incl")
    folder.mkdir(parents=True)
    (folder / "unknown.cif").touch()
    with pytest.raises(ValueError, match=r"unknown\.cif"):
        pxrd.screen_landscape("sample", "incl", exp_xy_file=exp)


@pytest.mark.unit
def test_shared_stems_and_scaling_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shown_figures: list[Figure],
) -> None:
    monkeypatch.chdir(tmp_path)
    pxrd = cl.PXRD()
    root = Path("sample/5_sample_analysis")
    exp = tmp_path / "exp.xy"
    np.savetxt(exp, [[4, 1], [5, 3], [6, 1]])
    monkeypatch.setattr(
        pxrd, "_fit_exp_peak", lambda **_kwargs: {"two_theta": 5.0}
    )
    for tag, theta in [("serr", 4.9), ("incl", 5.1)]:
        folder = root / "pxrd_xy" / tag
        folder.mkdir(parents=True)
        np.savetxt(
            folder / "same.xy", np.array([[4, 0], [theta, 100], [6, 0]])
        )
        np.savetxt(
            folder / f"{tag}only.xy", np.array([[4, 0], [theta, 100], [6, 0]])
        )
        cif = Path("sample/4_sample_optimization") / tag / "same.cif"
        cif.parent.mkdir(parents=True)
        write(cif, Atoms("C", cell=[5, 5, 6], pbc=True))

    def extract(*, source: str = "opt") -> None:
        result = pxrd.extract_peak_regions(
            "sample",
            "both",
            [(4, 6)],
            xy_folder=root / "pxrd_xy",
            source=source,
        )
        assert {"serr/same", "incl/same"} <= result.keys()

    stage = Path("sample/4_sample_optimization")
    _ase_stage(stage)
    extract()
    regions, summary = pxrd.peak_position_diagnostics()
    assert len(summary) == 4
    offsets = regions[regions["structure"] == "same"].set_index("mode")
    assert offsets.loc["serr", "delta_two_theta_deg"] == pytest.approx(-0.1)
    assert offsets.loc["incl", "delta_two_theta_deg"] == pytest.approx(0.1)
    assert not (root / "pxrd_peaks/incl/serronly_regions.csv").exists()
    with pytest.raises(ValueError, match="this COF"):
        pxrd.generate_scaled_cif("other", "both")
    with pytest.warns(UserWarning, match="interlayer spacing"):
        outputs = pxrd.generate_scaled_cif(
            "sample", "both", source_cif="same.cif"
        )
    assert set(outputs) == {"serr/same", "incl/same"}
    with pytest.raises(ValueError, match="must name"):
        pxrd.generate_scaled_cif(
            "sample", "incl", source_cif="../serr/same.cif"
        )
    with (Path("sample/4_sample_optimization/incl/same.cif")).open("a") as f:
        f.write("\n# replaced\n")
    with (
        pytest.warns(UserWarning, match="interlayer spacing"),
        pytest.raises(ValueError, match="provenance"),
    ):
        pxrd.generate_scaled_cif("sample", "incl")
    extract(source="postopt")
    with pytest.raises(ValueError, match="optimized ASE"):
        pxrd.generate_scaled_cif("sample", "incl")
    marker = stage / "optimization_provenance.json"
    marker.unlink()
    extract()
    with pytest.raises(ValueError, match="provenance"):
        pxrd.generate_scaled_cif("sample", "incl")
    marker.write_text(
        '{"route":"CRYSTAL23","calculator":"CRYSTAL23","settings":{"post_block":"BASISSET"}}'
    )
    with pytest.raises(ValueError, match="provenance"):
        pxrd.generate_scaled_cif("sample", "incl")
    plots = pxrd.plot_sim_vs_exp(
        "sample",
        "both",
        exp_xy_file=exp,
        simulated_xy_folder=root / "pxrd_xy",
        output_folder="plots",
        xlim="region[1]",
        show=False,
        show_stacking_values=False,
    )
    assert not shown_figures
    for tag in ("incl", "serr"):
        out = Path("plots") / tag / "same_region1.pdf"
        assert str(out) in plots
        assert out.is_file()
