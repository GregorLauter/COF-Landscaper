import inspect
from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.tri import TriContourSet

import coflandscaper as cl


@pytest.mark.integration
def test_landscape_display_keeps_standard_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both modes save the same plots whether or not display is requested."""
    monkeypatch.chdir(tmp_path)
    base = Path("cof-1/3_cof-1_landscape")
    modes = ("serr", "incl")
    for mode in modes:
        (base / mode).mkdir(parents=True)
        (base / f"cof-1_sp_energies_{mode}.csv").write_text(
            (
                "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
                "3,0,1,1,1,0.0\n"
                "4,0,2,1,2,1.0\n"
                "4,1,3,1,3,2.0\n"
            ),
            encoding="utf-8",
        )

    display = Mock(side_effect=plt.close)
    monkeypatch.setattr(plt, "show", display)
    landscape = cl.Landscape()
    assert inspect.signature(landscape.run).parameters["show"].default is False
    landscape.run("cof-1")
    display.assert_not_called()
    plots = [base / f"pes_cof-1_{mode}.png" for mode in modes]
    reference = [path.read_bytes() for path in plots]

    for show in (False, True):
        for path in plots:
            path.unlink()
        landscape.run("cof-1", show=show)
        assert display.call_count == (len(plots) if show else 0)
        assert [path.read_bytes() for path in plots] == reference


@pytest.mark.unit
def test_landscape_run_uses_dft_csv_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This test ensures run checks _dft CSV names and forwards dft=True."""
    base = tmp_path / "cof-1" / "3_cof-1_landscape"
    (base / "serr").mkdir(parents=True)
    (base / "incl").mkdir(parents=True)
    (base / "cof-1_sp_energies_serr_dft.csv").write_text(
        (
            "structure,z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        ),
        encoding="utf-8",
    )
    (base / "cof-1_sp_energies_incl_dft.csv").write_text(
        (
            "structure,z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        ),
        encoding="utf-8",
    )

    calls: list[tuple[str, bool]] = []

    def fake_run(
        _self: cl.Landscape,
        input_folder: str,
        cof_name: str | None = None,
        dft: bool = False,
        output_folder: str | None = None,
        colorscheme: str = "viridis",
        rel_energy_max: float | None = None,
        show_minima_markers: bool = True,
        minima_mode: str = "global",
        show_header: bool = True,
        show_title_block: bool = True,
        show: bool = False,
        method_label: str | None = None,
    ) -> None:
        assert method_label is None
        assert not show
        del (
            cof_name,
            output_folder,
            colorscheme,
            rel_energy_max,
            show_minima_markers,
            minima_mode,
            show_header,
            show_title_block,
            show,
        )
        calls.append((input_folder, dft))

    monkeypatch.setattr(cl.Landscape, "_plot_single_mode", fake_run)

    cl.Landscape().run(
        cof_name="cof-1",
        mode="both",
        input_folder=str(base),
        dft=True,
        show=False,
    )

    assert calls == [
        (str(base / "serr"), True),
        (str(base / "incl"), True),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dft", "method_label", "expected"),
    [
        (False, None, []),
        (False, "EMT", ["Level of Theory: EMT"]),
        (True, "unused", ["Level of Theory: DFT"]),
    ],
)
def test_landscape_level_of_theory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dft: bool,
    method_label: str | None,
    expected: list[str],
) -> None:
    """The title block uses DFT or an explicit ASE label, with extra calculator metadata."""
    monkeypatch.chdir(tmp_path)
    base = Path("cof/3_cof_landscape")
    (base / "incl").mkdir(parents=True)
    suffix = "_dft" if dft else ""
    (base / f"cof_sp_energies_incl{suffix}.csv").write_text(
        (
            "z,L,energy_eV,calculator,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
            "3,0,1,old,1,1,0.0\n"
            "4,0,2,old,1,2,1.0\n"
            "4,1,3,old,1,3,2.0\n"
        ),
        encoding="utf-8",
    )
    labels: list[str] = []

    def capture(figure: Figure, *_args: object, **_kwargs: object) -> None:
        labels.extend(
            text.get_text()
            for text in figure.axes[0].texts
            if text.get_text().startswith("Level of Theory:")
        )

    monkeypatch.setattr(Figure, "savefig", capture)
    cl.Landscape().run(
        "cof",
        mode="incl",
        dft=dft,
        method_label=method_label,
        show_title_block=True,
        show=False,
    )
    assert labels == expected


def _capture_landscape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **options,
) -> Figure:
    figures: list[Figure] = []
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *_a, **_kw: figures.append(fig)
    )
    cl.Landscape().run(
        "cof",
        mode="incl",
        input_folder=str(tmp_path),
        output_folder=str(tmp_path),
        minima_mode="local",
        **options,
    )
    return figures[0]


def _marker_coordinates(figure: Figure) -> dict[str, set[tuple[float, float]]]:
    return {
        str(artist.get_label()): {
            (float(y), float(x))
            for x, y in np.asarray(artist.get_offsets(), dtype=float)
        }
        for artist in figure.axes[0].collections
        if isinstance(artist, PathCollection)
    }


def test_minimum_markers_and_copied_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three strict minima including a corner, a shallow dip and an irregular endpoint.
    values = [
        [5, 4, 9, 3, 2.5],
        [4, 0.1, 9, 4, 3],
        [0.2, 0.12, 8, 5, 100],
        [0, 0.14, 10, 5, 100],
    ]
    rows = [
        (3 + i / 10, slip, energy)
        for i, row in enumerate(values)
        for slip, energy in zip([0, 1, 2, 3, 3.2], row, strict=True)
    ]
    csv = tmp_path / "cof_sp_energies_incl.csv"
    frame = pd.DataFrame(rows, columns=["z", "L", "energy_eV"])
    frame.assign(
        n_atoms=1,
        energy_eV_per_atom=frame.energy_eV,
        energy_rel_eV_per_atom=frame.energy_eV - frame.energy_eV.min(),
    ).to_csv(csv, index=False)
    original = csv.read_bytes()
    markers = {
        "Global Minimum": {(3.3, 0.0)},
        "Local Minima": {(3.1, 1.0), (3.0, 3.2)},
    }
    for cap in (None, 0.1, 0.5, 2.5, 5.0):
        assert (
            _marker_coordinates(
                _capture_landscape(tmp_path, monkeypatch, rel_energy_max=cap)
            )
            == markers
        )
    assert not _marker_coordinates(
        _capture_landscape(tmp_path, monkeypatch, show_minima_markers=False)
    )

    matrix = tmp_path / "matrix"
    matrix.mkdir()

    def filename(z, slip):
        return f"cof_z{round(10 * z)}_L{round(10 * slip):03d}_incl.cif"

    for z, slip, _ in rows:
        (matrix / filename(z, slip)).touch()
    manual = (3.2, 2.0)
    for mode, expected in [
        ("local", set.union(*markers.values())),
        ("global", markers["Global Minimum"]),
    ]:
        selected = tmp_path / mode
        cl.SelectCofs().run(
            "cof",
            mode="incl",
            autoselect_minima=mode,
            selections_incl=[manual],
            energy_csv=csv,
            input_folder=str(matrix),
            output_folder=str(selected),
        )
        assert {p.name for p in selected.glob("*.cif")} == {
            filename(*k) for k in expected | {manual}
        }
    assert csv.read_bytes() == original


def _pixel(figure: Figure, x: float, y: float) -> np.ndarray:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())
    px, py = figure.axes[0].transData.transform((x, y)).round().astype(int)
    return image[-1 - py, px, :3]


def test_outlier_triangle_contour_and_saturation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The plane on the three sampled vertices is E = 100 * ILS eV/atom.
    (tmp_path / "cof_sp_energies_incl.csv").write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3,0,0,1,0,0.0\n"
        "3,1,100,1,100,100.0\n"
        "4,0,0,1,0,0.0\n"
    )
    for cap in (0.5, 0.65, 3.25):
        figure = _capture_landscape(
            tmp_path,
            monkeypatch,
            rel_energy_max=cap,
            show_minima_markers=False,
        )
        filled, lines = figure.axes[0].collections
        assert isinstance(filled, TriContourSet)
        assert isinstance(lines, TriContourSet)
        level = 0.25 if cap != 0.5 else 0.5 * 6 / 13
        index = np.flatnonzero(
            np.isclose(np.asarray(lines.levels), level)
        ).item()
        vertices = np.concatenate(lines.allsegs[index])
        assert len(vertices) >= 2
        np.testing.assert_allclose(
            vertices[:, 0], level / 100, atol=1e-12, rtol=0
        )
        assert filled.get_clim() == pytest.approx((0, cap))
        expected = np.rint(np.array(plt.get_cmap("viridis")(1.0)[:3]) * 255)
        np.testing.assert_allclose(
            _pixel(figure, 0.42, 3.21), expected, atol=1
        )


def test_missing_samples_leave_holes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A missing interior site and an entire failed column remain blank in the actual plot.
    rows = [
        (z, slip, 1.0 + z + slip if slip != 4 else np.inf)
        for z in range(5)
        for slip in range(7)
        if (z, slip) != (2, 2)
    ]
    frame = pd.DataFrame(rows, columns=["z", "L", "energy_eV"])
    frame.assign(
        n_atoms=1,
        energy_eV_per_atom=frame.energy_eV,
        energy_rel_eV_per_atom=frame.energy_eV - frame.energy_eV.min(),
    ).to_csv(tmp_path / "cof_sp_energies_incl.csv", index=False)
    with pytest.warns(UserWarning, match="Excluded non-finite"):
        fig = _capture_landscape(
            tmp_path,
            monkeypatch,
            rel_energy_max=0.5,
            show_minima_markers=False,
        )
    fig.axes[0].grid(visible=False)
    for x, y in [(2.02, 2.02), (4.02, 2.02)]:
        np.testing.assert_array_equal(_pixel(fig, x, y), [255, 255, 255])
    assert not np.all(_pixel(fig, 5.48, 2.33) == 255)


def test_shallow_minimum_survives_rounding_in_relative_energies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # These distinct absolute energies coincide after subtracting the large reference.
    assert 3.15 + 1e16 == 3.2 + 1e16
    (tmp_path / "cof_sp_energies_incl.csv").write_text(
        "z,L,energy_eV,n_atoms,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "3,0,-1e16,1,-1e16,0.0\n"
        "3,1,6,1,6,1.0000000000000006e+16\n"
        "3,2,4,1,4,1.0000000000000004e+16\n"
        "4,0,6,1,6,1.0000000000000006e+16\n"
        "4,1,6,1,6,1.0000000000000006e+16\n"
        "4,2,3.2,1,3.2,1.0000000000000004e+16\n"
        "5,0,4,1,4,1.0000000000000004e+16\n"
        "5,1,3.2,1,3.2,1.0000000000000004e+16\n"
        "5,2,3.15,1,3.15,1.0000000000000004e+16\n"
    )
    figure = _capture_landscape(tmp_path, monkeypatch, rel_energy_max=1.0)
    assert _marker_coordinates(figure) == {
        "Global Minimum": {(3, 0)},
        "Local Minima": {(5, 2)},
    }


def test_per_atom_minima_and_small_energy_scale(tmp_path, monkeypatch) -> None:
    path = tmp_path / "cof_sp_energies_incl.csv"
    path.write_text(
        "structure,z,L,n_atoms,energy_eV,energy_eV_per_atom,energy_rel_eV_per_atom\n"
        "a,3,0,1,-1,-1,0\n"
        "b,3,1,2,-1.999999996,-0.999999998,2e-9\n"
        "c,4,0,1,-0.999999995,-0.999999995,5e-9\n"
    )
    figure = _capture_landscape(tmp_path, monkeypatch)
    assert _marker_coordinates(figure) == {"Global Minimum": {(3, 0)}}
    assert cl.SelectCofs()._local_minima_from_csv(path) == [(3, 0)]
    assert cl.SelectCofs()._global_minima_from_csv(path) == [(3, 0)]
    assert figure.axes[1].get_ylabel() == "Relative energy [eV/atom]"
    assert figure.axes[0].collections[0].get_clim()[1] == pytest.approx(
        5e-9, abs=1e-15
    )
    figure.canvas.draw()
    labels = [tick.get_text() for tick in figure.axes[1].get_yticklabels()]
    assert len(set(labels)) == len(labels) > 1
    assert any("e-" in text.get_text() for text in figure.axes[0].texts)
    path.write_text("z,L,energy_eV,energy_rel_eV\n3,0,-20,0\n")
    with pytest.raises(ValueError, match="Incompatible energy"):
        cl.SelectCofs()._global_minima_from_csv(path)
