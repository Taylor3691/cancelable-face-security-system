"""Unit tests for ``Source/utils/report.py`` and the notebooks (CPU-only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from utils import report
from utils.metrics import d_sys, eer_auc


# ── report.py ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _no_gui(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")


@pytest.mark.parametrize("table", [report.PAPER_TAB1, report.PAPER_TAB2])
def test_paper_psr_averages_match_transcribed_cells(table):
    for fmr in ("0.1%", "0.01%", "0.001%"):
        cells = [v for (d, _, f), v in table.items() if f == fmr and d != "average"]
        assert len(cells) == 8
        assert np.mean(cells) == pytest.approx(table[("average", "all", fmr)], abs=0.006)


def test_paper_tab4_and_tab6_transcription():
    assert len(report.PAPER_TAB4) == 24
    keys = [v for (name,), v in report.PAPER_TAB6.items() if name != "std"]
    assert np.mean(keys) == pytest.approx(93.51, abs=0.005)
    assert np.std(keys) == pytest.approx(report.PAPER_TAB6[("std",)], abs=0.005)


def test_show_table_prints_measured_paper_and_difference(capsys):
    rows = [
        {"dataset": "celebahq", "model": "ir152", "fmr": "0.1%", "measured": 90.0},
        {"dataset": "celebahq", "model": "ir152", "fmr": "0.01%", "measured": None},
        {"dataset": "celebahq", "model": "khac", "fmr": "0.1%", "measured": 1.0},
    ]
    assert report.show_table(rows, report.PAPER_TAB1, title="Bảng 1") is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Bảng 1"
    assert lines[1].split("  ")[0] == "dataset"
    assert lines[3].split() == ["celebahq", "ir152", "0.1%", "90.00", "95.47", "-5.47"]
    assert lines[4].split() == ["celebahq", "ir152", "0.01%", "Chưa", "chạy", "84.28", "–"]
    assert lines[5].split() == ["celebahq", "khac", "0.1%", "1.00", "–", "–"]


def test_show_table_without_paper_has_no_paper_columns(capsys):
    report.show_table([{"model": "ir152", "measured": 0.12345}], digits=3)
    out = capsys.readouterr().out
    assert "0.123" in out
    assert "Bài báo" not in out


@pytest.mark.parametrize(
    ("rows", "paper", "message"),
    [
        ([], None, "non-empty"),
        ([{"m": "a", "measured": 1}, {"m": "a", "measured": 2}], None, "Duplicate"),
        ([{"m": "a", "measured": 1}, {"x": "b", "measured": 2}], None, "columns"),
        ([{"m": "a", "measured": 1}], {("b",): 1.0}, "No row matches"),
    ],
)
def test_show_table_rejects_bad_input(rows, paper, message):
    with pytest.raises(ValueError, match=message):
        report.show_table(rows, paper)


def test_plot_roc_draws_perfectly_separated_curve(tmp_path):
    result = eer_auc(np.array([0.9, 0.8]), np.array([0.1, 0.2]))
    path = tmp_path / "figures" / "roc.png"
    report.plot_roc({"IR152": {"Ảnh gốc": result}}, title="ROC", save_path=str(path))
    line = plt.gcf().axes[0].lines[0]
    assert len(line.get_xdata()) >= 2
    assert np.all(line.get_xdata() > 0)
    assert "EER 0.000, AUC 1.000" in line.get_label()
    assert path.stat().st_size > 0


def test_plot_scores_and_unlinkability_have_one_panel_per_model():
    rng = np.random.default_rng(0)
    mated, non_mated = rng.normal(0.5, 0.1, 100), rng.normal(0.0, 0.1, 500)
    report.plot_scores(
        {m: {"Genuine": mated, "Impostor": non_mated} for m in ("a", "b")},
        thresholds={"a": 0.3},
    )
    assert len(plt.gcf().axes) == 2
    result = d_sys(mated, non_mated)
    report.plot_unlinkability({m: result for m in ("a", "b")})
    axes = plt.gcf().axes
    assert len(axes) == 4  # densities and D(s) on separate axes, never a twin axis
    assert f"D_sys = {result['d_sys']:.3f}" in axes[0].get_title()


def test_plots_reject_empty_panels_and_too_many_series():
    with pytest.raises(ValueError, match="non-empty"):
        report.plot_roc({})
    scores = np.arange(4.0)
    with pytest.raises(ValueError, match="1 to 3 series"):
        report.plot_scores({"a": {str(i): scores for i in range(4)}})


def test_show_grid_reads_images_and_validates_shape(tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (32, 32), (200, 10, 10)).save(path)
    report.show_grid([[str(path)] * 2], ["Gốc", "Bảo vệ"], row_titles=["id1"], size=16)
    assert len(plt.gcf().axes) == 2
    with pytest.raises(ValueError, match="2 paths per row"):
        report.show_grid([[str(path)]], ["Gốc", "Bảo vệ"])
    with pytest.raises(ValueError, match="row titles"):
        report.show_grid([[str(path)]], ["Gốc"], row_titles=["a", "b"])
