from matplotlib import patches
import sys
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
                             QListWidget, QDoubleSpinBox, QComboBox, QPushButton)
from PyQt6.QtGui import QColor

from axel_pre_labeler.LableCore import LableCore
from axel_pre_labeler.Model import PcdFile
from axel_pre_labeler.axel_score.scoreBase import ScoreBase


def redraw(core: LableCore, ax,
           fig, canvas, info: QListWidget, showOverlap: bool = False,
           custom_cx: float | None = None, custom_cy: float | None = None,
           refl_threshold: float = 200,
           point_size: float = 36, overlay_point_size: float = 5,
           show_overlay: bool = True) -> None:

    best = core.best_axels(showOverlap)

    ax.clear()
    info.clear()
    high = core.reflectivity >= refl_threshold
    ax.scatter(core.x[high], core.y[high], s=point_size, alpha=0.5)
    edges = np.linspace(0, refl_threshold, 5)
    for lo, hi, color in zip(edges, edges[1:], ["#252525", "#525252", "#7f7f7f", "#a8a8a8"]):
        low = (core.reflectivity >= lo) & (core.reflectivity < hi)
        ax.scatter(core.x[low], core.y[low], color=color, s=point_size, alpha=0.5, label=f"refl {lo:.0f}-{hi:.0f}")
    if best:
        info.addItem(f"cy={best[0].cy:.3f}  sum={sum(a.score for a in best)}")
    first = True
    for i, axel in enumerate(best, 1):
        info.addItem(f"#{i}  cx={axel.cx:.3f}  cy={axel.cy:.3f}  score={axel.score}  inside={axel.inside.sum()}  border={axel.border.sum()}")
        if show_overlay:
            ax.scatter(core.x[axel.inside], core.y[axel.inside], color="green", s=overlay_point_size, label="inside" if first else None)
            ax.scatter(core.x[axel.border], core.y[axel.border], color="orange", s=overlay_point_size, label="border" if first else None)
        first = False

    for i, axel in enumerate(core.liftAxels, 1):
        info.addItem(f"LIFT #{i}  cx={axel.cx:.3f}  cy={axel.cy:.3f}  r={axel.radius:.3f}  score={axel.score}  inside={axel.inside.sum()}  border={axel.border.sum()}")
        info.item(info.count() - 1).setForeground(QColor("magenta"))
        if show_overlay:
            ax.scatter(core.x[axel.inside], core.y[axel.inside], color="magenta", s=overlay_point_size, label="lift inside" if i == 1 else None)
            ax.scatter(core.x[axel.border], core.y[axel.border], color="black", s=overlay_point_size, label="lift border" if i == 1 else None)

    if custom_cx is not None:
        border, inside = core.circle_helper(custom_cx, custom_cy)
        score = core.score.scores([custom_cx], custom_cy, np.float64(core.radius)).sum()
        info.insertItem(0, f"custom  cx={custom_cx:.3f}  cy={custom_cy:.3f}  score={score}  inside={inside.sum()}  border={border.sum()}")
        ax.scatter(core.x[inside], core.y[inside], color="purple", s=overlay_point_size, label="custom inside")
        ax.scatter(core.x[border], core.y[border], color="red", s=overlay_point_size, label="custom border")
        ax.add_patch(patches.Circle((custom_cx, custom_cy), core.radius, fill=False, ls="--", color="red"))

    if show_overlay:
        core.score.draw(ax)
    if core.LoadedCorrectly:
        for line in core.score.debug_info():
            info.addItem(line)
            info.item(info.count() - 1).setForeground(QColor("gray"))
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True)
    fig.tight_layout()
    canvas.draw_idle()

def RunGui(core: LableCore, files: list[str],
           point_size: float = 36, overlay_point_size: float = 5) -> None:
    app = QApplication([])
    fig = Figure()
    ax = fig.add_subplot()
    canvas = FigureCanvasQTAgg(fig)
    overlap = QCheckBox("showOverlap")
    overlay = QCheckBox("show overlay")
    overlay.setChecked(True)

    custom = QCheckBox("custom cx/cy")
    cx_spin = QDoubleSpinBox()
    cx_spin.setDecimals(3)
    cx_spin.setRange(float(core.x.min()), float(core.x.max()))
    cx_spin.setSingleStep(0.01)
    cy_spin = QDoubleSpinBox()
    cy_spin.setDecimals(3)
    cy_spin.setRange(-10, 10)
    cy_spin.setSingleStep(0.01)
    cy_spin.setValue(core.cy)

    refl_spin = QDoubleSpinBox()
    refl_spin.setDecimals(0)
    refl_spin.setRange(0, 10000)
    refl_spin.setSingleStep(10)
    refl_spin.setValue(200)

    info = QListWidget()
    info.setFixedWidth(360)

    update = lambda: redraw(core, ax, fig, canvas, info, overlap.isChecked(),
                            cx_spin.value() if custom.isChecked() else None,
                            cy_spin.value() if custom.isChecked() else None,
                            refl_spin.value(),
                            point_size=point_size, overlay_point_size=overlay_point_size,
                            show_overlay=overlay.isChecked())

    def on_overlay():
        # redraw() clears the axes, which resets the zoom: keep the current view while toggling.
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        update()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        canvas.draw_idle()

    overlay.toggled.connect(on_overlay)
    refl_spin.valueChanged.connect(update)
    overlap.toggled.connect(update)
    custom.toggled.connect(update)
    cx_spin.valueChanged.connect(update)
    cy_spin.valueChanged.connect(update)

    file_box = QComboBox()
    file_box.addItems(files)

    def on_file(i):
        core.load_file(PcdFile.from_path(files[i]))
        cx_spin.setRange(float(core.x.min()), float(core.x.max()))
        update()

    file_box.currentIndexChanged.connect(on_file)

    # Live-tweakable LableCore parameters: (name, min, max, decimals, step)
    params = QHBoxLayout()
    TuneParameters(core, params,update, [(core, "cy", -10, 10, 3, 0.01),
                                  (core, "cy_tol_step", 0.001, 1, 3, 0.005), (core, "radius", 0.01, 10, 3, 0.01),
                                  (core, "thickness", 0.01, 1, 3, 0.01), (core, "start_offset", -10, 10, 3, 0.01)])

    score_params = QHBoxLayout()
    TuneParameters(core, score_params, update, core.score.get_tune_parameters())

    score_box = QComboBox()
    score_box.addItems(ScoreBase.implementations)
    score_box.setCurrentText(type(core.score).__name__)

    def on_score(name):
        core.score = ScoreBase.implementations[name](core)
        while score_params.count():
            score_params.takeAt(0).widget().deleteLater()
        TuneParameters(core, score_params, update, core.score.get_tune_parameters())
        on_file(file_box.currentIndex())  # reload: post_load_Calc + find_best_offset with the new score

    score_box.currentTextChanged.connect(on_score)

    file_row = QHBoxLayout()
    file_row.addWidget(file_box, 1)
    file_row.addWidget(QLabel("score"))
    file_row.addWidget(score_box)

    controls = QHBoxLayout()
    controls.addWidget(overlay)
    controls.addWidget(overlap)
    controls.addWidget(custom)
    controls.addWidget(cx_spin)
    controls.addWidget(cy_spin)
    controls.addWidget(QLabel("refl threshold"))
    controls.addWidget(refl_spin)
    export = QPushButton("Export")
    export.clicked.connect(lambda: core.export())
    controls.addWidget(export)

    plot_row = QHBoxLayout()
    plot_row.addWidget(canvas)
    plot_row.addWidget(info)

    window = QWidget()
    layout = QVBoxLayout(window)
    layout.addWidget(NavigationToolbar2QT(canvas, window))
    layout.addLayout(file_row)
    layout.addLayout(plot_row)
    layout.addLayout(controls)
    layout.addLayout(params)
    layout.addLayout(score_params)

    update()
    window.show()
    sys.exit(app.exec())


def TuneParameters(core, params: QHBoxLayout,update , list: list[tuple[object, str, float, float, float, float]]):
    for param_obj, name, lo, hi, dec, st in list:
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(dec)
        box.setSingleStep(st)
        box.setValue(getattr(param_obj, name))

        def on_change(v, name=name):
            setattr(param_obj, name, v)
            core.find_axels()
            core.find_lift_axels()
            update()

        box.valueChanged.connect(on_change)
        params.addWidget(QLabel(name))
        params.addWidget(box)
