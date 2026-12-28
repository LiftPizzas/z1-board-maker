"""Board maker: arranges parts on a workpiece for the Makera Z1, makes laser traces of its jobs, cuts single lines,
and makes jobs follow a surface that isn't flat."""
import json
import math
import os
import re
import sys
import time

import numpy as np
from PySide6.QtCore import QBuffer, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget)

import layout
import linecut
import makeprobe
import mks
import shapes
import surface
import z1

FROZEN = getattr(sys, "frozen", False)
PROGRAM = sys.executable if FROZEN else os.path.abspath(__file__)
HERE = os.path.dirname(PROGRAM)
SETTINGS_FILE = os.path.join(HERE, "boardmaker settings.json")
MACHINE_FILE = os.path.join(HERE, "machine.txt")
ANGLES = {"Quarter turns": range(0, 360, 90), "Half turns only (keeps grain)": (0, 180), "Don't turn": (0,),
          "Every 15° (slower)": range(0, 360, 15)}
ERRORS = (shapes.ShapeError, mks.MksError, makeprobe.JobError, OSError)
CLICK_REACH = 9        # pixels from a laser path that still count as on it
SAME_PATH = 0.2        # mm; depth passes this close together are picked as one
BOARD, TRACE, LINES, PROBE = range(4)       # the tabs
RAINBOW = ["#7a00c8", "#3a20c8", "#1070ff", "#10b040", "#f8e000", "#ff8a00", "#e01010"]      # low to high
GREYS = ["#000000", "#ffffff"]
LEAST_RANGE = 0.1      # mm; the colours cover at least this much, so a flat sheet doesn't look hilly
COLUMNS = ["Part", "Quantity", "Tabs", "Tab width", "Tab height"]


class Search(QThread):
    better = Signal(object, int, float)
    finished_with = Signal(object, int)
    failed = Signal(str)

    def __init__(self, bed, jobs, settings, parent):
        super().__init__(parent)
        self.bed, self.jobs, self.settings, self.stopping = bed, jobs, settings, False

    def run(self):
        seen = [None, 0]

        def progress(best, tries, done):
            seen[1] = tries
            self.better.emit(best if best is not seen[0] else None, tries, done)
            seen[0] = best
        try:
            result = layout.Planner(self.bed, self.jobs, self.settings).run(progress, lambda: self.stopping)
            self.finished_with.emit(result, seen[1])
        except Exception as e:             # shown to the user, rather than a search that never ends
            self.failed.emit(f"{type(e).__name__}: {e}")


def colours(amounts, grey):
    """Turn amounts from 0 (low) to 1 (high) into rows of red, green, blue."""
    stops = np.array([QColor(c).getRgb()[:3] for c in (GREYS if grey else RAINBOW)])
    at = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(amounts, at, s) for s in stops.T], axis=-1).round().astype(np.uint8)


def picture_of(rgb):
    h, w = rgb.shape[:2]
    return QImage(np.ascontiguousarray(rgb).tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()


class Legend(QWidget):
    """Which colour is which height."""

    def __init__(self):
        super().__init__()
        self.range, self.grey = None, False
        self.setFixedHeight(34)

    def paintEvent(self, _):
        if not self.range:
            return
        g, w = QPainter(self), self.width()
        g.drawImage(QRectF(0, 0, w, 14), picture_of(colours(np.linspace(0, 1, 256), self.grey)[None]))
        g.setPen(QColor("#777"))
        g.drawRect(QRectF(0, 0, w - 1, 14))
        g.setPen(self.palette().windowText().color())
        low, high = self.range
        for where, z in ((Qt.AlignLeft, low), (Qt.AlignHCenter, (low + high) / 2), (Qt.AlignRight, high)):
            g.drawText(QRectF(0, 16, w, 18), where, f"{z:+.2f} mm")


class View(QWidget):
    """The picture of the board. Everything is drawn in mm from the workpiece's front-left corner."""
    hole_clicked = Signal(int)
    picked = Signal()                    # the choice of laser paths changed
    spots_changed = Signal()             # a point to probe was added or removed

    def __init__(self, bed):
        super().__init__()
        self.bed = bed
        self.settings, self.layout, self.trace, self.stock = None, None, None, None
        self.tracing = False                 # showing a job's paths instead of the board
        self.empty = ""                      # what to say when there are none
        self.probing = False                 # clicks add and remove points to probe, not paths
        self.spots, self.heights = [], None  # those points, and what was measured there
        self.map = None                      # the surface through them in colour: (picture, its low and high corners)
        self.map_everywhere = self.map_grey = False
        self.low, self.high = np.zeros(2), np.ones(2) * 200          # what's in view; set when drawing
        self.zoom, self.pan, self.drag = 1.0, QPointF(0, 0), None
        self.box_from = self.box_to = None        # the selection rectangle's corners, while the button is down
        self.show_paths(None, None, False)
        self.setMouseTracking(True)
        self.setMinimumSize(300, 300)

    def area(self):
        """What has to be in view: (low corner, high corner)."""
        if self.tracing:
            pts = [(0, 0), self.stock or (0, 0)]
            for kind, value in self.trace or []:
                pts += value if kind == "path" else [value] if kind == "hole" else []
            pts = np.array(pts, float)
            return pts.min(0), np.maximum(pts.max(0), pts.min(0) + 10)
        s = self.settings
        low = np.subtract(self.bed.low, s.offset)
        high = np.subtract(self.bed.high, s.offset)
        return np.minimum(low, 0), np.maximum(high, (s.width, s.height))

    def scale(self):
        size = self.high - self.low
        return min((self.width() - 30) / size[0], (self.height() - 30) / size[1]) * self.zoom

    def to_screen(self, p):
        mid, k = (self.low + self.high) / 2, self.scale()
        return QPointF(self.width() / 2 + self.pan.x() + (p[0] - mid[0]) * k,
                       self.height() / 2 + self.pan.y() - (p[1] - mid[1]) * k)

    def to_mm(self, q):
        mid, k = (self.low + self.high) / 2, self.scale()
        return ((q.x() - self.width() / 2 - self.pan.x()) / k + mid[0],
                -(q.y() - self.height() / 2 - self.pan.y()) / k + mid[1])

    def hole_at(self, q):
        if self.tracing:
            return None
        p = np.add(self.to_mm(q), self.settings.offset)
        far = [math.dist(p, h) for h in self.bed.screws]
        i = int(np.argmin(far))
        return i if far[i] < max(5, 8 / self.scale()) else None

    def reset(self):
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.update()

    def wheelEvent(self, e):
        before = self.to_mm(e.position())
        self.zoom = min(max(self.zoom * 1.2 ** (e.angleDelta().y() / 120), 0.5), 40)
        self.pan += e.position() - self.to_screen(before)
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self.drag = e.position()
        elif e.button() == Qt.LeftButton and self.probing:
            if self.trace:
                self.click_spot(e.position())
        elif e.button() == Qt.LeftButton and self.tracing:
            self.box_from = self.box_to = e.position()
            self.point_at(e.position())
        elif e.button() == Qt.LeftButton:
            hole = self.hole_at(e.position())
            if hole is not None:
                self.hole_clicked.emit(hole)

    def mouseMoveEvent(self, e):
        if self.drag is not None:
            self.pan += e.position() - self.drag
            self.drag = e.position()
            self.update()
        elif self.probing:
            self.setCursor(Qt.CrossCursor if self.spot_at(e.position()) is None else Qt.PointingHandCursor)
        elif self.tracing:
            self.point_at(e.position())
        else:
            self.setCursor(Qt.ArrowCursor if self.hole_at(e.position()) is None else Qt.PointingHandCursor)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self.drag = None
        elif e.button() == Qt.LeftButton and self.box_from is not None:
            self.point_at(e.position())
            hit, self.box_from, self.box_to = self.hot, None, None
            if hit:
                self.off = self.off - hit if hit & self.off else self.off | hit
                self.picked.emit()
            self.point_at(e.position())
            self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self.reset()
        else:
            self.mousePressEvent(e)

    def leaveEvent(self, _):
        if self.box_from is None and self.hot:
            self.hot = set()
            self.update()

    # ------------------------------------------------------------ picking points to probe

    def spot_at(self, q):
        far = [(self.to_screen(p) - q).manhattanLength() for p in self.spots]
        return far.index(min(far)) if far and min(far) < 14 else None

    def click_spot(self, q):
        i = self.spot_at(q)
        if i is None:
            self.spots.append(tuple(round(v, 1) + 0.0 for v in self.to_mm(q)))
        else:
            del self.spots[i]
        self.heights = None
        self.spots_changed.emit()
        self.update()

    def along_cuts(self):
        """Points all along the paths, close together."""
        a, b, _ = self.lines
        n = np.ceil(np.hypot(*(b - a).T) / 3).astype(int) + 1
        i = np.repeat(np.arange(len(a)), n)
        t = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(np.maximum(n - 1, 1), n)
        return a[i] + t[:, None] * (b - a)[i]

    def show_map(self, grey, everywhere):
        """Colour the surface through the measured heights. Returns the lowest and highest colour, or None."""
        self.map, self.map_grey, self.map_everywhere, self.painted = None, grey, everywhere, None
        self.update()
        if self.heights is None or not self.lines:
            return None
        shape, cuts = surface.Surface(self.spots, self.heights), self.along_cuts()
        corners = np.array([cuts.min(0) - 5, cuts.max(0) + 5, *([(0, 0), self.stock] if self.stock else [])], float)
        low, high = corners.min(0), corners.max(0)
        nx, ny = np.maximum((high - low) / (high - low).max() * 300, 2).astype(int)
        x = low[0] + (np.arange(nx) + 0.5) / nx * (high - low)[0]
        y = high[1] - (np.arange(ny) + 0.5) / ny * (high - low)[1]
        z = shape(np.stack(np.meshgrid(x, y), axis=-1)).reshape(ny, nx)
        seen = shape(cuts)
        if everywhere:
            seen = z[(y > 0) & (y < self.stock[1])][:, (x > 0) & (x < self.stock[0])] if self.stock else z
        seen = np.append(seen, self.heights)
        middle, half = (seen.min() + seen.max()) / 2, max(np.ptp(seen), LEAST_RANGE) / 2
        self.map = picture_of(colours((z - middle) / half / 2 + 0.5, grey)), low, high
        return middle - half, middle + half

    def draw_map(self, g):
        picture, low, high = self.map
        g.save()
        g.setRenderHint(QPainter.SmoothPixmapTransform)
        if self.map_everywhere:
            if self.stock:
                g.setClipRect(self.box(0, 0, *self.stock))
            g.drawImage(self.box(*low, *high), picture)
        else:                                # a wide line along the cuts, filled with that part of the picture
            band = QPixmap(g.device().size())
            band.setDevicePixelRatio(g.device().devicePixelRatio())
            band.fill(Qt.transparent)
            with QPainter(band) as p:
                p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
                self.draw_paths(p, self.shapes, QPen(QColor("#000"), 7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setCompositionMode(QPainter.CompositionMode_SourceIn)
                p.drawImage(self.box(*low, *high), picture)
            self.draw_paths(g, self.shapes, QPen(QColor("#555"), 9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            g.drawPixmap(0, 0, band)
        g.restore()

    def draw_spots(self, g):
        for i, p in enumerate(self.spots):
            at = self.to_screen(p)
            g.setPen(QPen(QColor("#fff"), 1.5))
            g.setBrush(QColor("#1070ff"))
            g.drawEllipse(at, 9, 9)
            g.drawText(QRectF(at.x() - 12, at.y() - 9, 24, 18), Qt.AlignCenter, str(i + 1))
            if self.heights is not None:
                label = QRectF(at.x() - 27, at.y() + 11, 54, 17)
                g.setPen(Qt.NoPen)
                g.setBrush(QColor(20, 30, 45, 210))
                g.drawRoundedRect(label, 3, 3)
                g.setPen(QColor("#fff"))
                g.drawText(label, Qt.AlignCenter, f"{self.heights[i]:+.2f}")

    # ------------------------------------------------------------ picking laser paths

    def show_paths(self, trace, stock, keep_choice):
        """Show a planned trace. The paths in `off` (by their place in the list) are left out of the laser trace."""
        old = [self.bounds[i] for i in self.off] if keep_choice else []
        self.trace, self.stock, self.hot, self.off = trace, stock, set(), set()
        self.box_from = self.box_to = self.painted = None
        self.shapes, self.bounds, starts, ends, owners = {}, {}, [], [], []
        for i, (kind, value) in enumerate(trace or []):
            if kind == "name":
                continue
            pts = np.array(value, float).reshape(-1, 2)
            if len(pts) > 1:
                self.shapes[i] = QPolygonF([QPointF(*p) for p in pts])
            else:
                self.shapes[i] = QPointF(*pts[0])
                pts = np.vstack([pts, pts])
            self.bounds[i] = np.concatenate([pts.min(0), pts.max(0)])
            starts.append(pts[:-1])
            ends.append(pts[1:])
            owners.append(np.full(len(pts) - 1, i))
        self.lines = (np.vstack(starts), np.vstack(ends), np.concatenate(owners)) if starts else None
        if old:
            self.off = {i for i, b in self.bounds.items() if any(np.abs(b - o).max() < SAME_PATH for o in old)}
        self.update()

    def path_at(self, q):
        """The path nearest the mouse, if it's close enough, with any other depth passes over the same line."""
        a, b, owner = self.lines
        p, d = np.array(self.to_mm(q)), b - a
        t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        far = np.hypot(*(a + t[:, None] * d - p).T)
        k = int(far.argmin())
        if far[k] * self.scale() > CLICK_REACH:
            return set()
        near = self.bounds[int(owner[k])]
        return {i for i, o in self.bounds.items() if np.abs(o - near).max() < SAME_PATH}

    def boxing(self):
        """Whether the mouse has been dragged far enough to be laying out a rectangle, not clicking."""
        return self.box_from is not None and (self.box_to - self.box_from).manhattanLength() > 6

    def whole_only(self):
        """Dragging down the screen takes only what's fully inside; dragging up also takes what it touches."""
        return self.box_from.y() < self.box_to.y()

    def paths_in_box(self):
        corners = np.array([self.to_mm(self.box_from), self.to_mm(self.box_to)])
        low, high = corners.min(0), corners.max(0)
        if self.whole_only():
            return {i for i, b in self.bounds.items() if np.all(b[:2] >= low) and np.all(b[2:] <= high)}
        a, b, owner = self.lines
        d = np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)
        t = np.sort(np.stack([(low - a) / d, (high - a) / d]), axis=0)      # when each line enters and leaves
        touching = np.maximum(t[0].max(1), 0) <= np.minimum(t[1].min(1), 1)
        return {int(i) for i in np.unique(owner[touching])}

    def point_at(self, q):
        """The mouse moved over the laser paths: work out what a click or the rectangle would change."""
        if self.box_from is not None:
            self.box_to = q
        hot = set() if not self.lines else self.paths_in_box() if self.boxing() else self.path_at(q)
        self.setCursor(Qt.PointingHandCursor if hot and not self.boxing() else Qt.ArrowCursor)
        if hot != self.hot or self.box_from is not None:
            self.hot = hot
            self.update()

    # ------------------------------------------------------------ drawing

    def paintEvent(self, _):
        self.low, self.high = self.area()
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor("#24272b"))
        if self.tracing:
            self.draw_trace(g)
        elif self.settings:
            self.draw_board(g)

    def box(self, x0, y0, x1, y1):
        return QRectF(self.to_screen((x0, y1)), self.to_screen((x1, y0)))

    def circle(self, g, p, r):
        g.drawEllipse(self.to_screen(p), r * self.scale(), r * self.scale())

    def outline(self, path, points):
        path.addPolygon(QPolygonF([self.to_screen(p) for p in points]))
        path.closeSubpath()

    def draw_trace(self, g):
        if self.trace is None:
            g.setPen(QColor("#c0c4c8"))
            g.drawText(self.rect(), Qt.AlignCenter, self.empty)
            return
        if self.stock:
            g.setPen(QPen(QColor("#777"), 1))
            g.setBrush(QColor("#d9c7a3"))
            g.drawRect(self.box(0, 0, *self.stock))
        # The paths are kept as a picture, since a big job is too slow to redraw at every move of the mouse.
        ratio = self.devicePixelRatioF()
        now = (self.size(), ratio, self.zoom, self.pan.toTuple(), frozenset(self.off))
        if self.painted is None or self.painted[0] != now:
            picture = QPixmap(self.size() * ratio)
            picture.setDevicePixelRatio(ratio)
            picture.fill(Qt.transparent)
            with QPainter(picture) as p:
                p.setRenderHint(QPainter.Antialiasing)
                coloured = self.probing and self.map
                if coloured:
                    self.draw_map(p)
                self.draw_paths(p, self.off, QPen(QColor("#8b8576"), 1, Qt.DashLine))
                if not coloured or self.map_everywhere:            # red wouldn't show up on the colours
                    line = "#000" if coloured and not self.map_grey else "#d01818"
                    self.draw_paths(p, self.shapes.keys() - self.off, QPen(QColor(line), 1.6))
            self.painted = (now, picture)
        g.drawPixmap(0, 0, self.painted[1])
        self.draw_paths(g, self.hot, QPen(QColor("#1070ff"), 4))
        if self.boxing():
            colour = QColor("#1070ff" if self.whole_only() else "#109040")
            g.setPen(QPen(colour, 1.5, Qt.SolidLine if self.whole_only() else Qt.DashLine))
            colour.setAlpha(35)
            g.setBrush(colour)
            g.drawRect(QRectF(self.box_from, self.box_to).normalized())
        g.setPen(QPen(QColor("#2060d0"), 2))
        o = self.to_screen((0, 0))
        g.drawLine(o + QPointF(-8, 0), o + QPointF(8, 0))
        g.drawLine(o + QPointF(0, -8), o + QPointF(0, 8))
        if self.probing:
            self.draw_spots(g)

    def draw_paths(self, g, which, pen):
        k, o = self.scale(), self.to_screen((0, 0))
        pen.setCosmetic(True)
        g.save()
        g.setTransform(QTransform(k, 0, 0, -k, o.x(), o.y()), True)
        g.setPen(pen)
        g.setBrush(Qt.NoBrush)
        for i in which:
            if isinstance(self.shapes[i], QPointF):
                g.drawEllipse(self.shapes[i], 4 / k, 4 / k)
            else:
                g.drawPolyline(self.shapes[i])
        g.restore()

    def draw_board(self, g):
        s, bed, k = self.settings, self.bed, self.scale()
        at = lambda p: np.subtract(p, s.offset)
        g.setPen(Qt.NoPen)
        g.setBrush(QColor("#5b4a38"))
        g.drawRect(self.box(*at(bed.low), *at(bed.high)))
        g.setBrush(QColor("#d9c7a3"))
        g.drawPolygon(QPolygonF([self.to_screen(p) for p in layout.board_outline(bed, s)]))
        if bed.brackets_fit(s.offset):
            w, arm = bed.BRACKET_WIDTH, bed.BRACKET_LENGTH - bed.BRACKET_WIDTH
            on_bed = lambda x, y: at(np.add((x, y), bed.corner))
            g.setBrush(QColor("#8d949c"))
            g.drawRect(self.box(*on_bed(-w, -w), *on_bed(0, arm)))
            g.drawRect(self.box(*on_bed(-w, -w), *on_bed(arm, 0)))

        spots = layout.hold_spots(bed, s)
        for i, hole in enumerate(bed.screws):
            usable = i in spots
            g.setBrush(Qt.NoBrush)
            g.setPen(QPen(QColor("#3a6fb5" if usable else "#9a8f80"), 1.2))
            self.circle(g, at(hole), 2.75)
            if i in s.must:
                g.setPen(QPen(QColor("#1f9d3f"), 2.5))
                self.circle(g, at(hole), s.head / 2 + 1)
            elif i in s.never:
                g.setPen(QPen(QColor("#c02020"), 2))
                for d in ((4, 4), (4, -4)):
                    g.drawLine(self.to_screen(at(hole) - d), self.to_screen(at(hole) + d))
        g.setPen(QPen(QColor("#a030c0"), 1.5))
        g.setBrush(QColor(160, 48, 192, 60))
        self.circle(g, at(bed.setter[:2]), bed.setter[2])
        g.setPen(QPen(QColor("#e08020"), 1.2, Qt.DashLine))
        g.setBrush(Qt.NoBrush)
        g.drawRect(self.box(*at(bed.travel[0]), *at(bed.travel[1])))

        result = self.layout
        if not result:
            return
        for p in result.placed:
            m = p.matrix
            path = QPainterPath()
            self.outline(path, p.outline)
            for c in p.job.part.inner:
                self.outline(path, shapes.apply(m, c.points))
            colour = QColor(mks.COLOURS[p.job.source % len(mks.COLOURS)])
            g.setPen(QPen(colour.darker(150), 1.4))
            colour.setAlpha(150)
            g.setBrush(colour)
            g.drawPath(path)
            g.setBrush(Qt.NoBrush)
            for c in p.job.part.lines:
                g.drawPolyline(QPolygonF([self.to_screen(q) for q in shapes.apply(m, c.points)]))
            g.setPen(QPen(QColor("#108030"), max(4, 0.45 * s.tool * k), Qt.SolidLine, Qt.FlatCap))
            for x, y, a, b in p.tabs:
                d = np.subtract(b, a) / max(math.dist(a, b), 1e-9) * p.job.tabs[1] / 2
                g.drawLine(self.to_screen(np.subtract((x, y), d)), self.to_screen(np.add((x, y), d)))
        for bolt, press in result.hold_spots.values():
            if s.clamps:
                g.setPen(QPen(QColor(60, 60, 60, 220), max(3, s.head * k), Qt.SolidLine, Qt.RoundCap))
                g.drawLine(self.to_screen(bolt), self.to_screen(press))
            g.setPen(QPen(QColor("#222"), 1.5))
            g.setBrush(QColor("#c9ced4"))
            self.circle(g, bolt, 5 if s.clamps else s.head / 2)
            g.setBrush(QColor("#222"))
            self.circle(g, bolt, 2)


def number(low, high, value, suffix=" mm", step=1.0, places=2):
    box = QDoubleSpinBox()
    box.setDecimals(places)
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    box.setValue(value)
    return box


def whole(low, high, value, suffix=""):
    box = QSpinBox()
    box.setRange(low, high)
    box.setSuffix(suffix)
    box.setValue(value)
    return box


def pair(a, text, b):
    row = QHBoxLayout()
    row.addWidget(a, 1)
    row.addWidget(QLabel(text))
    row.addWidget(b, 1)
    return row


class MachineDialog(QDialog):
    """Asks for the numbers that can differ from one machine to another."""

    def __init__(self, parent, offset, travel):
        super().__init__(parent)
        self.setWindowTitle(f"Machine - {os.path.basename(PROGRAM)}")
        form = QFormLayout(self)
        self.boxes = [number(-500, 500, v) for v in (*offset, *travel[0], *travel[1])]
        note = QLabel("The offset moves the bed plate, its holes and the L-brackets in the picture. Leave it at 0 if the "
                      "centre of the bottom left dowel hole is at 5, 5 from your anchor. The soft limits are how far the "
                      "centre of the cutter can go, measured from the anchor.")
        note.setWordWrap(True)
        form.addRow(note)
        for i, name in enumerate(("Origin offset, X, Y", "Soft limit, lower left", "Soft limit, upper right")):
            form.addRow(name, pair(self.boxes[2 * i], ",", self.boxes[2 * i + 1]))
        self.problem = QLabel()
        form.addRow(self.problem)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.defaults)
        form.addRow(self.buttons)
        for box in self.boxes:
            box.valueChanged.connect(self.check)
        self.check()

    def values(self):
        v = [b.value() for b in self.boxes]
        return (v[0], v[1]), ((v[2], v[3]), (v[4], v[5]))

    def defaults(self):
        low, high = shapes.Z1_BED.travel
        for box, value in zip(self.boxes, (0, 0, *low, *high)):
            box.setValue(value)

    def check(self):
        _, (low, high) = self.values()
        good = low[0] < high[0] and low[1] < high[1]
        self.problem.setText("" if good else "⚠ The lower left limit has to be less than the upper right one.")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(good)


class Measuring(QThread):
    """Measures the points on the machine, so the window doesn't freeze meanwhile."""
    said = Signal(str, bool)
    done = Signal(object, str)          # (heights, drift) or None, what went wrong

    def __init__(self, parent, spots, wait_each, lift):
        super().__init__(parent)
        self.settings, self.machine, self.stopping = (spots, wait_each, lift), None, False

    def stop(self):
        self.stopping = True
        if self.machine:
            self.machine.stopping = True

    def go_on(self):
        self.machine.answered = True

    def run(self):
        result, trouble = None, ""
        try:
            self.said.emit("Looking for the Z1…", False)
            address = z1.find()
            if not address:
                raise z1.Missed("couldn't find the Z1. Check that it's on, and on the same WiFi as this computer")
            self.machine = z1.Z1(address, say=self.said.emit)
            self.machine.stopping |= self.stopping
            result = self.machine.measure(*self.settings)
        except z1.Stopped:
            trouble = "you pressed Stop. Nothing has moved"
        except z1.Trouble as e:
            trouble = str(e)
        except OSError as e:
            trouble = (f"the connection to the Z1 failed ({e}). If it was moving, it finishes that move and stays there. "
                       "Look at it, and raise the head from Studio before moving sideways: the probe may be touching the "
                       "workpiece") if self.machine else f"couldn't connect to the Z1 ({e})"
        except Exception as e:             # shown to the user, rather than a window that never ends
            trouble = f"{type(e).__name__}: {e}. Look at the Z1 before doing anything else"
            if self.machine:
                try:
                    self.machine.halt()
                except OSError:
                    pass
        if self.machine:
            self.machine.close()
        self.done.emit(result, trouble)


class MeasureDialog(QDialog):
    """Says what will happen, then follows the measuring. `result_` is (heights, drift) once it has worked."""

    def __init__(self, parent, spots, wait_each, lift):
        super().__init__(parent)
        self.setWindowTitle(f"Measure - {os.path.basename(PROGRAM)}")
        self.setMinimumWidth(480)
        self.result_ = None
        each = 25 if wait_each or lift is None else 8 + lift / 8
        between = "to full height" if wait_each or lift is None else f"{lift} mm"
        self.text = QLabel(
            f"This moves the Z1. It stops for you to put the probe in, then probes {len(spots)} points and the first one "
            f"again, going up {between} in between. That takes about {max(1, round((60 + each * (len(spots) + 1)) / 60))} "
            "minutes, plus the time it waits for you. At the end it sets the job's Z zero at point 1.\n\n"
            "• The job's X and Y zero have to be set already.\n"
            "• Stay at the machine, with your hand near its stop button.\n"
            "• Don't use Studio's or the phone's controls until it has finished.")
        self.text.setWordWrap(True)
        self.go_button, self.stop_button = QPushButton("Start"), QPushButton("Cancel")
        self.go_button.clicked.connect(self.go)
        self.stop_button.clicked.connect(self.reject)
        for button in (self.go_button, self.stop_button):
            button.setAutoDefault(False)     # so a stray Enter doesn't start anything
            button.setMinimumHeight(40)
        column, row = QVBoxLayout(self), QHBoxLayout()
        column.addWidget(self.text, 1)
        row.addWidget(self.go_button)
        row.addWidget(self.stop_button)
        column.addLayout(row)
        self.worker = Measuring(self, spots, wait_each, lift)
        self.worker.said.connect(self.show_step)
        self.worker.done.connect(self.finish)

    def go(self):
        self.go_button.setEnabled(False)
        if self.worker.isRunning():
            self.worker.go_on()
        else:
            self.go_button.setText("Continue")
            self.stop_button.setText("STOP")
            self.worker.start()

    def show_step(self, text, asking):
        self.text.setText(text + ("\n\nThen press the main button on the Z1, or Continue here." if asking else ""))
        self.go_button.setEnabled(asking)

    def reject(self):                        # Stop, Esc and the window's X all come here
        if self.worker.isRunning():
            self.text.setText("Stopping…")
            self.go_button.setEnabled(False)
            self.worker.stop()
        else:
            super().reject()

    def finish(self, result, trouble):
        self.worker.wait()
        if result:
            self.result_ = result
            self.accept()
            return
        self.text.setText(f"⚠ Not measured: {trouble}.")
        self.go_button.hide()
        self.stop_button.setText("Close")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Board maker - {os.path.basename(PROGRAM)}")
        self.setAcceptDrops(True)
        self.machine, self.machine_problem = ((0, 0), shapes.Z1_BED.travel), ""
        try:
            self.machine = shapes.read_machine(MACHINE_FILE)
        except (shapes.ShapeError, OSError) as e:
            self.machine_problem = f"{os.path.basename(MACHINE_FILE)}: {e}. Using the usual numbers instead."
        self.bed = shapes.Z1_BED.adjusted(*self.machine)
        self.parts = []                  # one per table row: {"path", "parts"}
        self.template = None             # the .mks that material and cut settings come from
        self.job = None                  # (name, header, items) being laser traced
        self.must, self.never = set(), set()
        self.search, self.layout, self.stale = None, None, False
        self.tab_defaults = (6, 5.0, 1.4)
        self.folder = os.path.expanduser("~/Documents")
        self.loading = True

        self.view = View(self.bed)
        self.view.hole_clicked.connect(self.cycle_hole)
        self.view.picked.connect(self.report_job)
        self.view.spots_changed.connect(self.report_probe)
        self.traced_job = None           # the job the view's laser paths came from
        self.job_file = None             # where the opened job is, if it's an .nc
        self.probed = None               # when the heights were measured, how much point 1 moved, and if zero's still there
        self.lines = None                # the opened job cut up into lines, if it's an .nc
        self.page, self.kept = BOARD, {}      # the tab being shown, and what was left out on the others: {tab: (job, off)}
        self.actions = self.board_actions()
        self.pages = QTabWidget()
        self.pages.addTab(self.board_page(), "Board layout")
        self.pages.addTab(self.trace_page(), "Laser trace")
        self.pages.addTab(self.lines_page(), "Cut lines")
        self.pages.addTab(self.probe_page(), "Probe")
        self.pages.currentChanged.connect(self.page_changed)
        open_button = QPushButton("Open project or job (.mks, .nc)…")
        open_button.clicked.connect(self.ask_open)
        self.opened = QLabel("Or drag files onto this window. An .mks supplies the material, cutter and cut settings.")
        self.opened.setWordWrap(True)
        side = QWidget()
        column = QVBoxLayout(side)
        column.addWidget(open_button)
        column.addWidget(self.opened)
        column.addWidget(self.pages, 1)
        split = QSplitter()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        scroll.setMinimumWidth(side.minimumSizeHint().width() + 20)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.view, 1)
        column.addWidget(self.actions)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([470, 800])
        self.setCentralWidget(split)
        self.resize(1270, 860)
        self.load_settings()
        self.loading = False
        self.changed()

    # ------------------------------------------------------------ building the pages

    def board_page(self):
        page = QWidget()
        column = QVBoxLayout(page)

        self.width_box, self.height_box = number(10, 400, 200), number(10, 400, 200)
        self.x_box, self.y_box = number(-15, 200, 0), number(-15, 200, 0)
        group = QGroupBox("Workpiece")
        form = QFormLayout(group)
        form.addRow("Size, X by Y", pair(self.width_box, "by", self.height_box))
        form.addRow("Corner, from the anchor", pair(self.x_box, ",", self.y_box))
        self.notch_box = number(0, 100, 25.4)
        self.notch_box.setToolTip("Size of the square cut out of the back-right corner. Only counts when the "
                                  "workpiece would cover the tool setter. 0 = no cut-out.")
        form.addRow("Tool setter cut-out", self.notch_box)
        button = QPushButton("Machine…")
        button.setToolTip("The origin offset and soft limits, if your machine's aren't the usual ones")
        button.clicked.connect(self.ask_machine)
        form.addRow(button)
        column.addWidget(group)

        group = QGroupBox("Parts")
        box = QVBoxLayout(group)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeToContents)
        head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setMinimumHeight(170)
        box.addWidget(self.table)
        row = QHBoxLayout()
        for text, action in (("Add SVG files…", self.ask_parts), ("Remove", self.remove_parts)):
            button = QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
        box.addLayout(row)
        column.addWidget(group, 1)

        group = QGroupBox("Spacing")
        form = QFormLayout(group)
        self.tool_box, self.web_box = number(0.1, 20, 3.175, places=3, step=0.1), number(0, 50, 3, step=0.5)
        self.edge_box = number(0, 50, 3, step=0.5)
        self.angle_box = QComboBox()
        self.angle_box.addItems(ANGLES)
        self.web_box.setToolTip("Width of the strip left standing between two parts after the cutter has gone round "
                                "both. The tabs hold on to it.")
        self.edge_box.setToolTip("Width left standing between a cut and the edge of the workpiece.")
        form.addRow("Cutter diameter", self.tool_box)
        form.addRow("Material left between cuts", self.web_box)
        form.addRow("Material left at the edges", self.edge_box)
        form.addRow("Turning parts", self.angle_box)
        column.addWidget(group)

        group = QGroupBox("Holding it down")
        form = QFormLayout(group)
        self.hold_box = QComboBox()
        self.hold_box.addItems(["Screws through the workpiece", "Clamps at the edges"])
        self.count_box = whole(0, 36, 4)
        self.head_box, self.reach_box = number(3, 40, 10, step=0.5), number(1, 40, 8)
        self.reach_label = QLabel("Clamp reaches in")
        form.addRow("With", self.hold_box)
        form.addRow("How many", self.count_box)
        form.addRow("Screw head or clamp width", self.head_box)
        form.addRow(self.reach_label, self.reach_box)
        note = QLabel("Click a hole in the picture: green = must use, red = don't use, again = automatic.")
        note.setWordWrap(True)
        form.addRow(note)
        column.addWidget(group)

        for box in (self.width_box, self.height_box, self.x_box, self.y_box, self.notch_box, self.tool_box, self.web_box,
                    self.edge_box, self.count_box, self.head_box, self.reach_box):
            box.valueChanged.connect(self.changed)
        self.angle_box.currentIndexChanged.connect(self.changed)
        self.hold_box.currentIndexChanged.connect(self.changed)
        return page

    def board_actions(self):
        """What's under the picture: arranging, how it went, and saving."""
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box = QWidget()
        column = QVBoxLayout(box)
        row = QHBoxLayout()
        self.arrange_button = QPushButton("Arrange")
        self.arrange_button.clicked.connect(self.arrange)
        self.seconds_box = whole(2, 600, 15, " s")
        self.seconds_box.setToolTip("Longer can find a tighter arrangement")
        row.addWidget(self.arrange_button, 1)
        row.addWidget(QLabel("search for"))
        row.addWidget(self.seconds_box)
        column.addLayout(row)
        column.addWidget(self.status)

        self.outline_check = QCheckBox("Workpiece outline")
        self.holes_check = QCheckBox("Screw holes")
        self.marks_check = QCheckBox("Tab marks")
        row = QHBoxLayout()
        row.addWidget(QLabel("SVG includes"))
        for check in (self.outline_check, self.holes_check, self.marks_check):
            check.setChecked(check is not self.marks_check)
            row.addWidget(check)
        column.addLayout(row)
        row = QHBoxLayout()
        self.svg_button, self.mks_button = QPushButton("Save SVG…"), QPushButton("Save Makera project (.mks)…")
        self.svg_button.clicked.connect(self.save_svg)
        self.mks_button.clicked.connect(self.save_mks)
        row.addWidget(self.svg_button)
        row.addWidget(self.mks_button)
        column.addLayout(row)
        return box

    def trace_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        note = QLabel("Makes a job that follows the cutter's path with the probe's laser, staying at the top of the "
                      "Z travel, so you can see where it will cut.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.wait_check = QCheckBox("Wait for the main button before starting")
        self.pause_check = QCheckBox("Pause 3 seconds at the start of each path")
        self.passes_check = QCheckBox("Trace every depth pass, not just once")
        self.rapids_check = QCheckBox("Leave the laser on between cuts")
        self.wait_check.setChecked(True)
        self.pause_check.setChecked(True)
        for check in (self.wait_check, self.pause_check, self.passes_check, self.rapids_check):
            check.toggled.connect(self.show_trace)
            column.addWidget(check)
        group = QGroupBox("Paths to trace")
        box = QVBoxLayout(group)
        note = QLabel("Red paths are traced, grey dashed ones are left out. Click a path to switch it, or drag a "
                      "rectangle over several:\n"
                      "• Drag downwards: only paths fully inside it.\n"
                      "• Drag upwards: also paths it touches.\n"
                      "If all of them are red they're left out, otherwise they all turn red.")
        note.setWordWrap(True)
        box.addWidget(note)
        row = QHBoxLayout()
        self.all_button, self.none_button = QPushButton("Trace all"), QPushButton("Trace none")
        self.all_button.clicked.connect(lambda: self.pick_all(True))
        self.none_button.clicked.connect(lambda: self.pick_all(False))
        row.addWidget(self.all_button)
        row.addWidget(self.none_button)
        box.addLayout(row)
        column.addWidget(group)
        self.trace_info = QLabel()
        self.trace_info.setWordWrap(True)
        column.addWidget(self.trace_info)
        self.trace_button = QPushButton("Save laser trace (.nc)…")
        self.trace_button.clicked.connect(self.save_trace)
        column.addWidget(self.trace_button)
        column.addStretch(1)
        self.show_trace()
        return page

    def lines_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        note = QLabel("Makes a job that cuts single lines out of another one, going back and forth along each until it's "
                      "at full depth. It keeps the job's zero, depths, tabs, feeds, cutter and spindle speed.\n\n"
                      "Click the lines to cut, or drag a rectangle over several: downwards for lines fully inside it, "
                      "upwards for ones it touches too. Red lines get cut, grey dashed ones don't.\n\n"
                      "The line is where the centre of the cutter goes, just as in the job.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.no_lines_button = QPushButton("Cut none")
        self.no_lines_button.clicked.connect(lambda: self.pick_all(False))
        column.addWidget(self.no_lines_button)
        self.lines_info = QLabel()
        self.lines_info.setWordWrap(True)
        column.addWidget(self.lines_info)
        self.lines_button = QPushButton("Save line cuts (.nc)…")
        self.lines_button.clicked.connect(self.save_lines)
        column.addWidget(self.lines_button)
        column.addStretch(1)
        return page

    def probe_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        note = QLabel("For a workpiece that isn't quite flat: measures its height at points you choose, then makes a copy of "
                      "a job that goes up and down with it.\n\n"
                      "1. Open the job (.nc) and click where to probe, away from holes and edges. Click a point again to "
                      "remove it. Put them near the corners of the cuts; the height in between is worked out from them.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.no_spots_button = QPushButton("Remove all points")
        self.no_spots_button.clicked.connect(self.clear_spots)
        column.addWidget(self.no_spots_button)
        self.spots_info = QLabel()
        self.spots_info.setWordWrap(True)
        self.spots_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        column.addWidget(self.spots_info)
        note = QLabel("2. Set the job's X and Y zero as usual, then measure. The laser shows each point before the probe goes "
                      "down.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.each_check = QCheckBox("Wait for the main button at every point, not just the first")
        self.each_check.setChecked(True)
        column.addWidget(self.each_check)
        self.lift_box = QComboBox()
        for mm in (1, 2, 5, 10, 15):
            self.lift_box.addItem(f"{mm} mm", mm)
        self.lift_box.addItem("Full height", None)
        self.lift_box.setCurrentText("Full height")
        self.lift_box.setToolTip("Waiting for the main button at every point always goes up to full height")
        self.each_check.toggled.connect(lambda on: self.lift_box.setEnabled(not on))
        self.lift_box.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(QLabel("Go up between points by"))
        row.addWidget(self.lift_box, 1)
        column.addLayout(row)
        note = QLabel("Anything in the way, such as a screw or clamp, has to be lower than that. Full height clears "
                      "everything.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.measure_button = QPushButton("Measure on the Z1 now…")
        self.measure_button.clicked.connect(self.measure)
        column.addWidget(self.measure_button)
        note = QLabel("Or do it from Makera Studio: save this job, run it, and read the heights when it has finished.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.probe_button = QPushButton()
        self.probe_button.clicked.connect(self.save_probe)
        column.addWidget(self.probe_button)
        self.heights_button = QPushButton("Read the heights from Studio's log")
        self.heights_button.clicked.connect(self.read_heights)
        column.addWidget(self.heights_button)
        self.heights_info = QLabel()
        self.heights_info.setWordWrap(True)
        column.addWidget(self.heights_info)
        self.legend = Legend()
        column.addWidget(self.legend)
        self.map_check = QCheckBox("Color the whole workpiece, not just along the cuts")
        self.map_check.setChecked(True)
        self.grey_check = QCheckBox("Black to white instead of colors")
        for check in (self.map_check, self.grey_check):
            check.toggled.connect(self.show_map)
            column.addWidget(check)
        note = QLabel("3. Save the new job and run it with Z probe and auto-levelling turned off in Studio. Don't set Z zero "
                      "again: the measuring has set it at point 1.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.follow_button = QPushButton()
        self.follow_button.clicked.connect(self.save_follow)
        column.addWidget(self.follow_button)
        self.saved = {}                      # button: (the file it saved, what that was made from)
        self.each_check.toggled.connect(self.name_buttons)
        self.lift_box.currentIndexChanged.connect(self.name_buttons)
        column.addStretch(1)
        return page

    # ------------------------------------------------------------ opening files

    def dragEnterEvent(self, e):
        if any(self.known(u.toLocalFile()) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls() if self.known(u.toLocalFile())])

    def known(self, path):
        return path.lower().endswith((".svg", ".mks", ".nc"))

    def ask_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a project or job", self.folder, "Makera files (*.mks *.nc)")
        if path:
            self.open_files([path])

    def ask_parts(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add parts", self.folder, "SVG drawings (*.svg)")
        self.open_files(paths)

    def open_files(self, paths):
        problems = []
        for path in paths:
            self.folder = os.path.dirname(path)
            name = os.path.basename(path)
            try:
                if path.lower().endswith(".svg"):
                    problems += [f"{name}: {w}" for w in self.add_part(path)]
                    self.pages.setCurrentIndex(0)
                elif path.lower().endswith(".mks"):
                    self.open_project(path)
                elif path.lower().endswith(".nc"):
                    self.open_job(path)
            except ERRORS as e:
                problems.append(f"{name}: {e}")
            except Exception as e:             # a damaged file shouldn't take the window down
                problems.append(f"{name}: can't be read ({type(e).__name__}: {e})")
        self.changed()
        if problems:
            self.tell("\n\n".join(problems))

    def open_project(self, path):
        found = mks.summary(path)
        self.use_template(path, found)
        self.loading = True
        for key, box in (("width", self.width_box), ("height", self.height_box), ("tool", self.tool_box)):
            if key in found:
                box.setValue(found[key])
        self.loading = False
        self.lines = self.job_file = None
        try:
            header, items = mks.read_job(path)
            self.job = (os.path.splitext(os.path.basename(path))[0], header, items)
        except mks.MksError as e:
            self.job = None
            self.trace_info.setText(f"{os.path.basename(path)}: {e}")
        self.show_job()

    def use_template(self, path, found):
        self.template = path
        self.tab_defaults = found.get("tabs", self.tab_defaults)
        n, w, h = self.tab_defaults
        tool = found.get("tool_name", "no 2D Contour toolpath, so it can't be used to save an .mks")
        self.opened.setText(f"Settings from {os.path.basename(path)}: {found['thickness']:g} mm thick, {tool}. "
                            f"New parts get {n} tabs, {w:g} mm wide and {h:g} mm high.")

    def open_job(self, path):
        header, items = makeprobe.read_job(path)
        self.lines = linecut.read_lines(path)[1]
        self.job_file = path
        self.job = (os.path.splitext(os.path.basename(path))[0], header, items)
        stock, tool = self.header_value("STOCK", "length", "width"), self.header_value("TOOL", "diameter")
        self.loading = True
        if stock:
            self.width_box.setValue(stock[0])
            self.height_box.setValue(stock[1])
        if tool:
            self.tool_box.setValue(tool[0])
        self.loading = False
        self.opened.setText(f"Workpiece size and cutter from {os.path.basename(path)}.")
        if self.page == BOARD:
            self.pages.setCurrentIndex(TRACE)
        self.show_job()

    def header_value(self, kind, *names):
        """Numbers from the opened job's header, such as its stock size."""
        line = next((l for l in self.job[1] if l.startswith(f";@MKR|{kind}|")), "")
        found = [re.search(rf"\|{n}=([\d.]+)", line) for n in names]
        return [float(m[1]) for m in found] if all(found) else None

    # ------------------------------------------------------------ the parts list

    def add_part(self, path, quantity=1, tabs=None):
        parts, warnings = shapes.read_parts(path)
        count, width, height = tabs or self.tab_defaults
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.parts.append({"path": path, "parts": parts})
        size = parts[0].size
        item = QTableWidgetItem(os.path.basename(path))
        item.setToolTip(f"{path}\n{size[0]:.1f} x {size[1]:.1f} mm"
                        + (f", and {len(parts) - 1} more separate pieces" if len(parts) > 1 else ""))
        self.table.setItem(row, 0, item)
        boxes = [whole(0, 500, quantity), whole(0, 50, count), number(0.5, 50, width, "", places=1),
                 number(0.1, 50, height, "", 0.1, 1)]
        for column, box in enumerate(boxes, 1):
            box.valueChanged.connect(self.changed)
            self.table.setCellWidget(row, column, box)
        if len(parts) > 1:
            warnings = warnings + [f"has {len(parts)} separate outlines, so each copy is {len(parts)} pieces that "
                                   "can go in different places"]
        return warnings

    def remove_parts(self):
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
            del self.parts[row]
        self.changed()

    def row_values(self, row):
        return [self.table.cellWidget(row, c).value() for c in range(1, len(COLUMNS))]

    def jobs(self):
        out = []
        for row, entry in enumerate(self.parts):
            quantity, *tabs = self.row_values(row)
            name = os.path.splitext(os.path.basename(entry["path"]))[0]
            out += [layout.Job(row, part, name, tuple(tabs)) for _ in range(quantity) for part in entry["parts"]]
        return out

    # ------------------------------------------------------------ arranging

    def settings(self):
        return layout.Settings(
            self.width_box.value(), self.height_box.value(), (self.x_box.value(), self.y_box.value()),
            self.tool_box.value(), self.web_box.value(), self.edge_box.value(), self.count_box.value(),
            self.head_box.value(), self.hold_box.currentIndex() == 1, self.reach_box.value(),
            tuple(ANGLES[self.angle_box.currentText()]), frozenset(self.must), frozenset(self.never),
            self.seconds_box.value(), self.notch_box.value())

    def ask_machine(self):
        dialog = MachineDialog(self, *self.machine)
        if dialog.exec() == QDialog.Accepted:
            self.set_machine(*dialog.values())

    def set_machine(self, offset, travel):
        if self.attempt(lambda: shapes.write_machine(MACHINE_FILE, offset, travel)):
            self.machine = offset, travel
            self.bed = self.view.bed = shapes.Z1_BED.adjusted(offset, travel)
            self.changed()

    def cycle_hole(self, i):
        if i in self.must:
            self.must.remove(i)
            self.never.add(i)
        elif i in self.never:
            self.never.remove(i)
        else:
            self.must.add(i)
        self.changed()

    def changed(self):
        """A setting that affects the arrangement was changed."""
        if self.loading:
            return
        if self.search:
            self.search.stopping = True
        self.stale = True
        self.view.settings, self.view.layout = self.settings(), None
        self.view.update()
        for w in (self.reach_box, self.reach_label):
            w.setEnabled(self.hold_box.currentIndex() == 1)
        self.holes_check.setEnabled(self.hold_box.currentIndex() == 0)
        self.report()

    def report(self, extra=""):
        s, result = self.view.settings, self.view.layout
        lines = [extra] if extra else []
        if result:
            total = len(result.placed) + len(result.missing)
            lines.append(f"{len(result.placed)} of {total} pieces placed, {len(result.holds)} "
                         f"{'clamps' if s.clamps else 'screws'}, no cut further than {result.reach:.0f} mm from one."
                         if result.holds else f"{len(result.placed)} of {total} pieces placed.")
            if min(result.offcut) >= 5:
                lines.append(f"Biggest strip left whole: {result.offcut[0]:.0f} x {result.offcut[1]:.0f} mm"
                             + ("." if layout.notch_corner(self.bed, s) is None else ", less the cut-out corner."))
            warnings = result.warnings
        else:
            lines.append("Add SVG files to begin." if not self.parts else "Press Arrange.")
            warnings = layout.sheet_warnings(self.bed, s)
        lines += [f"⚠ {w[0].upper() + w[1:]}." for w in warnings]
        self.status.setText("\n".join(lines))
        ready = bool(result and result.placed and not self.search and not self.stale)
        self.svg_button.setEnabled(ready)
        self.mks_button.setEnabled(ready)
        self.arrange_button.setEnabled(bool(self.parts))
        self.arrange_button.setText("Stop" if self.search and not self.search.stopping else "Arrange")

    def arrange(self):
        if self.search:
            self.search.stopping = True
            self.report("Stopping…")
            return
        jobs = self.jobs()
        if not jobs:
            self.tell("Every part's quantity is 0.")
            return
        self.stale = False
        self.view.settings, self.view.layout = self.settings(), None
        self.search = Search(self.bed, jobs, self.view.settings, self)
        self.search.better.connect(self.search_better)
        self.search.finished_with.connect(self.search_done)
        self.search.failed.connect(self.search_failed)
        self.search.start()
        self.report("Searching…")

    def search_better(self, best, tries, done):
        if self.stale or not self.search:
            return
        if best:
            self.view.layout = best
            self.view.update()
        self.report(f"Searching… {done:.0%}, {tries} arrangements tried.")

    def end_search(self):
        self.search.wait()
        self.search = None

    def search_done(self, result, tries):
        self.end_search()
        if not self.stale:
            self.view.layout = result
            self.view.update()
        self.report("" if self.stale else f"{tries} arrangements tried.")

    def search_failed(self, message):
        self.end_search()
        self.view.layout = None
        self.report()
        self.tell("The search failed.\n\n" + message)

    # ------------------------------------------------------------ saving

    def ask_save(self, title, name, kind):
        path, _ = QFileDialog.getSaveFileName(self, title, os.path.join(self.folder, name), kind)
        if path:
            self.folder = os.path.dirname(path)
        return path

    def attempt(self, action):
        try:
            action()
            return True
        except ERRORS as e:
            self.tell(f"Not saved: {e}")
            return False

    def save_svg(self):
        path = self.ask_save("Save the board", "board.svg", "SVG drawing (*.svg)")
        if path and self.attempt(lambda: self.write_svg(path)):
            self.report(f"Saved {os.path.basename(path)}. Its bottom-left corner is the anchor.")

    def write_svg(self, path):
        s = self.view.settings
        layout.write_svg(path, self.view.layout, s, np.negative(s.offset),
                         layout.board_outline(self.bed, s) if self.outline_check.isChecked() else None,
                         5.5 if self.holes_check.isChecked() else 0, self.marks_check.isChecked())

    def save_mks(self):
        if not self.template or not os.path.exists(self.template):
            self.tell("First open one of your .mks projects that has a 2D Contour toolpath.\n\nThe new project copies "
                      "its material, tools, depths and speeds. That project itself isn't changed.")
            return
        path = self.ask_save("Save a Makera Studio project", "board.mks", "Makera Studio project (*.mks)")
        if path and self.attempt(lambda: self.write_mks(path)):
            x, y = self.view.settings.offset
            where = "the anchor" if not x and not y else f"{x:g}, {y:g} from the anchor"
            text = (f"Saved {os.path.basename(path)}. Its zero is the workpiece's front-left corner, at {where}. "
                    "Open it in Makera Studio and calculate the toolpaths.")
            parts = [p.job.part for p in self.view.layout.placed]
            if any(p.lines for p in parts):
                text += "\n⚠ Open lines inside the parts were left out; only the SVG has them."
            if any(p.inner for p in parts) and not mks.summary(self.template)["pocket"]:
                text += (f"\n⚠ {os.path.basename(self.template)} has no 2D Pocket toolpath to copy, so the shapes "
                         "inside the parts are in the project but nothing cuts them yet.")
            self.report(text)

    def write_mks(self, path):
        s, result, layers = self.view.settings, self.view.layout, []
        for row, entry in enumerate(self.parts):
            placed = [p for p in result.placed if p.job.source == row]
            if not placed:
                continue
            _, _, width, height = self.row_values(row)
            layers.append({"name": os.path.basename(entry["path"]), "outer": [(p.outline, p.tabs) for p in placed],
                           "inner": [shapes.apply(p.matrix, c.points) for p in placed for c in p.job.part.inner],
                           "tab_width": width, "tab_height": height})
        if not s.clamps and result.holds and self.holes_check.isChecked():
            a = np.arange(72) * math.pi / 36
            ring = np.column_stack([np.cos(a), np.sin(a)]) * 2.75
            layers.append({"name": "Screw holes (no toolpath)", "outer": [], "cut": False,
                           "inner": [ring + bolt for bolt, _ in result.hold_spots.values()]})
        mks.write_project(path, self.template, layers, (s.width, s.height), self.picture())

    def picture(self):
        """The project's 800 x 600 thumbnail."""
        view = View(self.bed)
        view.settings, view.layout = self.view.settings, self.view.layout
        view.resize(800, 600)
        image = QImage(800, 600, QImage.Format_RGB32)
        view.render(image)
        buffer = QBuffer()
        buffer.open(QBuffer.WriteOnly)
        image.save(buffer, "PNG")
        return bytes(buffer.data())

    # ------------------------------------------------------------ laser trace

    def trace_options(self):
        # The paths were planned when they were shown, so every one that's left has to be traced as it is.
        return {"every_pass": True, "rapids": self.rapids_check.isChecked(), "wait": self.wait_check.isChecked(),
                "pause": self.pause_check.isChecked()}

    def show_job(self):
        {LINES: self.show_lines, PROBE: self.show_probe}.get(self.page, self.show_trace)()

    def report_job(self):
        if self.page != PROBE:
            self.report_lines() if self.page == LINES else self.report_trace()

    def show_trace(self):
        trace, stock = None, None
        self.view.empty = "Open a job (.nc), or a project (.mks) with calculated toolpaths"
        if self.job:
            trace = makeprobe.plan_trace(self.job[2], self.passes_check.isChecked())
            stock = self.header_value("STOCK", "length", "width")
        self.view.show_paths(trace, stock, self.job is self.traced_job)
        self.traced_job = self.job
        self.report_trace()

    def chosen(self):
        """The paths left in, with the name of each toolpath that still has any."""
        out, name = [], None
        for i, item in enumerate(self.view.trace):
            if item[0] == "name":
                name = item
            elif i not in self.view.off:
                out += [name, item] if name else [item]
                name = None
        return out

    def pick_all(self, on):
        self.view.off = set() if on else set(self.view.shapes)
        self.view.update()
        self.report_job()

    def report_trace(self):
        total = len(self.view.shapes)
        count = total - len(self.view.off)
        self.trace_button.setEnabled(count > 0)
        self.all_button.setEnabled(count < total)
        self.none_button.setEnabled(count > 0)
        if not self.job:
            return
        text = f"{self.job[0]}: {count} of {total} paths."
        if count:
            _, length, seconds, b = makeprobe.build_trace(self.chosen(), **self.trace_options())
            text += (f" X {b[0]:.1f} to {b[2]:.1f}, Y {b[1]:.1f} to {b[3]:.1f} mm. {length / 1000:.1f} m, "
                     f"about {max(1, round(seconds / 60))} min.")
        self.trace_info.setText(text)

    def save_trace(self):
        name, header, _ = self.job
        path = self.ask_save("Save the laser trace", name + "_LASER.nc", "Z1 job (*.nc)")
        if path and self.attempt(lambda: makeprobe.write_trace(path, header, self.chosen(), **self.trace_options())):
            self.trace_info.setText(f"Saved {os.path.basename(path)}.")

    # ------------------------------------------------------------ cutting single lines

    def show_lines(self):
        self.traced_job = None
        paths = [("path", [p[:2] for p in line.passes[0]]) for line in self.lines] if self.lines else None
        self.view.empty = "Open a job (.nc)"
        self.view.show_paths(paths, self.header_value("STOCK", "length", "width") if paths else None, False)
        self.view.off = set(self.view.shapes)
        self.report_lines()

    def chosen_lines(self):
        return [line for i, line in enumerate(self.lines or []) if i not in self.view.off]

    def report_lines(self):
        lines = self.chosen_lines()
        self.lines_button.setEnabled(bool(lines))
        self.no_lines_button.setEnabled(bool(lines))
        if not self.lines:
            self.lines_info.setText("This needs the .nc; an .mks doesn't say how fast to cut." if self.job else "")
            return
        text = f"{self.job[0]}: {len(lines)} of {len(self.lines)} lines."
        if lines:
            try:
                _, length, seconds = linecut.build(lines)
            except makeprobe.JobError as e:
                self.lines_button.setEnabled(False)
                self.lines_info.setText(f"{text} ⚠ {str(e)[0].upper() + str(e)[1:]}.")
                return
            one = lines[0].passes
            deep = -min(p[2] for line in lines for points in line.passes for p in points)
            size = sum(math.dist(a[:2], b[:2]) for a, b in zip(one[0], one[0][1:]))
            text += f" {size:.1f} mm long, {len(one)} passes." if len(lines) == 1 else ""
            text += (f" Down to {deep:.2f} mm, at most {max(line.step for line in lines):.2f} mm at a time. "
                     f"{length / 1000:.1f} m of cutting, about {max(1, round(seconds / 60))} min.")
            tools = {line.toolpath.name for line in lines}
            text += f"\nFrom {', '.join(sorted(tools))}."
        self.lines_info.setText(text)

    def save_lines(self):
        name, header, _ = self.job
        path = self.ask_save("Save the line cuts", name + "_LINES.nc", "Z1 job (*.nc)")
        if path and self.attempt(lambda: linecut.write(path, header, self.chosen_lines())):
            self.lines_info.setText(f"Saved {os.path.basename(path)}. Open it here to check it or make a laser trace of it.")

    # ------------------------------------------------------------ probing the surface

    def show_probe(self):
        self.traced_job = None
        self.view.empty = "Open a job (.nc)"
        paths = makeprobe.plan_trace(self.job[2]) if self.job else None
        self.view.show_paths(paths, self.header_value("STOCK", "length", "width") if paths else None, False)
        self.report_probe()

    def clear_spots(self):
        self.view.spots, self.view.heights = [], None
        self.view.update()
        self.report_probe()

    def made_from(self, button):
        spots = [tuple(p) for p in self.view.spots]
        if button is self.probe_button:
            return spots, self.each_check.isChecked(), self.lift_box.currentData()
        return spots, self.job_file, None if self.view.heights is None else list(self.view.heights)

    def name_buttons(self):
        """Shows which file each button saved, until something changes that would make it a different one."""
        for button, name, plain in ((self.probe_button, "Probe job", "Save probe job (.nc)…"),
                                    (self.follow_button, "Job", "Save job that follows the surface (.nc)…")):
            path, made_from = self.saved.get(button, (None, None))
            if path and made_from == self.made_from(button):
                file = os.path.basename(path).replace("&", "&&")       # one & would underline the next letter
                button.setText(f"✔ {name} saved to disk:\n{file}")
                button.setToolTip(f"{path}\nClick to save it again")
            else:
                button.setText(plain)
                button.setToolTip("")

    def show_map(self):
        self.legend.grey = self.grey_check.isChecked()
        self.legend.range = self.view.show_map(self.legend.grey, self.map_check.isChecked())
        for widget in (self.legend, self.map_check, self.grey_check):
            widget.setVisible(self.legend.range is not None)
        self.legend.update()

    def report_probe(self):
        self.name_buttons()
        self.show_map()
        spots, stock = self.view.spots, self.view.stock
        self.no_spots_button.setEnabled(bool(spots))
        for button in (self.measure_button, self.probe_button, self.heights_button):
            button.setEnabled(len(spots) > 2)
        text = "   ".join(f"{i}: {x:g}, {y:g}" for i, (x, y) in enumerate(spots, 1))
        text = f"X, Y from the job's zero: {text}" if spots else "No points yet."
        if 0 < len(spots) < 3:
            text += "\nPick at least 3."
        outside = [str(i) for i, p in enumerate(spots, 1) if stock and not all(0 <= a <= b for a, b in zip(p, stock))]
        if outside:
            text += f"\n⚠ Outside the workpiece: {', '.join(outside)}."
        cuts = [p for kind, v in self.job[2] if kind in ("path", "hole") for p in (v if kind == "path" else [v])] if self.job else []
        close = surface.too_close(spots, cuts) if len(spots) > 2 and cuts else None
        if close:
            text += (f"\n⚠ Too close together: one way they only cover {close[0]:.0f} mm, but the cuts cover {close[1]:.0f} mm. "
                     "Put some near the corners of the cuts, or a tilt that way won't be measured properly.")
        self.spots_info.setText(text)
        self.follow_button.setEnabled(False)
        if self.view.heights is None:
            self.heights_info.setText("")
            return
        self.follow_button.setEnabled(bool(self.job_file))
        when, drift, last = self.probed
        heights, warnings = self.view.heights, []
        text = f"Measured {when}. The points are {heights.max() - heights.min():.2f} mm from lowest to highest; "
        text += "the picture shows how far each is above or below point 1."
        if abs(drift) > 0.05:
            warnings.append(f"Point 1 was {drift:+.2f} mm different when it was probed again at the end, so something moved. "
                            "Check that the workpiece is held down firmly and run it again")
        if not last:
            warnings.append("Something else has been probed since then, so Z zero has probably moved. Run the probe job again")
        if not self.job_file:
            warnings.append("This needs the .nc, not an .mks")
        self.heights_info.setText("\n".join([text] + [f"⚠ {w}." for w in warnings]))

    def save_probe(self):
        path = self.ask_save("Save the probe job", "probe points.nc", "Z1 job (*.nc)")
        if path and self.attempt(lambda: surface.write_probe(path, self.view.spots, self.each_check.isChecked(),
                                                                         self.job[1] if self.job else (),
                                                                         self.lift_box.currentData())):
            self.saved[self.probe_button] = path, self.made_from(self.probe_button)
            self.view.heights = None         # they'd be from before
            self.view.update()
            self.report_probe()

    def measure(self):
        dialog = MeasureDialog(self, list(self.view.spots), self.each_check.isChecked(), self.lift_box.currentData())
        dialog.exec()
        if dialog.result_:
            heights, drift = dialog.result_
            self.view.heights, self.probed = np.array(heights), (time.strftime("%Y-%m-%d %H:%M"), drift, True)
        elif dialog.worker.machine:
            self.view.heights = None         # it may have got as far as moving Z zero
        self.view.update()
        self.report_probe()

    def read_heights(self):
        self.view.heights = None
        try:
            when, self.view.heights, drift, last = surface.read_heights(self.view.spots)
            self.probed = when, drift, last
        except ERRORS as e:
            self.tell(f"{e}.")
        self.view.update()
        self.report_probe()

    def save_follow(self):
        shape = surface.Surface(self.view.spots, self.view.heights)
        try:
            lines, cuts = surface.follow(self.job_file, shape)
        except ERRORS as e:
            self.tell(f"Not saved: {e}.")
            return
        path = self.ask_save("Save the job that follows the surface", self.job[0] + "_SURFACE.nc", "Z1 job (*.nc)")
        if not path or not self.attempt(lambda: surface.write(path, lines)):
            return
        self.saved[self.follow_button] = path, self.made_from(self.follow_button)
        self.name_buttons()
        up = shape(cuts)
        text = (f"Saved {os.path.basename(path)}. Along the cuts the surface goes from {up.min():+.2f} to {up.max():+.2f} mm. "
                "Cuts right through the workpiece go up and down with it too, so check they still go deep enough, and not "
                "too deep into the bed.")
        if shape.line is not None:
            text += ("\n⚠ The points are nearly in a line, so the surface is taken as level across it. If it might tilt that "
                     "way, probe some points to the sides too.")
        spots, cuts = np.array(self.view.spots), np.array(cuts)
        beyond = max((spots.min(0) - cuts.min(0)).max(), (cuts.max(0) - spots.max(0)).max())
        if beyond > 20:
            text += (f"\n⚠ Some cuts are up to {beyond:.0f} mm outside the points you probed, where the height is only a guess. "
                     "Probing nearer to them would be better.")
        self.heights_info.setText(text)

    def page_changed(self, i):
        if self.page != BOARD:
            self.kept[self.page] = self.job, self.view.off
        self.page = i
        self.view.tracing = i != BOARD
        self.view.probing = i == PROBE
        self.actions.setVisible(i == BOARD)
        if i != BOARD:
            self.show_job()
            job, off = self.kept.get(i, (None, None))
            if job and job is self.job:
                self.view.off = off
                self.report_job()
        self.view.reset()

    # ------------------------------------------------------------ remembering things

    def tell(self, text):
        QMessageBox.information(self, self.windowTitle(), text)

    def saved_boxes(self):
        return {"width": self.width_box, "height": self.height_box, "x": self.x_box, "y": self.y_box,
                "notch": self.notch_box,
                "tool": self.tool_box, "web": self.web_box, "edge": self.edge_box, "holds": self.count_box,
                "head": self.head_box, "reach": self.reach_box, "seconds": self.seconds_box}

    def saved_lists(self):
        return {"angles": self.angle_box, "hold with": self.hold_box, "probe lift": self.lift_box}

    def saved_checks(self):
        return {"svg outline": self.outline_check, "svg holes": self.holes_check, "svg tabs": self.marks_check,
                "trace wait": self.wait_check, "trace pause": self.pause_check,
                "trace passes": self.passes_check, "trace rapids": self.rapids_check,
                "probe wait": self.each_check, "probe map everywhere": self.map_check, "probe map grey": self.grey_check}

    def load_settings(self):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        for key, box in self.saved_boxes().items():
            if key in data:
                box.setValue(data[key])
        for key, box in self.saved_lists().items():
            box.setCurrentText(data.get(key, box.currentText()))
        for key, box in self.saved_checks().items():
            box.setChecked(data.get(key, box.isChecked()))
        self.folder = data.get("folder", self.folder)
        self.view.spots = [tuple(p) for p in data.get("probe points", [])]
        self.must, self.never = set(data.get("must", [])), set(data.get("never", []))
        try:
            if data.get("template"):
                self.use_template(data["template"], mks.summary(data["template"]))
        except ERRORS:
            pass                              # moved or deleted since; saving an .mks asks for one again
        for part in data.get("parts", []):
            try:
                self.add_part(part["path"], part["quantity"], part["tabs"])
            except ERRORS:
                pass

    def save_settings(self):
        data = {k: b.value() for k, b in self.saved_boxes().items()}
        data |= {k: b.currentText() for k, b in self.saved_lists().items()}
        data |= {k: b.isChecked() for k, b in self.saved_checks().items()}
        rows = [(entry["path"], *self.row_values(row)) for row, entry in enumerate(self.parts)]
        data |= {"probe points": self.view.spots}
        data |= {"folder": self.folder, "must": sorted(self.must), "never": sorted(self.never),
                 "template": self.template, "parts": [{"path": p, "quantity": q, "tabs": t} for p, q, *t in rows]}
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)

    def closeEvent(self, e):
        if self.search:
            self.search.stopping = True
            self.search.wait()
        try:
            self.save_settings()
        except OSError:
            pass
        e.accept()


def main():
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    files = [os.path.abspath(a) for a in sys.argv[1:] if window.known(a)]
    if window.machine_problem:
        window.tell(window.machine_problem)
    if files:
        window.open_files(files)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
