"""Arranges parts on a workpiece, leaving room for the cutter, the tabs and the hold-downs.

Positions are worked out on a grid of small cells: a part's mask is slid over the occupied cells (by FFT, so
every position is tried at once) and the best free position wins. Many orders and hole choices are tried until
the time is up, and the best arrangement is kept.

Coordinates here are measured from the workpiece's front-left corner, in mm.
"""
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy import fft, ndimage

from shapes import apply, distance, inside, turn

CELL = 0.5              # mm
FINE = 2                # sub-cells per cell when drawing a part's mask
SETTER_MARGIN = 3.0     # mm to stay clear of the tool setter's hole
HEAD_MARGIN = 0.5       # mm between the cutter and a screw head or clamp


@dataclass
class Settings:
    width: float = 200.0
    height: float = 200.0
    offset: tuple = (0.0, 0.0)      # workpiece corner, from the anchor
    tool: float = 3.175
    web: float = 3.0                # material left standing between cuts
    edge: float = 3.0               # and along the workpiece's edge
    holds: int = 4
    head: float = 10.0              # screw head (or washer, or clamp) width
    clamps: bool = False            # hold with clamps on the edge instead of screws through the workpiece
    reach: float = 8.0              # how far a clamp reaches over the workpiece
    angles: tuple = (0, 90, 180, 270)
    must: frozenset = frozenset()   # indexes of bed.screws
    never: frozenset = frozenset()
    seconds: float = 10.0
    notch: float = 25.4             # square cut from the back-right corner of a workpiece that covers the tool setter


@dataclass
class Job:
    """One copy of a part that needs placing."""
    source: int                     # which row of the parts list
    part: object
    name: str = ""
    tabs: tuple = (0, 5.0, 1.4)     # how many, width, height


@dataclass
class Placed:
    job: Job
    matrix: np.ndarray
    outline: np.ndarray = None
    tabs: list = field(default_factory=list)      # [(x, y, segment start, segment end)]


@dataclass
class Layout:
    placed: list
    missing: list
    holds: list                     # indexes of bed.screws in use
    hold_spots: dict                # index -> ((x, y) of the bolt, (x, y) where it presses)
    offcut: tuple                   # (width, height) of the biggest full-width or full-height leftover strip
    used: tuple                     # extent of the parts
    reach: float                    # furthest any cut is from a hold-down
    cost: float = 0
    warnings: list = field(default_factory=list)


def covers_setter(bed, s):
    (x, y), (sx, sy, r) = s.offset, bed.setter
    return x < sx + r and x + s.width > sx - r and y < sy + r and y + s.height > sy - r


def notch_corner(bed, s):
    """The inner corner of the square cut out for the tool setter, or None if this workpiece has none."""
    if s.notch <= 0 or not covers_setter(bed, s):
        return None
    return np.maximum([s.width - s.notch, s.height - s.notch], 0)


def notch_gap(points, corner):
    """Distance from points to the cut-out."""
    return np.hypot(*np.moveaxis(np.maximum(corner - points, 0), -1, 0))


def board_outline(bed, s):
    w, h = s.width, s.height
    corner = notch_corner(bed, s)
    if corner is None:
        return np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
    x, y = corner
    return np.array([(0, 0), (w, 0), (w, y), (x, y), (x, h), (0, h)], float)


def hold_spots(bed, s):
    """Bed holes that could hold this workpiece: {index: (bolt, pressing point)}."""
    out = {}
    size = np.array([s.width, s.height])
    notch = notch_corner(bed, s)
    brackets = bed.brackets_fit(s.offset)
    for i, hole in enumerate(bed.screws):
        if i in s.never or (brackets and bed.under_bracket(*hole)):
            continue
        p = np.subtract(hole, s.offset)
        edge = np.minimum(p, size - p).min()
        if not s.clamps:
            if edge >= s.head / 2 and (notch is None or notch_gap(p, notch) >= s.head / 2):
                out[i] = (tuple(p), tuple(p))
        elif edge < 0:
            near = np.clip(p, 0, size)
            gap = math.dist(p, near)
            corner = (near[0] in (0, s.width)) and (near[1] in (0, s.height))
            if 3 <= gap <= 30 and not corner and (notch is None or notch_gap(near, notch) >= s.head / 2):
                out[i] = (tuple(p), tuple(near + (near - p) / gap * s.reach))
    return out


def draw_solid(img, points):
    """Fill a closed polygon, its edge included, in a grid of True and False. Points are in grid squares."""
    h, w = img.shape
    a, b = points, np.roll(points, -1, axis=0)
    # the inside: on every row, flip at each place the outline crosses it
    top, bottom = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    first = np.clip(np.ceil(top), 0, h).astype(int)
    rows = np.clip(np.ceil(bottom), 0, h).astype(int) - first
    edge = np.repeat(np.arange(len(a)), rows)
    y = np.arange(len(edge)) - np.repeat(np.cumsum(rows) - rows, rows) + first[edge]
    d = b - a
    x = a[edge, 0] + (y - a[edge, 1]) * d[edge, 0] / d[edge, 1]
    flips = np.zeros((h, w + 1), np.int32)
    np.add.at(flips, (y, np.clip(np.ceil(x), 0, w).astype(int)), 1)
    img |= np.cumsum(flips, axis=1)[:, :w] % 2 == 1
    # the edge: every square it passes through
    n = np.ceil(np.abs(d).max(1) * 2).astype(int) + 1
    edge = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(edge)) - np.repeat(np.cumsum(n) - n, n)) / n[edge]
    x, y = np.round(a[edge] + t[:, None] * d[edge]).astype(int).T
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    img[y[ok], x[ok]] = True


class Mask:
    """The cells a part takes up at one angle, grown by half the gap that must stay between parts."""

    def __init__(self, part, angle, grow):
        pts = apply(turn(angle), part.outer.points)
        self.low = pts.min(0)
        pts = pts - self.low
        self.size = pts.max(0)
        self.pad = math.ceil((grow + CELL) / CELL)
        n = np.ceil(self.size / CELL).astype(int) + 2 * self.pad + 1
        sub = CELL / FINE
        img = np.zeros((n[1] * FINE, n[0] * FINE), bool)
        draw_solid(img, pts / sub + self.pad * FINE)
        far = ndimage.distance_transform_edt(~img)[::FINE, ::FINE] * sub
        # Half a cell's diagonal extra, so two masks that don't overlap prove the parts are far enough apart.
        self.cells = far <= grow + CELL * math.sqrt(0.5)
        self.angle = angle


class Planner:
    def __init__(self, bed, jobs, settings):
        self.bed, self.s = bed, settings
        self.jobs = jobs
        s = settings
        self.edge = max(s.tool + s.edge, 0)                    # part to workpiece edge
        self.grow = (2 * s.tool + s.web) / 2          # part to part, halved
        self.spots = hold_spots(bed, s)
        self.notch = notch_corner(bed, s)
        self.must = [i for i in s.must if i in self.spots]
        # The parts' area: inside the workpiece's edges, and where the cutter can get all the way round them.
        low, high = np.array(bed.travel) - s.offset
        self.origin = np.maximum(self.edge, low + s.tool / 2)
        self.space = np.minimum(np.array([s.width, s.height]) - self.edge, high - s.tool / 2) - self.origin
        self.pad = math.ceil((self.grow + CELL) / CELL)
        n = np.maximum(np.ceil(self.space / CELL), 1).astype(int) + 2 * self.pad + 2
        self.shape = (int(n[1]), int(n[0]))
        self.fft_shape = tuple(fft.next_fast_len(v, real=True) for v in self.shape)
        self.masks = {}
        self.setter = (np.subtract(bed.setter[:2], s.offset), bed.setter[2] + SETTER_MARGIN + s.tool)

    def turned(self, part):
        """The part's masks at each allowed angle that fits the workpiece, with their FFTs."""
        if id(part) not in self.masks:
            fits = []
            for angle in self.s.angles:
                m = Mask(part, angle, self.grow)
                if np.all(m.size <= self.space + 1e-6):
                    fits.append((m, np.conj(fft.rfft2(m.cells.astype(np.float32), self.fft_shape))))
            self.masks[id(part)] = fits
        return self.masks[id(part)]

    def keep_out(self, grid, a, b, clear):
        """Mark the cells no part may cover so its edge stays `clear` of the line a-b."""
        r = max(clear - self.grow, 0) + CELL * math.sqrt(0.5)
        yy, xx = np.mgrid[:self.shape[0], :self.shape[1]]
        p = np.stack([xx, yy], -1) * CELL - self.pad * CELL + self.origin
        d = np.subtract(b, a)
        t = np.clip(((p - a) @ d) / max(d @ d, 1e-9), 0, 1)
        grid |= np.hypot(*np.moveaxis(p - a - t[..., None] * d, -1, 0)) <= r

    def keep_off_notch(self, grid, corner):
        yy, xx = np.mgrid[:self.shape[0], :self.shape[1]]
        p = np.stack([xx, yy], -1) * CELL - self.pad * CELL + self.origin
        grid |= notch_gap(p, corner) <= max(self.edge - self.grow, 0) + CELL * math.sqrt(0.5)

    def pack(self, order, reserved, rule):
        s = self.s
        grid = np.zeros(self.shape, bool)
        if self.notch is not None:
            self.keep_off_notch(grid, self.notch)
        self.keep_out(grid, self.setter[0], self.setter[0], self.setter[1])
        for i in reserved:
            self.keep_out(grid, *self.spots[i], s.tool + s.head / 2 + HEAD_MARGIN)
        placed, missing, used = [], [], np.zeros(2)
        for job in order:
            taken = fft.rfft2(grid.astype(np.float32), self.fft_shape)
            best = None
            for m, mask_fft in self.turned(job.part):
                room = np.floor((self.space - m.size) / CELL + 1e-6).astype(int) + 1
                hits = fft.irfft2(taken * mask_fft, self.fft_shape)[:room[1], :room[0]]
                free = hits < 0.5
                if not free.any():
                    continue
                ex = np.arange(room[0]) * CELL + m.size[0]
                ey = (np.arange(room[1]) * CELL + m.size[1])[:, None]
                if rule == 0:              # keep the front-to-back extent small
                    cost = np.maximum(ey, used[1]) * 1000 + ey + ex * 0.5
                elif rule == 1:            # keep the left-to-right extent small
                    cost = np.maximum(ex, used[0]) * 1000 + ex + ey * 0.5
                else:                      # keep the area of the box around everything small
                    cost = np.maximum(ex, used[0]) * np.maximum(ey, used[1]) + ex + ey
                cost = np.where(free, cost, np.inf)
                k = int(cost.argmin())
                if best is None or cost.flat[k] < best[0]:
                    best = (cost.flat[k], m, k % room[0], k // room[0])
            if best is None:
                missing.append(job)
                continue
            _, m, cx, cy = best
            h, w = m.cells.shape
            view = grid[cy:cy + h, cx:cx + w]
            view |= m.cells[:view.shape[0], :view.shape[1]]
            corner = np.array([cx, cy]) * CELL + self.origin
            matrix = turn(m.angle, *(corner - m.low))
            placed.append(Placed(job, matrix, apply(matrix, job.part.outer.points)))
            used = np.maximum(used, corner - self.origin + m.size)
        return self.judge(placed, missing)

    def judge(self, placed, missing):
        """Choose hold-downs for an arrangement and work out how good it all is."""
        s = self.s
        clear = s.tool + s.head / 2 + HEAD_MARGIN
        free = []
        for i, (bolt, press) in self.spots.items():
            if i in self.must:
                continue
            line = np.linspace(bolt, press, 1 if bolt == press else 12)
            if all(not inside(p.outline, line).any() and distance(line, p.outline).min() >= clear for p in placed):
                free.append(i)
        cuts = np.vstack([p.outline[::max(1, len(p.outline) // 40)] for p in placed]) if placed \
            else np.array([[0, 0], [s.width, s.height]])
        press = lambda i: np.array(self.spots[i][1])
        chosen = list(self.must)
        near = np.full(len(cuts), 1e4)
        for i in chosen:
            near = np.minimum(near, np.hypot(*(cuts - press(i)).T))
        want = min(s.holds, len(chosen) + len(free))
        options = {i: np.hypot(*(cuts - press(i)).T) for i in free}
        while len(chosen) < want:          # each time, the one that most helps the worst-held cuts
            i = min(options, key=lambda i: np.mean(np.minimum(near, options[i]) ** 4))
            near = np.minimum(near, options.pop(i))
            chosen.append(i)
        for _ in range(2):                 # then see whether swapping any of them helps
            for k, old in enumerate(chosen):
                if old in self.must:
                    continue
                others = [np.hypot(*(cuts - press(j)).T) for j in chosen if j != old]
                rest = np.min(others, axis=0) if others else np.full(len(cuts), 1e4)
                pool = [i for i in free if i not in chosen] + [old]
                chosen[k] = min(pool, key=lambda i: np.mean(np.minimum(rest, np.hypot(*(cuts - press(i)).T)) ** 4))
        if chosen:
            near = np.min([np.hypot(*(cuts - press(i)).T) for i in chosen], axis=0)
        reach = float(near.max()) if chosen else float("inf")

        size = np.array([s.width, s.height])
        used = np.max([p.outline.max(0) for p in placed], axis=0) if placed else np.zeros(2)
        rest = np.maximum(size - used - s.tool, 0) if placed else size
        strips = [(rest[0], s.height), (s.width, rest[1])]
        offcut = max(strips, key=lambda v: v[0] * v[1])
        waste = 1 - offcut[0] * offcut[1] / (s.width * s.height)
        box = used[0] * used[1] / (s.width * s.height)
        lost = sum(abs(j.part.outer.area) for j in missing) / (s.width * s.height)
        # Holding the board down comes first, then placing every part, then wasting little.
        cost = 1e6 * max(0, s.holds - len(chosen)) + 1000 * (len(missing) + lost) \
            + waste + 0.3 * box + 0.5 * min(reach / math.hypot(*size), 2)
        return Layout(placed, missing, chosen, {i: self.spots[i] for i in chosen}, tuple(offcut), tuple(used), reach, cost)

    def run(self, progress=lambda layout, tries, part_done: None, stop=lambda: False, seed=1):
        """Search until the time is up. Calls progress(best so far, tries, fraction of the time used)."""
        rng = random.Random(seed)
        s = self.s
        by_area = sorted(self.jobs, key=lambda j: -abs(j.part.outer.area))
        by_length = sorted(self.jobs, key=lambda j: -max(j.part.size))
        extra = [i for i in self.spots if i not in self.must]
        need = max(0, s.holds - len(self.must))
        best = best_order = None
        start, tries = time.monotonic(), 0
        while True:
            if tries < 6:
                order, kept = by_area, self.spread(extra, need, rng) if tries >= 3 else []
            else:
                order = list(best_order if rng.random() < 0.7 else rng.choice([by_area, by_length]))
                for _ in range(rng.randint(0, 3)):
                    if len(order) > 1:
                        a, b = rng.sample(range(len(order)), 2)
                        order[a], order[b] = order[b], order[a]
                pick = rng.random()
                if pick < 0.35:
                    kept = []                       # let the parts go where they like and use what's left
                elif pick < 0.7 and best.holds:     # keep the best holes, perhaps changing one
                    kept = [i for i in best.holds if i not in self.must]
                    if kept and extra and rng.random() < 0.7:
                        kept[rng.randrange(len(kept))] = rng.choice(extra)
                else:
                    kept = self.spread(extra, need, rng)
            layout = self.pack(order, set(self.must) | set(kept), tries % 3 if tries < 6 else rng.randrange(3))
            tries += 1
            if best is None or layout.cost < best.cost - 1e-9:
                best, best_order = layout, order
            spent = (time.monotonic() - start) / s.seconds
            progress(best, tries, min(spent, 1))
            if stop() or (spent >= 1):
                break
        self.finish(best)
        return best

    def spread(self, options, n, rng):
        """n holes, well apart from each other."""
        if not options or not n:
            return []
        chosen = [rng.choice(options)]
        while len(chosen) < min(n, len(options)):
            pool = [i for i in options if i not in chosen]
            pool = rng.sample(pool, min(6, len(pool)))
            chosen.append(max(pool, key=lambda i: min(math.dist(self.spots[i][1], self.spots[j][1]) for j in chosen)))
        return chosen

    # ------------------------------------------------------------ finishing touches

    def finish(self, layout):
        s = self.s
        place_tabs(layout, s, self.notch)
        w = layout.warnings
        names = lambda jobs: ", ".join(f"{n} x {name}" for name, n in Counter(j.name for j in jobs).items())
        big = [j for j in layout.missing if not self.turned(j.part)]
        full = [j for j in layout.missing if self.turned(j.part)]
        if big:
            w.append(f"too big for the part of the workpiece the cutter can reach, at the allowed angles and edge distance: {names(big)}")
        if full:
            w.append(f"no room left for {names(full)}")
        if len(layout.holds) < s.holds:
            w.append(f"only {len(layout.holds)} of {s.holds} hold-downs fit")
        gone = len(s.must) - len(self.must)
        if gone:
            w.append(f"{gone} hole{'s' if gone > 1 else ''} you picked can't hold this workpiece")
        short = sum(p.job.tabs[0] - len(p.tabs) for p in layout.placed)
        if short:
            w.append(f"{short} tab{'s' if short > 1 else ''} had no room")
        w += sheet_warnings(self.bed, s)


def sheet_warnings(bed, s):
    """Trouble with where the workpiece itself sits on the bed."""
    out = []
    x, y = s.offset
    sx, sy, r = bed.setter
    corner = notch_corner(bed, s)
    if corner is not None:
        if min(sx - x - corner[0], sy - y - corner[1]) < r:
            out.append("the corner cut-out is too small to clear the tool setter")
    elif covers_setter(bed, s):
        out.append("the workpiece covers the tool setter; cut that corner off it or shift it")
    w, arm = bed.BRACKET_WIDTH, bed.BRACKET_LENGTH - bed.BRACKET_WIDTH
    bx, by = np.subtract(s.offset, bed.corner)
    covers = lambda x0, y0, x1, y1: bx < x1 - 0.01 and bx + s.width > x0 and by < y1 - 0.01 and by + s.height > y0
    if covers(-w, -w, 0, arm) or covers(-w, -w, arm, 0):
        out.append("the workpiece sits where the L-brackets go, so take them off")
    if x < bed.low[0] - 0.01 or y < bed.low[1] - 0.01 or x + s.width > bed.high[0] + 0.01 \
            or y + s.height > bed.high[1] + 0.01:
        out.append("the workpiece hangs over the edge of the bed")
    return out


def place_tabs(layout, s, notch=None):
    """Spread each part's tabs along its outline, on straight bits with solid material behind them."""
    res = 0.25
    w, h = int(s.width / res) + 1, int(s.height / res) + 1
    solid = np.zeros((h, w), bool)
    for p in layout.placed:
        draw_solid(solid, p.outline / res)
    far = ndimage.distance_transform_edt(~solid) * res
    left = far > s.tool            # what still stands after every outline is cut
    if notch is not None:
        left[int(notch[1] / res):, int(notch[0] / res):] = False
    label, pieces = ndimage.label(left)
    main = 1 + int(np.bincount(label.ravel())[1:].argmax()) if pieces else -1

    for p in layout.placed:
        n, width, _ = p.job.tabs
        p.tabs = []
        if n <= 0:
            continue
        pts = p.outline if p.job.part.outer.area * np.linalg.det(p.matrix[:, :2]) > 0 else p.outline[::-1]
        nxt = np.roll(pts, -1, axis=0)
        lengths = np.hypot(*(nxt - pts).T)
        along = np.r_[0, np.cumsum(lengths)]
        total = along[-1]
        at = np.arange(0, total, min(1.0, total / (n * 8)))
        seg = np.clip(np.searchsorted(along, at, "right") - 1, 0, len(pts) - 1)
        way = (nxt - pts) / np.maximum(lengths, 1e-9)[:, None]
        spot = pts[seg] + way[seg] * (at - along[seg])[:, None]
        out = np.column_stack([way[seg][:, 1], -way[seg][:, 0]])       # outward, for an anticlockwise outline

        # how much material stands behind each spot, up to 10 mm
        steps = s.tool + np.arange(0.25, 10.01, 0.25)
        probe = np.round((spot[:, None] + out[:, None] * steps[None, :, None]) / res).astype(int)
        ok = (probe >= 0).all(2) & (probe[..., 0] < w) & (probe[..., 1] < h)
        behind = np.zeros(ok.shape, bool)
        behind[ok] = label[probe[..., 1][ok], probe[..., 0][ok]] == main
        depth = np.cumprod(behind, axis=1).sum(1) * 0.25

        # how far the outline bends within the tab's own width
        half = width / 2 + s.tool / 2
        look = lambda d: way[np.clip(np.searchsorted(along, (at + d) % total, "right") - 1, 0, len(pts) - 1)]
        bend = np.zeros(len(at))
        for d in np.linspace(-half, half, 9):
            bend = np.maximum(bend, np.arccos(np.clip((look(d) * way[seg]).sum(1), -1, 1)))

        good = np.minimum(depth, 5) / 5 - 2 * np.minimum(bend / math.radians(30), 1)
        usable = depth >= min(1.0, s.web * 0.5)
        if not usable.any():
            continue
        apart = np.abs(at[:, None] - at[None])
        apart = np.minimum(apart, total - apart)
        best = None
        for shift in np.linspace(0, total / n, 12, endpoint=False):    # evenly spaced, then nudged to good spots
            chosen, score = [], 0
            for k in range(n):
                off = np.abs(at - (shift + k * total / n) % total)
                off = np.minimum(off, total - off) / (total / n)
                value = np.where(usable & (off <= 0.35), good - 1.5 * off, -np.inf)
                for c in chosen:
                    value[apart[:, c] < width + 2 * s.tool] = -np.inf
                i = int(value.argmax())
                if np.isfinite(value[i]):
                    chosen.append(i)
                    score += value[i] + 10
            if best is None or score > best[0]:
                best = (score, chosen)
        p.tabs = [(*map(float, spot[i]), tuple(map(float, pts[seg[i]])), tuple(map(float, nxt[seg[i]])))
                  for i in best[1]]


def write_svg(path, layout, s, zero, outline=None, screw_holes=5.5, tab_marks=False):
    """One SVG of the whole board. The page's bottom-left corner is the job's zero.

    zero: where that is, measured from the workpiece's corner; (-offset) puts it at the anchor.
    outline: the workpiece's outline, if it's wanted in the drawing.
    """
    shift = turn(0, *np.negative(zero))
    corner = apply(shift, [[0, 0], [s.width, s.height]])
    page = np.maximum(corner[1], 1)
    style = lambda c, w=0.1: f' fill="none" stroke="{c}" stroke-width="{w}"'
    tidy = lambda t: re.sub(r"[^\w.-]+", "_", t)
    f = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{page[0]:.4f}mm" height="{page[1]:.4f}mm" '
         f'viewBox="0 0 {page[0]:.4f} {page[1]:.4f}">']
    if outline is not None:
        points = " L ".join(f"{x:.4f},{page[1] - y:.4f}" for x, y in apply(shift, outline))
        f.append(f'<path id="workpiece" d="M {points} Z"{style("#999999")}/>')
    if screw_holes and not s.clamps and layout.holds:
        f.append('<g id="screw_holes">')
        for bolt, _ in layout.hold_spots.values():
            x, y = apply(shift, bolt)
            f.append(f'<circle cx="{x:.4f}" cy="{page[1] - y:.4f}" r="{screw_holes / 2:.4f}"{style("#d02020")}/>')
        f.append("</g>")
    for n, p in enumerate(layout.placed, 1):
        m = np.column_stack([p.matrix[:, :2], p.matrix[:, 2] - zero])
        f.append(f'<g id="part{n}_{tidy(p.job.name)}">')
        for c in [p.job.part.outer, *p.job.part.inner, *p.job.part.lines]:
            f.append(c.moved(m).svg(page[1], style("#000000")))
        f.append("</g>")
    if tab_marks:
        f.append('<g id="tabs">')
        for p in layout.placed:
            for x, y, a, b in p.tabs:
                d = np.subtract(b, a) / max(math.dist(a, b), 1e-9) * p.job.tabs[1] / 2
                (ax, ay), (bx, by) = apply(shift, [[x, y] - d, [x, y] + d])
                f.append(f'<path d="M {ax:.4f},{page[1] - ay:.4f} L {bx:.4f},{page[1] - by:.4f}"{style("#00a040", 0.6)}/>')
        f.append("</g>")
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(f + ["</svg>"]) + "\n")
