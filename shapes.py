"""Reads SVG parts, and knows where the bed's holes are. Everything comes out in mm with Y pointing up (away from you)."""
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace

import numpy as np

FLAT = 0.01            # mm; how far a flattened curve may stray from the real one
IDENTITY = np.array([[1.0, 0, 0], [0, 1, 0]])
UNITS = {"mm": 1, "cm": 10, "in": 25.4, "pt": 25.4 / 72, "pc": 25.4 / 6, "q": 0.25, "px": 25.4 / 96, "": 25.4 / 96}
NUMBER = re.compile(r"[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


class ShapeError(Exception):
    pass


def compose(a, b):
    """The transform that does b first, then a."""
    return np.column_stack([a[:, :2] @ b[:, :2], a[:, :2] @ b[:, 2] + a[:, 2]])


def apply(m, points):
    return np.asarray(points, float) @ m[:, :2].T + m[:, 2]


def turn(degrees, dx=0.0, dy=0.0):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if degrees % 90 == 0:
        c, s = round(c), round(s)
    return np.array([[c, -s, dx], [s, c, dy]], float)


@dataclass
class Contour:
    """One line of an SVG: straight and cubic pieces, or a true circle."""
    start: tuple
    pieces: list = field(default_factory=list)     # [end] or [control, control, end]
    closed: bool = False
    circle: tuple = None                           # (x, y, r)
    _points: np.ndarray = None

    @property
    def points(self):
        """Flattened to straight lines; a closed one doesn't repeat its first point."""
        if self._points is None:
            if self.circle:
                x, y, r = self.circle
                n = max(48, math.ceil(math.pi / math.acos(1 - min(FLAT / r, 0.5))))
                a = np.arange(n) * 2 * math.pi / n
                self._points = np.column_stack([x + r * np.cos(a), y + r * np.sin(a)])
            else:
                pts = [np.array(self.start, float)]
                for piece in self.pieces:
                    if len(piece) == 1:
                        pts.append(np.array(piece[0], float))
                        continue
                    p0, (p1, p2, p3) = pts[-1], np.array(piece, float)
                    bend = 6 * max(np.hypot(*(p0 - 2 * p1 + p2)), np.hypot(*(p1 - 2 * p2 + p3)))
                    n = max(1, math.ceil(math.sqrt(bend / (8 * FLAT))))
                    for t in np.arange(1, n + 1) / n:
                        u = 1 - t
                        pts.append(u**3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t**3 * p3)
                pts = np.array(pts)
                keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-6]
                pts = pts[keep]
                if self.closed and len(pts) > 1 and np.hypot(*(pts[0] - pts[-1])) < 1e-6:
                    pts = pts[:-1]
                self._points = pts
        return self._points

    @property
    def area(self):
        x, y = self.points.T
        return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

    def moved(self, m):
        if self.circle:
            scale = math.hypot(m[0, 0], m[1, 0])
            same = abs(m[:, 0] @ m[:, 1]) < 1e-6 * scale**2 and abs(math.hypot(m[0, 1], m[1, 1]) - scale) < 1e-6 * scale
            if same:
                x, y = apply(m, self.circle[:2])
                return Contour((x + self.circle[2] * scale, y), closed=True, circle=(x, y, self.circle[2] * scale))
            return ellipse(*self.circle[:2], self.circle[2], self.circle[2]).moved(m)
        return Contour(tuple(apply(m, self.start)), [[tuple(p) for p in apply(m, piece)] for piece in self.pieces],
                       self.closed)

    def svg(self, page_height, style=""):
        """This contour as an SVG element (which has Y pointing down)."""
        f = lambda p: f"{p[0]:.4f},{page_height - p[1]:.4f}"
        if self.circle:
            x, y, r = self.circle
            return f'<circle cx="{x:.4f}" cy="{page_height - y:.4f}" r="{r:.4f}"{style}/>'
        d = "M " + f(self.start)
        for piece in self.pieces:
            d += (" L " if len(piece) == 1 else " C ") + " ".join(f(p) for p in piece)
        return f'<path d="{d}{" Z" if self.closed else ""}"{style}/>'


def ellipse(cx, cy, rx, ry):
    k = 0.5522847498
    q = lambda *v: [(cx + a * rx, cy + b * ry) for a, b in v]
    return Contour((cx + rx, cy), [q((1, k), (k, 1), (0, 1)), q((-k, 1), (-1, k), (-1, 0)),
                                   q((-1, -k), (-k, -1), (0, -1)), q((k, -1), (1, -k), (1, 0))], True)


def arc_pieces(p0, rx, ry, tilt, large, sweep, p1):
    """An SVG elliptical arc as cubic pieces."""
    if p0 == p1:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return [[p1]]
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x, y = c * dx + s * dy, -s * dx + c * dy
    grow = (x / rx) ** 2 + (y / ry) ** 2
    if grow > 1:
        rx, ry = rx * math.sqrt(grow), ry * math.sqrt(grow)
    q = rx * rx * y * y + ry * ry * x * x
    k = math.sqrt(max(0, (rx * rx * ry * ry - q) / q)) * (1 if large != sweep else -1)
    ux, uy = k * rx * y / ry, -k * ry * x / rx
    cx, cy = c * ux - s * uy + (p0[0] + p1[0]) / 2, s * ux + c * uy + (p0[1] + p1[1]) / 2
    a0 = math.atan2((y - uy) / ry, (x - ux) / rx)
    da = math.atan2((-y - uy) / ry, (-x - ux) / rx) - a0
    if sweep and da < 0:
        da += 2 * math.pi
    elif not sweep and da > 0:
        da -= 2 * math.pi
    n = max(1, math.ceil(abs(da) / (math.pi / 4) - 1e-9))
    h = 4 / 3 * math.tan(da / n / 4)
    at = lambda u, v: (cx + c * rx * u - s * ry * v, cy + s * rx * u + c * ry * v)
    out = []
    for i in range(n):
        a, b = a0 + da * i / n, a0 + da * (i + 1) / n
        out.append([at(math.cos(a) - h * math.sin(a), math.sin(a) + h * math.cos(a)),
                    at(math.cos(b) + h * math.sin(b), math.sin(b) - h * math.cos(b)), at(math.cos(b), math.sin(b))])
    out[-1][-1] = p1
    return out


def parse_path(d):
    """The contours in an SVG path's "d" text."""
    out, at, cmd = [], 0, None
    x = y = 0.0
    cur, last_c, last_q = None, None, None

    def num():
        nonlocal at
        m = NUMBER.match(d, at)
        if not m:
            raise ShapeError("damaged path data")
        at = m.end()
        return float(m[1])

    def flag():          # flags may be run together with the number after them
        nonlocal at
        m = re.compile(r"[\s,]*([01])").match(d, at)
        if not m:
            raise ShapeError("damaged path data")
        at = m.end()
        return m[1] == "1"

    def begin():
        nonlocal cur
        if cur is None:
            cur = Contour((x, y))
            out.append(cur)

    while True:
        m = re.compile(r"[\s,]*([A-Za-z])").match(d, at)
        if m:
            cmd, at = m[1], m.end()
        elif not d[at:].strip(" \t\r\n,"):
            break
        elif cmd is None or cmd in "Zz":
            raise ShapeError("damaged path data")
        up, rel = cmd.upper(), cmd.islower()
        ox, oy = (x, y) if rel else (0, 0)
        new_c = new_q = None
        if up == "M":
            x, y = num() + ox, num() + oy
            cur = None
            cmd = "l" if rel else "L"
        elif up == "Z":
            if cur:
                cur.closed = True
                x, y = cur.start
            cur = None
        elif up in "LHV":
            begin()
            if up == "L":
                x, y = num() + ox, num() + oy
            elif up == "H":
                x = num() + ox
            else:
                y = num() + oy
            cur.pieces.append([(x, y)])
        elif up in "CS":
            begin()
            a = (num() + ox, num() + oy) if up == "C" else ((2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y))
            b = (num() + ox, num() + oy)
            x, y = num() + ox, num() + oy
            cur.pieces.append([a, b, (x, y)])
            new_c = b
        elif up in "QT":
            begin()
            q = (num() + ox, num() + oy) if up == "Q" else ((2 * x - last_q[0], 2 * y - last_q[1]) if last_q else (x, y))
            x0, y0 = x, y
            x, y = num() + ox, num() + oy
            cur.pieces.append([(x0 + (q[0] - x0) * 2 / 3, y0 + (q[1] - y0) * 2 / 3),
                               (x + (q[0] - x) * 2 / 3, y + (q[1] - y) * 2 / 3), (x, y)])
            new_q = q
        elif up == "A":
            begin()
            rx, ry, tilt, large, sweep = num(), num(), num(), flag(), flag()
            p0 = (x, y)
            x, y = num() + ox, num() + oy
            cur.pieces += arc_pieces(p0, rx, ry, tilt, large, sweep, (x, y))
        else:
            raise ShapeError(f"unknown path command {cmd}")
        last_c, last_q = new_c, new_q
    for c in out:
        end = c.pieces[-1][-1] if c.pieces else c.start
        if len(c.pieces) > 1 and math.dist(end, c.start) < 1e-3:
            c.closed = True
    return [c for c in out if c.pieces]


def parse_transform(text):
    m = IDENTITY
    for name, body in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        v = [float(x) for x in NUMBER.findall(body)]
        if name == "matrix":
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]]])
        elif name == "translate":
            t = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0]], float)
        elif name == "scale":
            t = np.array([[v[0], 0, 0], [0, v[1] if len(v) > 1 else v[0], 0]], float)
        elif name == "rotate":
            t = turn(v[0])
            if len(v) > 2:
                c = np.array(v[1:3])
                t[:, 2] = c - t[:, :2] @ c
        elif name in ("skewX", "skewY"):
            k = math.tan(math.radians(v[0]))
            t = np.array([[1, k, 0], [0, 1, 0]] if name == "skewX" else [[1, 0, 0], [k, 1, 0]], float)
        else:
            raise ShapeError(f"unknown transform {name}")
        m = compose(m, t)
    return m


def length(text, whole=0.0, default=0.0):
    """A plain coordinate like 12.5 or 50%, in the drawing's own units."""
    if text is None:
        return default
    v = float(NUMBER.match(text)[1])
    return v * whole / 100 if text.strip().endswith("%") else v


def read_svg(path):
    """Return (contours, warnings)."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise ShapeError(f"not a readable SVG ({e})")
    if root.tag.split("}")[-1] != "svg":
        raise ShapeError("not an SVG file")

    def size(name):
        m = re.fullmatch(r"\s*([\d.eE+-]+)\s*([a-zA-Z]*)\s*", root.get(name) or "")
        return float(m[1]) * UNITS[m[2].lower()] if m and m[2].lower() in UNITS else None

    w, h, box = size("width"), size("height"), root.get("viewBox")
    if box:
        bx, by, bw, bh = [float(v) for v in NUMBER.findall(box)]
        w = w or (h * bw / bh if h else bw * UNITS["px"])
        h = h or w * bh / bw
        k = min(w / bw, h / bh)
        base = np.array([[k, 0, -bx * k], [0, -k, h + by * k]])
        if abs(w / bw - h / bh) > 1e-4 * k and root.get("preserveAspectRatio") == "none":
            base = np.array([[w / bw, 0, -bx * w / bw], [0, -h / bh, h + by * h / bh]])
    else:
        k, h = UNITS["px"], h or 0
        bw, bh = (w or 0) / k, h / k
        base = np.array([[k, 0, 0], [0, -k, h]])

    found, skipped = [], set()

    def walk(el, m):
        tag = el.tag.split("}")[-1] if isinstance(el.tag, str) else ""
        ns = el.tag.split("}")[0] if isinstance(el.tag, str) else ""
        if tag in ("defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata", "style", "title", "desc") \
                or (ns and "svg" not in ns):
            return
        look = (el.get("style") or "").replace(" ", "")
        if el.get("display") == "none" or "display:none" in look:
            return
        m = compose(m, parse_transform(el.get("transform")))
        g = lambda name, whole=0.0, default=0.0: length(el.get(name), whole, default)
        shapes = []
        if tag == "path":
            shapes = parse_path(el.get("d") or "")
        elif tag == "circle" and g("r") > 0:
            shapes = [Contour((0, 0), closed=True, circle=(g("cx", bw), g("cy", bh), g("r")))]
        elif tag == "ellipse":
            rx, ry = g("rx", bw), g("ry", bh)
            if rx > 0 and ry > 0:
                shapes = [Contour((0, 0), closed=True, circle=(g("cx", bw), g("cy", bh), rx)) if abs(rx - ry) < 1e-6 * rx
                          else ellipse(g("cx", bw), g("cy", bh), rx, ry)]
        elif tag == "rect":
            x, y, rw, rh = g("x", bw), g("y", bh), g("width", bw), g("height", bh)
            rx, ry = g("rx", bw, None), g("ry", bh, None)
            rx, ry = min((ry if rx is None else rx) or 0, rw / 2), min((rx if ry is None else ry) or 0, rh / 2)
            if rw > 0 and rh > 0:
                d = (f"M{x + rx} {y} H{x + rw - rx} A{rx} {ry} 0 0 1 {x + rw} {y + ry} V{y + rh - ry}"
                     f" A{rx} {ry} 0 0 1 {x + rw - rx} {y + rh} H{x + rx} A{rx} {ry} 0 0 1 {x} {y + rh - ry}"
                     f" V{y + ry} A{rx} {ry} 0 0 1 {x + rx} {y} Z") if rx and ry else \
                    f"M{x} {y} H{x + rw} V{y + rh} H{x} Z"
                shapes = parse_path(d)
        elif tag in ("polygon", "polyline"):
            v = [float(n) for n in NUMBER.findall(el.get("points") or "")]
            if len(v) >= 4:
                pts = list(zip(v[::2], v[1::2]))
                shapes = [Contour(pts[0], [[p] for p in pts[1:]], tag == "polygon" or pts[0] == pts[-1])]
        elif tag == "line":
            shapes = [Contour((g("x1", bw), g("y1", bh)), [[(g("x2", bw), g("y2", bh))]])]
        elif tag in ("text", "image", "use"):
            skipped.add(tag)
        for s in shapes:
            found.append(s.moved(m))
        if tag in ("svg", "g", "a", "switch"):
            for child in el:
                walk(child, m)

    for child in root:
        walk(child, base)
    warnings = []
    if "text" in skipped:
        warnings.append("text ignored; in Inkscape use Path > Object to Path first")
    if skipped - {"text"}:
        warnings.append("ignored: " + ", ".join(sorted(skipped - {"text"})))
    return join_open(found), warnings


def join_open(contours):
    """Join open lines that meet end to end, so an outline drawn in pieces becomes one contour."""
    done = [c for c in contours if c.closed]
    todo = [c for c in contours if not c.closed]
    end = lambda c: c.pieces[-1][-1]
    while todo:
        c, joined = todo.pop(0), True
        while joined and math.dist(end(c), c.start) > 0.02:
            joined = False
            for i, o in enumerate(todo):
                if math.dist(end(c), end(o)) < 0.02:
                    o = backwards(o)
                elif math.dist(end(c), o.start) >= 0.02:
                    continue
                c = Contour(c.start, c.pieces + o.pieces)
                del todo[i]
                joined = True
                break
        if len(c.pieces) > 1 and math.dist(end(c), c.start) <= 0.02:
            c.closed = True
        done.append(c)
    return done


def backwards(c):
    starts = [c.start] + [p[-1] for p in c.pieces]
    return Contour(starts[-1], [p[:-1][::-1] + [s] for p, s in zip(c.pieces[::-1], starts[-2::-1])])


def inside(polygon, points):
    """Which points are inside a closed polygon."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    x, y = np.asarray(points, float).reshape(-1, 2).T[:, :, None]
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (np.count_nonzero(crosses & (x < at), axis=1) % 2) == 1


def distance(points, polygon):
    """Distance from each point to the nearest edge of a closed polygon."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    p = np.asarray(points, float).reshape(-1, 1, 2)
    d = b - a
    t = np.clip(((p - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    return np.sqrt((((a + t[..., None] * d) - p) ** 2).sum(2)).min(1)


@dataclass
class Part:
    """One piece to cut out: its outline, and whatever is cut inside it."""
    outer: Contour
    inner: list
    lines: list            # open lines inside it, passed through to the output

    @property
    def size(self):
        return np.ptp(self.outer.points, axis=0)


def read_parts(path):
    """Return (parts, warnings). A file with several separate outlines gives several parts."""
    contours, warnings = read_svg(path)
    closed = sorted((c for c in contours if c.closed and len(c.points) > 2 and abs(c.area) > 1e-3),
                    key=lambda c: -abs(c.area))
    parts, seen = [], set()
    for c in closed:
        lo, hi = c.points.min(0), c.points.max(0)
        key = tuple(np.round([*lo, *hi, abs(c.area)], 2))
        if key in seen:          # the same outline drawn twice
            continue
        seen.add(key)
        for p in parts:
            if np.mean(inside(p.outer.points, c.points[::max(1, len(c.points) // 50)])) > 0.5:
                p.inner.append(c)
                break
        else:
            parts.append(Part(c, [], []))
    lost = 0
    for c in contours:
        if not c.closed:
            home = next((p for p in parts if np.mean(inside(p.outer.points, c.points)) > 0.5), None)
            if home:
                home.lines.append(c)
            else:
                lost += 1
    if lost:
        warnings.append(f"{lost} open line{'s' if lost > 1 else ''} outside any outline ignored")
    if not parts:
        raise ShapeError("no closed outline found" + (" (" + "; ".join(warnings) + ")" if warnings else ""))
    return parts, warnings


@dataclass
class Bed:
    """The bed, measured from the anchor: normally the inside corner of the front-left L-bracket."""
    low: tuple
    high: tuple
    screws: list           # (x, y) of holes with an M5 thread underneath
    setter: tuple          # (x, y, r) of the hole over the tool setter
    travel: tuple          # ((x, y), (x, y)): the machine's soft limits, for the centre of the cutter
    corner: tuple = (0, 0)         # the inside corner of the front-left L-bracket

    BRACKET_WIDTH, BRACKET_LENGTH = 15.0, 100.0

    def under_bracket(self, x, y):
        w, reach = self.BRACKET_WIDTH, self.BRACKET_LENGTH - self.BRACKET_WIDTH
        x, y = x - self.corner[0], y - self.corner[1]
        return -w <= x <= 0 and -w <= y <= reach or -w <= y <= 0 and -w <= x <= reach

    def brackets_fit(self, offset):
        """Whether a workpiece with its corner there leaves the L-brackets in place."""
        return offset[0] >= self.corner[0] - 0.01 and offset[1] >= self.corner[1] - 0.01

    def adjusted(self, offset, travel):
        """This bed on a machine whose anchor is elsewhere on it: everything but the travel moves by the offset."""
        move = lambda p: (p[0] + offset[0], p[1] + offset[1])
        return replace(self, low=move(self.low), high=move(self.high), screws=[move(p) for p in self.screws],
                       setter=(*move(self.setter), self.setter[2]), corner=move(self.corner), travel=travel)


def read_machine(path):
    """The origin offset and soft limits from a machine file: (offset, (low, high)). The usual ones if there's no file."""
    values = {"origin offset": (0, 0), "soft limit low": Z1_BED.travel[0], "soft limit high": Z1_BED.travel[1]}
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        lines = []
    except ValueError:
        raise ShapeError("not a text file")
    for line in lines:
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, _, text = line.partition("=")
        name = " ".join(name.lower().split())
        try:
            x, y = (float(v) for v in text.split(","))
        except ValueError:
            x = y = math.nan
        if name not in values or not (math.isfinite(x) and math.isfinite(y)):
            raise ShapeError(f'can\'t understand "{line}"')
        values[name] = (x, y)
    offset, low, high = values.values()
    if low[0] >= high[0] or low[1] >= high[1]:
        raise ShapeError("the low soft limit has to be less than the high one")
    return offset, (low, high)


def write_machine(path, offset, travel):
    pair = lambda p: f"{p[0]:g}, {p[1]:g}"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Board maker's numbers for this machine: X, Y in mm.\n"
                "# Origin offset: how far the bed plate and its holes are from where they'd be on a standard Z1.\n"
                "# Soft limits: how far the centre of the cutter can go, measured from the anchor.\n"
                f"origin offset = {pair(offset)}\nsoft limit low = {pair(travel[0])}\n"
                f"soft limit high = {pair(travel[1])}\n")


# The Z1's MDF bed. The three holes under the L-brackets hold those down.
Z1_BED = Bed(
    low=(-15, -15), high=(191, 191), setter=(181, 181, 5.25), travel=((-10, -10), (189, 192)),
    screws=[
        (-7.5, 70), (-4.5, 105), (-4.5, 144), (-4.5, 181), (-3, 30), (15, -7.5), (19, 27.5), (19, 65), (19, 105),
        (19, 144), (19, 181), (25, 75), (30, -3), (65, 27.5), (65, 65), (65, 108), (65, 144), (65, 181), (70, -7.5),
        (110, -4.5), (110, 27.5), (110, 65), (110, 108), (110, 144), (110, 181), (155, 181), (158, -4.5), (158, 27.5),
        (158, 65), (158, 108), (158, 144), (181, -4.5), (181, 27.5), (181, 65), (181, 108), (181, 144)])
