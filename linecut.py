"""Takes single lines out of a job, so each can be cut back and forth instead of as part of a loop.

A line keeps the depth passes, tabs, feeds, tool and spindle speed it had in the job. Heights are the job's own Z.
"""
import math
import re
from dataclasses import dataclass, field

import makeprobe
from makeprobe import CHECK_TOOL, JobError

STRAIGHT = 0.008      # mm; how far points may stray and still count as one straight line (jobs are rounded to 0.01)
SAME = 0.4            # mm; lines whose ends and middles are this close are depth passes of the same line
CORNER = 45           # degrees; a sharper turn than this always starts a new line


@dataclass
class Toolpath:
    number: str
    name: str
    tool: str = None
    speed: float = None
    spindle: str = None          # M3 or M4
    coolant: list = field(default_factory=list)
    plunge: float = None         # feeds, mm/min
    feed: float = None
    safe: float = None           # the heights it hurries across at, and down to
    near: float = None


@dataclass
class Line:
    toolpath: Toolpath
    passes: list                 # [[(x, y, z)]], shallowest first

    @property
    def step(self):
        """The most it goes down at once."""
        depths = [0] + [min(p[2] for p in points) for points in self.passes]
        return max(a - b for a, b in zip(depths, depths[1:]))


def flat(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def off_line(p, a, b):
    """How far p is from the straight line between a and b."""
    dx, dy, long = b[0] - a[0], b[1] - a[1], flat(a, b)
    if long < 1e-9:
        return flat(p, a)
    t = min(1, max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / long ** 2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def turn_between(a, b):
    """The angle between the end of one run of points and the start of the next, in degrees."""
    way = lambda p, q: math.atan2(q[1] - p[1], q[0] - p[0])
    d = way(b[0], b[-1]) - way(a[0], a[-1])
    return abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))


def split(path):
    """Cut a path at its corners, into straight lines and smooth curves."""
    runs, start = [], 0
    for i in range(1, len(path)):
        if i + 1 == len(path) or any(off_line(p, path[start], path[i + 1]) > STRAIGHT for p in path[start + 1:i + 1]):
            runs.append(path[start:i + 1])
            start = i
    runs = [r for r in runs if max(flat(r[0], p) for p in r) > 1e-6]
    if not runs:
        return []

    def curve(a, b):             # two neighbours that are both short bits of the same curve
        longest, turn = max(flat(a[0], a[-1]), flat(b[0], b[-1])), turn_between(a, b)
        return longest < 3 and turn < CORNER or longest < 15 and turn < 8

    groups = [[runs[0]]]
    for run in runs[1:]:
        if curve(groups[-1][-1], run):
            groups[-1].append(run)
        else:
            groups.append([run])
    join = lambda group: group[0] + [p for run in group[1:] for p in run[1:]]
    if len(groups) > 1 and flat(path[0], path[-1]) < 0.02:       # a loop may start in the middle of a line
        last, first = groups[-1], groups[0]
        whole = join(last) + join(first)[1:]
        if curve(last[-1], first[0]) or all(off_line(p, whole[0], whole[-1]) <= STRAIGHT for p in whole):
            return [whole] + [join(g) for g in groups[1:-1]]
    return [join(g) for g in groups]


def shape(points):
    """Two ends, the middle and the length of a line, for telling which are the same."""
    steps = [flat(a, b) for a, b in zip(points, points[1:])]
    left = total = sum(steps)
    left /= 2
    for a, b, step in zip(points, points[1:], steps):
        if step >= left and step > 0:
            middle = (a[0] + (b[0] - a[0]) * left / step, a[1] + (b[1] - a[1]) * left / step)
            break
        left -= step
    return points[0], points[-1], middle, total


def same(a, b):
    if abs(a[3] - b[3]) > 2 * SAME or flat(a[2], b[2]) > SAME:
        return False
    return flat(a[0], b[0]) < SAME and flat(a[1], b[1]) < SAME or flat(a[0], b[1]) < SAME and flat(a[1], b[0]) < SAME


def read_paths(path):
    """Return (header, [(toolpath, [points])]): every unbroken cut at one depth."""
    header, found = [], []
    toolpath, line = Toolpath("1", "Lines"), []
    lengths = {}                 # how far each feed was used, to tell the usual one
    above = None                 # where it last hurried to

    def end_cut():
        nonlocal line
        if len(line) > 1:
            found.append((toolpath, line))
        line = []

    def end_toolpath():          # its feeds are only known once it's all been read
        end_cut()
        if lengths:
            toolpath.feed = max(lengths, key=lengths.get)
            toolpath.plunge = toolpath.plunge or toolpath.feed
        lengths.clear()

    for kind, value, state in makeprobe.moves(path):
        if kind == "header":
            header.append(value)
        elif kind == "name":
            end_toolpath()
            toolpath = Toolpath(*value)
        elif kind == "break":
            end_cut()
        else:
            motion, (x, y, z), (nx, ny, nz), points = value
            sideways = (nx, ny) != (x, y) or motion > 1
            if motion == 0 or x is None or y is None or z is None:
                end_cut()
                if motion == 0 and nz is not None and nz > 0:
                    toolpath.safe, above = max(nz, toolpath.safe or nz), nz
                continue
            if max(z, nz) >= 0 and min(z, nz) >= 0:
                end_cut()        # moving about above the stock
                continue
            if toolpath.tool is None:
                toolpath.tool, toolpath.speed = state["tool"], state["speed"]
                toolpath.spindle, toolpath.coolant = state["spindle"], sorted(state["coolant"])
                toolpath.near = above
            if not sideways:
                if nz < z and (not line or nz < min(p[2] for p in line) - 0.005):
                    end_cut()    # down to the next pass
                    line = [(x, y, nz)]
                    toolpath.plunge = toolpath.plunge or state["feed"]
                elif nz != z:
                    line = (line or [(x, y, z)]) + [(x, y, nz)]      # up or down the side of a tab
                continue
            line = line or [(x, y, z)]
            if nz < z:
                toolpath.plunge = toolpath.plunge or state["feed"]
            n = len(points)
            line += [(px, py, z + (nz - z) * i / n) for i, (px, py) in enumerate(points, 1)]
            if nz == z and state["feed"]:
                lengths[state["feed"]] = lengths.get(state["feed"], 0) + flat((x, y), (nx, ny))
    end_toolpath()
    return header, found


def read_lines(path):
    """Return (header, [Line]): the job cut up into lines, each with all its depth passes."""
    header, paths = read_paths(path)
    lines, near = [], {}
    for toolpath, points in paths:
        for piece in split(points):
            this = shape(piece)
            if this[3] < 0.05:
                continue
            cx, cy = round(this[2][0]), round(this[2][1])
            spots = [(id(toolpath), cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            match = next((line for spot in spots for known, line in near.get(spot, []) if same(known, this)), None)
            if match:
                match.passes.append(piece)
            else:
                line = Line(toolpath, [piece])
                lines.append(line)
                near.setdefault((id(toolpath), cx, cy), []).append((this, line))
    for line in lines:
        line.passes.sort(key=lambda points: -min(p[2] for p in points))
        keep = line.passes[:1]
        for points in line.passes[1:]:
            if min(p[2] for p in points) < min(p[2] for p in keep[-1]) - 0.001:
                keep.append(points)
        line.passes = keep
    return header, lines


def build(lines):
    """Return (G-code lines, cut length in mm, seconds) that cut these lines one after another."""
    if not lines:
        raise JobError("no lines picked")
    out, pos, tool, feed, on = [], None, None, None, []
    length = seconds = 0.0
    toolpath = None

    def go(p, rate):
        nonlocal pos, feed, length, seconds
        text = "G1"
        if flat(pos, p) > 1e-6:
            text += f" X{p[0]:.3f} Y{p[1]:.3f}"
        if abs(p[2] - pos[2]) > 1e-6:
            text += f" Z{p[2]:.3f}"
        if text == "G1":
            return
        if rate != feed:
            text += f" F{rate:g}"
        out.append(text)
        far = math.dist(pos, p)
        length += flat(pos, p)
        seconds += far / rate * 60
        pos, feed = p, rate

    for line in lines:
        t = line.toolpath
        if not (t.speed and t.spindle and t.plunge and t.feed and t.safe and t.near):
            raise JobError(f"can't tell the spindle speed, feeds and heights of {t.name}")
        passes = [list(p) for p in line.passes]
        x, y, _ = passes[0][0]
        if t is not toolpath:
            if toolpath and t.tool != tool:
                out += [f"G0 Z{toolpath.safe:g}", *(["M9"] if on else []), "M5"]
                on = []
            elif toolpath:
                out.append(f"G0 Z{max(t.safe, toolpath.safe):g}")
            out += ["", f";@MKR|TOOLPATH_START|toolpath_number={t.number}", ""]
            if t.tool != tool:
                out += [*CHECK_TOOL, f"T{t.tool} M6"]
            if on and on != t.coolant:
                out.append("M9")
            if on != t.coolant:
                out += t.coolant
            on, tool, toolpath, feed = t.coolant, t.tool, t, None
            out += [f"G0 X{x:.3f} Y{y:.3f}", f"S{t.speed:g} {t.spindle}", f"G0 Z{t.safe:g}"]
        else:
            out += [f"G0 Z{t.safe:g}", f"G0 X{x:.3f} Y{y:.3f}"]
        out.append(f"G0 Z{t.near:g}")
        seconds += 2
        pos = (x, y, t.near)
        for points in passes:
            if flat(pos, points[-1]) < flat(pos, points[0]) - 1e-6:
                points.reverse()
            if flat(pos, points[0]) > SAME * 2:      # can't happen for two ends of the same line, but never drag the cutter
                raise JobError("a line's depth passes don't meet")
            go((*points[0][:2], pos[2]), t.feed)
            go(points[0], t.plunge)
            for p in points[1:]:
                go(p, t.plunge if abs(p[2] - pos[2]) > 1e-6 else t.feed)
    out += [f"G0 Z{toolpath.safe:g}", *(["M9"] if on else []), "M05", "G28", "M02"]
    return out, length, seconds


def write(path, header, lines):
    code, length, seconds = build(lines)
    used = {line.toolpath.number for line in lines}
    out = []
    for text in header:
        m = re.match(r";@MKR\|TOOLPATH\|number=(\d+)\|", text)
        if m and m[1] not in used:
            continue
        if text.startswith(";@MKR|TIME|"):
            text = f";@MKR|TIME|seconds={seconds:.0f}"
        out.append(text)
    out += ([""] if out else []) + ["G90 G21"] + code
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    return length, seconds
