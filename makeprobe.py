"""Turn a Makera Z1 job (.nc) into a file that traces its cutter path with the probe laser.

    makeprobe.bat                    convert the newest job Makera Studio exported
    makeprobe.bat job.nc [more.nc]   convert these (or drag them onto makeprobe.bat)

    --all      trace every depth pass, not just each line once
    --rapids   leave the laser on while moving between cuts
    --nowait   start without waiting for the main button
    --nopause  don't point at the start of each path for 3 seconds first

The trace never moves Z below the machine's clearance height and never starts the spindle.
How the laser and button commands work on the Z1 is explained in README.md.
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "traces")
STUDIO_DIR = os.path.join(os.environ.get("APPDATA", ""), "MakeraStudio", "GCodes")

CLEARANCE_Z = -3.0    # machine coordinates; same height "scan margins" uses
FEED = 1200           # mm/min, the Z1's X/Y maximum
SAMPLE = 0.1          # mm between points when checking what was already traced
CELL = 0.1            # mm; a line within 0.1-0.2 mm of a traced one counts as the same line
RETRACE_AFTER = 1.0   # mm of travel before a path can count as crossing itself again
KEEP_GAP = 3.0        # mm; keep already-traced bits this short rather than hop over them
DROP_SLIVER = 0.5     # mm; ignore new bits this short in the middle of a traced line
SIMPLIFY = 0.02       # mm
TINY = 0.2            # mm; a cut smaller than this is shown as a hole
HOLE_SECONDS = 1      # how long to point at a drilled hole
START_SECONDS = 3     # how long to point at the start of a path, or at a hole, if asked to pause
RELIGHT_MM = 200      # re-send "laser on" this often, in case its timer switches it off

# The Z1 only knows which tool it was last told is in, so a job can't trust it. T0 M6 or T1 M6 does nothing, not even
# measure, if it thinks that tool is in already. This makes it forget, so it always stops for the tool to be changed or
# checked, waits for the main button (or Studio), and measures it.
CHECK_TOOL = ["; Always stop to check the tool, then measure it", "M493.2 T-1"]

WORD = re.compile(r"([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


class JobError(Exception):
    pass


def arc_points(x0, y0, x1, y1, words, clockwise):
    """Points along a G2/G3 arc in the XY plane, not including the start."""
    if "R" in words:
        r = words["R"]
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        if d == 0:
            raise JobError("arc with R has no length")
        h = math.sqrt(max(r * r - d * d / 4, 0))
        if clockwise != (r < 0):
            h = -h
        cx = (x0 + x1) / 2 - dy / d * h
        cy = (y0 + y1) / 2 + dx / d * h
    else:
        cx, cy = x0 + words.get("I", 0), y0 + words.get("J", 0)
    r = math.hypot(x0 - cx, y0 - cy)
    a0 = math.atan2(y0 - cy, x0 - cx)
    sweep = math.atan2(y1 - cy, x1 - cx) - a0
    if clockwise:
        while sweep >= -1e-9:
            sweep -= 2 * math.pi
    else:
        while sweep <= 1e-9:
            sweep += 2 * math.pi
    # small enough steps that the chord stays within 0.01 mm of the arc
    step = 2 * math.acos(max(1 - 0.01 / r, 0.5)) if r > 0 else 1
    n = max(1, math.ceil(abs(sweep) / step))
    pts = [(cx + r * math.cos(a0 + sweep * i / n), cy + r * math.sin(a0 + sweep * i / n))
           for i in range(1, n)]
    return pts + [(x1, y1)]


def moves(path):
    """Read a job, yielding (kind, value, state):

    'header' text; 'name' (toolpath number, name); 'break' where a cut has to end;
    'move' (motion, from, to, points on the way), with from and to as (x, y, z), None where not known yet.
    The state is what's switched on: tool, speed, spindle, coolant and feed; and the line number in the file.
    """
    names = {}
    x = y = z = None
    motion, scale = None, 1.0
    state = {"tool": None, "speed": None, "spindle": None, "coolant": set(), "feed": None}
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, raw in enumerate(f, 1):
            state["line"] = number
            if raw.startswith(";@MKR|"):
                text = raw.strip()
                m = re.match(r";@MKR\|TOOLPATH\|number=(\d+)\|.*?name=(.*)", text)
                if m:
                    names[m[1]] = m[2]
                m = re.match(r";@MKR\|TOOLPATH_START\|toolpath_number=(\d+)", text)
                if m:
                    yield "name", (m[1], names.get(m[1], "toolpath " + m[1])), state
                else:
                    yield "header", text, state
                continue
            code = re.sub(r"\([^)]*\)", "", raw.split(";", 1)[0]).upper()
            if not code.strip():
                continue
            pairs = [(a, float(b)) for a, b in WORD.findall(code)]
            words = dict(pairs)
            gs = [v for a, v in pairs if a == "G"]
            for a, v in pairs:
                if a == "T":
                    state["tool"] = f"{v:g}"
                elif a == "S":
                    state["speed"] = v
                elif a == "M" and v in (3, 4, 5):
                    state["spindle"] = None if v == 5 else f"M{v:g}"
                elif a == "M" and v in (7, 8, 9):
                    state["coolant"] = set() if v == 9 else state["coolant"] | {f"M{v:g}"}
            for g in gs:
                if g in (0, 1, 2, 3):
                    motion = int(g)
                elif g == 20:
                    scale = 25.4
                elif g == 21:
                    scale = 1.0
                elif g in (91, 18, 19) or 73 <= g <= 89 and g != 80 or 54 < g < 60:
                    raise JobError(f"line {number}: G{g:g} isn't supported")
            if any(g in (4, 10, 28, 30, 38, 53, 92) for g in gs):
                yield "break", None, state      # not part of the cut, e.g. the G28 at the end of every job
                if 92 in gs or 10 in gs:
                    raise JobError(f"line {number}: the job moves its own origin")
                continue
            if any(a in words for a in "AB"):
                raise JobError(f"line {number}: 4th axis jobs aren't supported")
            if "F" in words:
                state["feed"] = words["F"] * scale
            if not any(a in words for a in "XYZIJ"):
                continue
            if motion is None:
                raise JobError(f"line {number}: a move before any G0/G1")

            nx = words["X"] * scale if "X" in words else x
            ny = words["Y"] * scale if "Y" in words else y
            nz = words["Z"] * scale if "Z" in words else z
            points = [(nx, ny)]
            if motion > 1 and x is not None and y is not None:
                points = arc_points(x, y, nx, ny, {k: words[k] * scale for k in "IJR" if k in words}, motion == 2)
            yield "move", (motion, (x, y, z), (nx, ny, nz), points), state
            x, y, z = nx, ny, nz


def read_job(path):
    """Return (header lines, items). Items are ('path', [points]), ('hole', point), ('name', text)."""
    header, items = [], []
    at = None          # where the last move ended
    line = []          # the cut being followed
    plunged = False    # went down into the stock and hasn't moved sideways since

    def end_cut():
        nonlocal line, plunged
        if len(line) > 1:
            items.append(("path", line))
        if plunged:
            items.append(("hole", at))
        line, plunged = [], False

    for kind, value, _ in moves(path):
        if kind == "header":
            header.append(value)
        elif kind == "name":
            end_cut()
            items.append(("name", value[1]))
        elif kind == "break":
            end_cut()
        else:
            motion, (x, y, z), (nx, ny, nz), points = value
            if motion == 0 or x is None or y is None:
                if (nx, ny) != (x, y) or (nz is not None and z is not None and nz > z):
                    end_cut()
            elif (nx, ny) != (x, y) or motion > 1:
                if not line:
                    line = [(x, y)]
                line += points
                plunged = False
            elif nz is not None and nz < 0 and (z is None or nz < z):
                plunged = True
            at = (nx, ny)
    end_cut()
    return header, items


class Traced:
    """Remembers where the laser has been, on a fine grid."""

    def __init__(self):
        self.cells = {}
        self.travel = 0.0

    def seen(self, x, y):
        t = self.cells.get((round(x / CELL), round(y / CELL)))
        return t is not None and self.travel - t > RETRACE_AFTER

    def mark(self, x, y):
        cx, cy = round(x / CELL), round(y / CELL)
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                self.cells.setdefault((i, j), self.travel)

    def segment_seen(self, a, b):
        """Say whether a segment was already traced; if not, mark it as traced.

        Skipped segments are not marked, or closely spaced passes would each excuse the next.
        """
        length = math.dist(a, b)
        n = max(1, math.ceil(length / SAMPLE))
        points = [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
        start, all_seen = self.travel, True
        for i, p in enumerate(points, 1):
            self.travel = start + length * i / n
            if not self.seen(*p):
                all_seen = False
                break
        if not all_seen:
            for i, p in enumerate(points, 1):
                self.travel = start + length * i / n
                self.mark(*p)
        self.travel = start + length
        return all_seen


def new_parts(points, traced):
    """Split a cut into the parts that haven't been traced yet."""
    segs = list(zip(points, points[1:]))
    old = [traced.segment_seen(a, b) for a, b in segs]
    if not any(old):
        return [points]

    def runs():
        start = 0
        for i in range(1, len(old) + 1):
            if i == len(old) or old[i] != old[start]:
                yield start, i, sum(math.dist(a, b) for a, b in segs[start:i])
                start = i

    for s, e, length in list(runs()):
        if not old[s] and length < DROP_SLIVER:
            old[s:e] = [True] * (e - s)
    for s, e, length in list(runs()):
        if old[s] and length < KEEP_GAP and s > 0 and e < len(old):
            old[s:e] = [False] * (e - s)
    return [points[s:e + 1] for s, e, _ in list(runs()) if not old[s]]


def simplify(points):
    """Drop points that lie on a straight line (Douglas-Peucker), so the machine can move smoothly."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        s, e = stack.pop()
        (ax, ay), (bx, by) = points[s], points[e]
        dx, dy = bx - ax, by - ay
        d2 = dx * dx + dy * dy
        worst, at = SIMPLIFY, None
        for i in range(s + 1, e):
            px, py = points[i][0] - ax, points[i][1] - ay
            t = min(1, max(0, (px * dx + py * dy) / d2)) if d2 else 0
            d = math.hypot(px - t * dx, py - t * dy)
            if d > worst:
                worst, at = d, i
        if at is not None:
            keep.add(at)
            stack += [(s, at), (at, e)]
    return [points[i] for i in sorted(keep)]


def plan_trace(items, every_pass=False):
    """Drop what doesn't need tracing: repeated passes, and points along straight lines."""
    traced = Traced()
    todo = []
    for kind, value in items:
        if kind == "path" and max(math.dist(value[0], p) for p in value) < TINY:
            kind, value = "hole", value[0]
        if kind == "path":
            parts = [value] if every_pass else new_parts(value, traced)
            todo += [("path", simplify(p)) for p in parts]
        elif kind == "hole":
            if every_pass or not traced.seen(*value):
                todo.append((kind, value))
                traced.mark(*value)
        else:
            todo.append((kind, value))
    return todo


def build_trace(items, every_pass=False, rapids=False, wait=True, pause=True):
    """Return (G-code lines, trace length in mm, seconds, bounds)."""
    todo = plan_trace(items, every_pass)
    points = [p for k, v in todo if k != "name" for p in (v if k == "path" else [v])]
    if not points:
        raise JobError("found no cuts in this file")
    xs, ys = [p[0] for p in points], [p[1] for p in points]

    pos = points[0]
    # Comments get lines of their own: the firmware cuts lines off at 63 characters.
    out = [*CHECK_TOOL,
           "T0 M6",
           "; Go to the top and stay there",
           f"G53 G0 Z{CLEARANCE_Z:g}",
           f"G0 X{pos[0]:.3f} Y{pos[1]:.3f}",
           "M400",
           "; Laser on",
           "M494.1"]
    if wait:
        out += ["; Wait for the main button",
                "M490.1",
                f"M495 X{pos[0]:.3f} Y{pos[1]:.3f} P1"]
    out += ["G90 G21", "M494.1"]

    length = travel = since_on = 0.0
    seconds = 0.0
    first = True
    for kind, value in todo:
        if kind == "name":
            out.append("; " + value)
            continue
        start = value[0] if kind == "path" else value
        gap = math.dist(pos, start)
        if gap > 0.005:
            if rapids or gap < 1:
                out.append(f"G1 X{start[0]:.3f} Y{start[1]:.3f} F{FEED}")
            else:
                out += ["M400", "M494.2", f"G0 X{start[0]:.3f} Y{start[1]:.3f}", "M400", "M494.1"]
                seconds += 0.3
            travel += gap
        pos = start
        # A path that carries on from the last one, such as the next depth pass, doesn't need finding again.
        stay = START_SECONDS if pause and (first or gap >= 1) else HOLE_SECONDS if kind == "hole" else 0
        if stay:
            out.append(f"G4 S{stay}")
            seconds += stay
        first = False
        if kind == "hole":
            continue
        for p in value[1:]:
            out.append(f"G1 X{p[0]:.3f} Y{p[1]:.3f} F{FEED}")
            step = math.dist(pos, p)
            length += step
            since_on += step
            pos = p
            if since_on > RELIGHT_MM:
                out.append("M494.1")
                since_on = 0
    out += ["M400", "; Laser off", "M494.2", "G28", "M02"]
    seconds += (length + travel) / FEED * 60
    return out, length, seconds, (min(xs), min(ys), max(xs), max(ys))


def make_header(header, seconds, tool="Probe laser", name="Laser trace"):
    """The job's own header, cut down to one toolpath with the probe as tool 0."""
    out, tool_done = [], False
    for text in header:
        if text.startswith(";@MKR|TOOLPATH|"):
            continue
        if text.startswith(";@MKR|TOOL|"):
            if not tool_done:
                out.append(re.sub(r"number=\d+(.*?)name=[^|]*", rf"number=0\1name={tool}", text, count=1))
            tool_done = True
            continue
        if text.startswith(";@MKR|TIME|"):
            text = f";@MKR|TIME|seconds={seconds:.0f}"
        if text == ";@MKR|END":
            out.append(f";@MKR|TOOLPATH|number=1|tool_number=0|name=[T0]{name}")
        out.append(text)
    if out:
        out += ["", "G90 G21", ";@MKR|TOOLPATH_START|toolpath_number=1", ""]
    else:
        out = ["G90 G21"]
    return out


def write_trace(out_path, header, items, **options):
    trace, length, seconds, bounds = build_trace(items, **options)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(make_header(header, seconds) + trace) + "\n")
    return length, seconds, bounds


def convert(path, out_dir=OUT_DIR, **options):
    header, items = read_job(path)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_LASER.nc")
    return (out_path, *write_trace(out_path, header, items, **options))


def newest_job():
    jobs = [e.path for e in os.scandir(STUDIO_DIR) if e.name.lower().endswith(".nc")] \
        if os.path.isdir(STUDIO_DIR) else []
    if not jobs:
        raise JobError(f"no .nc files in {STUDIO_DIR}; drag a job onto makeprobe.bat instead")
    return max(jobs, key=os.path.getmtime)


def main(args):
    flags = {a for a in args if a.startswith("--")}
    unknown = flags - {"--all", "--rapids", "--nowait", "--nopause"}
    if unknown:
        print("Unknown option:", *unknown)
        print(__doc__)
        return 1
    failed = 0
    try:
        jobs = [a for a in args if a not in flags] or [newest_job()]
    except JobError as e:
        print("Error:", e)
        return 1
    for job in jobs:
        print("Job:  ", job)
        try:
            out, length, seconds, b = convert(job, every_pass="--all" in flags,
                                              rapids="--rapids" in flags, wait="--nowait" not in flags,
                                              pause="--nopause" not in flags)
        except (JobError, OSError) as e:
            print("Error:", e, "\n")
            failed = 1
            continue
        print("Trace:", out)
        print(f"       X {b[0]:.1f} to {b[2]:.1f}, Y {b[1]:.1f} to {b[3]:.1f} mm;"
              f" {length / 1000:.1f} m, about {max(1, round(seconds / 60))} min\n")
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
