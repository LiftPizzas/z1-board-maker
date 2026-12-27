"""Probes chosen spots on a workpiece, and makes a copy of a job that follows the surface found there.

The probe job touches every spot, then the first one again, which leaves Z zero at the first spot. The readings come from
Makera Studio's log. Heights are in mm above the first spot.
"""
import glob
import math
import os
import re

import numpy as np

import makeprobe
from makeprobe import JobError

LOGS = os.path.join(os.environ.get("APPDATA", ""), "MakeraStudio", "logs", "*.txt")
SAME_PLACE = 0.05     # mm; readings this close to where a spot should be are of that spot
DEEPER = 10           # mm; after a low lift, how far below the last point to look for the surface
IN_LINE = 0.1         # points spread less than this much of their length to the sides count as one line
STRAY = 0.3           # mm; how far the surface may always go beyond the probed heights
PIECE = 5             # mm; long cuts are split into pieces this long, so they can bend with the surface
MARK = "; Follows the probed surface"
# T1 M6 does nothing if the machine has been told that tool 1 is in already, which Studio can do without measuring it.
MEASURE = ["; Forget which tool is in, so the next line always measures the cutter", "M493.2 T-1"]
READING = re.compile(r"\](\d\d:\d\d):\d\d.*\[PRB:([-\d.]+),([-\d.]+),([-\d.]+):1\]")


def write_probe(path, spots, wait_each=True, header=(), lift=None):
    """Write the job that probes these (x, y) spots. The header is the cutting job's; it tells Studio that tool 0 is the probe.

    The probe goes up by lift mm between spots, or to full height if that's None or it waits at each spot.
    """
    if len(spots) < 3:
        raise JobError("pick at least 3 points")
    if wait_each:
        lift = None                                # the wait goes up to full height by itself
    each = 7 + lift / 8 if lift else 20            # seconds
    out = makeprobe.make_header(header, 20 + each * len(spots), "Probe", "Probe points")
    out += ["; Load the probe (skipped if it's already in)", "T0 M6", "; Forget any auto-level heights", "M370"]
    for n, (x, y) in enumerate([*spots, spots[0]], 1):
        again = n > len(spots)
        out.append("; Point 1 again, which sets Z zero there" if again else f"; Point {n}")
        if lift and n > 1:
            # The same touches as M495, without going up to full height first. Studio only hears about a touch that's
            # sent through "buffer".
            out += ["G90 G21", f"G0 X{x:.3f} Y{y:.3f}", f"buffer G38.2 Z-{lift + DEEPER:g} F500", "G91 G0 Z1",
                    "buffer G38.2 Z-2 F100"]
            out += ["G10 L20 P0 Z0"] if again else []
            out.append(f"G91 G0 Z{lift:g}")
            continue
        out += ["G90 G21", f"G53 G0 Z{makeprobe.CLEARANCE_Z:g}", f"G0 X{x:.3f} Y{y:.3f}"]
        if n == 1 or wait_each and not again:
            out += ["M400", "M494.1", "; Wait for the main button", "M490.1", f"M495 X{x:.3f} Y{y:.3f} P1"]
        out.append(f"M495 X{x:.3f} Y{y:.3f} O0 F0")
        if lift:
            out += ["M494.1"] + ([f"G91 G0 Z{lift - 1:g}"] if lift > 1 else [])      # M495 has gone up 1 already
    out += ["G90 G21", "M494.2", "G28", "M02"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def readings():
    """Every spot probed in Studio's newest two logs, as (when, x, y, z) in machine coordinates."""
    found = []
    for path in sorted(glob.glob(LOGS), key=os.path.getmtime)[-2:]:      # two, in case it ran past midnight
        setter = False
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "G38." in line:
                    setter = "G38.6" in line       # measuring a tool on the tool setter, not a spot
                m = READING.search(line)
                if not m or setter:
                    continue
                day = re.search(r"\d{4}-\d\d-\d\d", line)
                spot = (f"{day[0]} {m[1]}" if day else m[1], *map(float, m.groups()[1:]))
                if found and math.dist(found[-1][1:3], spot[1:3]) < 0.002:
                    found.pop()                    # each spot is touched fast, then slowly; the slow one counts
                found.append(spot)
    return found


def read_heights(spots):
    """Find the newest run of the probe job for these spots. Return (when, heights, drift, whether it's the last probing).

    The drift is how much the first spot had changed by the time it was probed again.
    """
    found, want = readings(), np.array([*spots, spots[0]], float)
    for end in range(len(found), len(want) - 1, -1):
        run = found[end - len(want):end]
        shift = np.array([r[1:3] for r in run]) - want       # where the job's zero is on the machine
        if np.abs(shift - shift[0]).max() < SAME_PLACE:
            z = np.array([r[3] for r in run])
            heights = z[:-1] - z[-1]
            heights[0] = 0                         # it counts as it was the second time, which is where zero was set
            return run[-1][0], heights, z[-1] - z[0], end == len(found)
    raise JobError("Makera Studio's log has no finished run of the probe job for these points. Save the probe job, run it "
                   "to the end from Studio on this computer, then try again")


def spread(spots):
    """The way the points are most spread and the way across that, and how far apart they are each way."""
    p = np.array(spots, float)
    ways = np.linalg.svd(p - p.mean(0))[2]
    return ways, np.ptp(p @ ways.T, axis=0)


def too_close(spots, cuts):
    """(how far apart the points are, how far apart the cuts are) in the worst direction, if it's under half; or None."""
    ways, sizes = spread(spots)
    wide = np.ptp(np.array(cuts, float) @ ways.T, axis=0)
    worst = np.argmin(sizes / np.maximum(wide, 1))
    return (sizes[worst], wide[worst]) if sizes[worst] < wide[worst] / 2 else None


class Surface:
    """A smooth surface through the probed heights: bends as little as it can, like a thin sheet of metal.

    Points nearly in a line say nothing about the slope across it, so there it's taken as level.
    """

    def __init__(self, spots, heights):
        self.spots = np.array(spots, float)
        self.middle = self.spots.mean(0)
        self.heights = np.array(heights, float)
        ways, (length, width) = spread(self.spots)
        self.line = ways[0] if width < IN_LINE * length else None
        self.spots = self.onto_line(self.spots)
        n = len(self.spots)
        a = np.zeros((n + 3, n + 3))
        a[:n, :n] = self.bend(self.spots)
        a[:n, n:] = self.flat(self.spots)
        a[n:, :n] = a[:n, n:].T
        self.weights = np.linalg.lstsq(a, np.concatenate([heights, np.zeros(3)]), rcond=1e-10)[0]

    def onto_line(self, p):
        return p if self.line is None else self.middle + np.outer((p - self.middle) @ self.line, self.line)

    def bend(self, p):
        r2 = ((p[:, None] - self.spots) ** 2).sum(2) / 1e4
        return r2 * np.log(np.maximum(r2, 1e-30))

    def flat(self, p):
        return np.column_stack([np.ones(len(p)), (p - self.middle) / 100])

    def __call__(self, points):
        p = self.onto_line(np.array(points, float).reshape(-1, 2))
        n, out = len(self.spots), []
        for i in range(0, len(p), 20000):          # a big job would take too much memory in one go
            part = p[i:i + 20000]
            out.append(self.bend(part) @ self.weights[:n] + self.flat(part) @ self.weights[n:])
        return np.concatenate(out) if out else np.zeros(0)


def follow(path, surface):
    """Return (the job's lines with every height moved up or down with the surface, the cut points as (x, y))."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if MARK in lines:
        raise JobError("this job already follows a probed surface. Open the original")
    origin = next((l for l in lines if l.startswith(";@MKR|ORIGIN|")), "")
    if "type_name=" in origin and "type_name=top" not in origin:
        raise JobError("the job's zero isn't on top of the workpiece")
    found, cuts = {}, []
    for kind, value, state in makeprobe.moves(path):
        if kind == "move":
            found[state["line"]] = value

    # Moves are kept as (what goes before the height, height, what goes after) until all are worked out together.
    out, places, started, measured, known = [], [], False, False, False       # known: whether the job has said how high the cutter is
    for number, raw in enumerate(lines, 1):
        code = re.sub(r"\([^)]*\)", "", raw.split(";", 1)[0]).upper()
        words = makeprobe.WORD.findall(code)
        if words and not started:
            out += [MARK, "; Forget any auto-level heights", "M370"]
            started = True
        if any(a == "G" and float(v) == 20 for a, v in words):
            raise JobError(f"line {number}: jobs in inches aren't supported")
        if not measured and ("M", 6) in [(a, float(v)) for a, v in words]:
            out += MEASURE
            measured = True
        if number not in found:
            out.append(raw)
            if any(a == "M" and float(v) == 6 or a == "G" and float(v) in (28, 30, 53) for a, v in words):
                known = False                    # the machine has moved the cutter up by itself
            continue
        motion, (x, y, z), (nx, ny, nz), points = found[number]
        before = known
        known = known or any(a == "Z" for a, _ in words)
        if not known or nx is None or ny is None:
            if known and motion:
                raise JobError(f"line {number}: goes down before saying where")
            out.append(raw)
            continue
        if motion and before:
            points = [(x, y), *points]
            line = [points[0]]
            for a, b in zip(points, points[1:]):
                n = max(1, math.ceil(math.dist(a, b) / PIECE))
                line += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
            line = line[1:]
            zs = [z + (nz - z) * i / len(line) for i in range(1, len(line) + 1)]
        else:
            line, zs = [(nx, ny)], [nz]
        if motion and nz < 0:
            cuts += line
        sideways = (nx, ny) != (x, y)
        first = [f"{a}{v}" for a, v in words if a not in "XYZIJKRF" and not (a == "G" and float(v) in (0, 1, 2, 3))]
        feed = [f"{a}{v}" for a, v in words if a == "F"]
        places += line
        for (px, py), height in zip(line, zs):
            place = [f"X{px:.3f}", f"Y{py:.3f}"] if sideways or motion > 1 else []
            out.append((" ".join([*first, "G1" if motion else "G0", *place, "Z"]), height, " ".join(["", *feed])))
            first, feed = [], []
    if not cuts:
        raise JobError("found no cuts in this file")
    up, low, high = surface(cuts), surface.heights.min(), surface.heights.max()
    room = max(STRAY, high - low)
    if up.min() < low - room or up.max() > high + room:
        raise JobError(f"the points don't say enough about the surface under the cuts. They measured {low:+.2f} to {high:+.2f} mm, "
                       f"but it would come out at {up.min():+.2f} to {up.max():+.2f}. Probe nearer the corners of the cuts")
    ups = iter(surface(places))
    return [l if isinstance(l, str) else f"{l[0]}{l[1] + next(ups):.3f}{l[2]}" for l in out], cuts


def write(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
