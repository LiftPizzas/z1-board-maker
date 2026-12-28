"""Talks to the Makera Z1 over WiFi, and measures the height of a workpiece with its probe.

Run by itself it only asks the machine how it is:  z1.py [address]

Commands that move the machine go one at a time, each after the last one has finished and the machine is where it
should be. If the WiFi drops, the machine finishes the one it's on and stays there.
"""
import binascii
import glob
import os
import re
import socket
import struct
import sys
import time

from makeprobe import CHECK_TOOL
from surface import DEEPER, LOGS

PORT, ANNOUNCE_PORT = 2222, 3333
HEAD, TAIL = b"\x86\x68", b"\x55\xaa"
KEY, LINE = 0xA1, 0xA2                  # kinds of message we send: one key, or a line of text
STATUS, TEXT = 0x81, 0x90               # kinds that come back
LONGEST = 8200
HALT = b"\x18"

# Heights and places here are machine coordinates, in mm.
TOP = -3.0                              # the clearance height
LOWEST = -94.0                          # never probe below this: just above the bare bed, which is at about -94.85
X_RANGE, Y_RANGE = (-207, 0), (-206, 0)
BACK_OFF = 1                            # up after the fast touch, before the slow one
FAST, SLOW = 500, 100                   # mm/min, the same as Studio's own probing
CLOSE = 0.02                            # near enough to where it was sent
LAG = 0.7                               # seconds; the state it reports can be this far behind what it was just told
PRB = re.compile(r"\[PRB:([-\d.]+),([-\d.]+),([-\d.]+):([01])\]")
TROUBLE = re.compile(r"alarm|error|halt|!!|exceeded|fail", re.I)


class Trouble(Exception):
    """Something isn't as it should be. The machine gets the stop signal."""


class Missed(Trouble):
    """The probe found nothing. The head has gone back up, so there's no need to stop the machine."""


class Stopped(Exception):
    """Someone pressed Stop."""


def pack(kind, data):
    """Head, length, kind, data, checksum, tail. The length counts the kind, data and checksum."""
    body = struct.pack(">HB", len(data) + 3, kind) + data
    return HEAD + body + struct.pack(">H", binascii.crc_hqx(body, 0)) + TAIL


def unpack(buffer):
    """Take the whole messages off the front of a bytearray, as (kind, data)."""
    out = []
    while True:
        at = buffer.find(HEAD)
        if at < 0:
            del buffer[:-1]             # the last byte may be half a head
            return out
        del buffer[:at]
        if len(buffer) < 4:
            return out
        length = struct.unpack(">H", buffer[2:4])[0]
        if not 3 <= length <= LONGEST:
            del buffer[:2]
            continue
        if len(buffer) < length + 6:
            return out
        body, crc, tail = bytes(buffer[2:length + 2]), buffer[length + 2:length + 4], buffer[length + 4:length + 6]
        if tail != TAIL or struct.unpack(">H", crc)[0] != binascii.crc_hqx(body, 0):
            del buffer[:2]
            continue
        out.append((body[2], body[3:]))
        del buffer[:length + 6]


def find(seconds=4):
    """The Z1's address: from its own announcements, or else the one Makera Studio used last. None if there's neither."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        end = time.monotonic() + seconds
        try:
            s.bind(("", ANNOUNCE_PORT))
            while (left := end - time.monotonic()) > 0:
                s.settimeout(left)
                parts = s.recvfrom(256)[0].decode("utf-8", "replace").split(",")
                if len(parts) > 3:
                    return parts[1]
        except OSError:
            pass
    for path in sorted(glob.glob(LOGS), key=os.path.getmtime, reverse=True):
        with open(path, encoding="utf-8", errors="replace") as f:
            found = re.findall(r"Connecting to ([\d.]+):2222", f.read())
        if found:
            return found[-1]
    return None


class Z1:
    """A connection to the machine. Another thread may set `stopping` (stop now) and `answered` (go on)."""

    def __init__(self, address, port=PORT, say=print):
        self.socket = socket.create_connection((address, port), timeout=5)
        self.buffer = bytearray()
        self.say = say                             # called with (what's going on, whether it's waiting for an answer)
        self.stopping = self.answered = False

    def close(self):
        self.socket.close()

    def messages(self, seconds):
        """What the Z1 says, as (kind, text), until this many seconds have gone by."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if self.stopping:
                raise Stopped
            self.socket.settimeout(min(left, 0.1))
            try:
                data = self.socket.recv(4096)
            except TimeoutError:
                continue
            if not data:
                raise ConnectionError("the Z1 closed the connection")
            self.buffer += data
            for kind, text in unpack(self.buffer):
                text = text.decode("utf-8", "replace").strip()
                if kind == TEXT and TROUBLE.search(text):
                    raise Trouble(f"the Z1 says: {text}")
                yield kind, text

    def status(self):
        """(state, machine x y z, work x y z, tool, spindle speed)"""
        for _ in range(3):
            self.socket.sendall(pack(KEY, b"?"))
            for kind, text in self.messages(1):
                if kind == STATUS:
                    state, *parts = text.strip("<>").split("|")
                    parts = dict(p.split(":", 1) for p in parts)
                    at, work = ([float(v) for v in parts[k].split(",")[:3]] for k in ("MPos", "WPos"))
                    return state, at, work, int(parts["T"].split(",")[0]), float(parts["S"].split(",")[0])
        raise Trouble("the Z1 stopped answering")

    def command(self, line, seconds=60, probing=False):
        """Send one line and wait for its "ok". Return the (x, y, z, touched) it reported, if it was a probing."""
        for _ in self.messages(0.1):
            pass                                   # anything left over, so its "ok" isn't taken for this line's
        self.socket.sendall(pack(LINE, line.encode()))
        found = None
        for kind, text in self.messages(seconds):
            if kind != TEXT:
                continue
            if m := PRB.search(text):
                found = (*map(float, m.groups()[:3]), m[4] == "1")
            if re.search(r"(^|\s)ok$", text) and (found or not probing):
                return found
        raise Trouble(f"no answer to {line}")

    def check_at(self, **where):
        """Make sure the machine is standing still at this place."""
        end = time.monotonic() + 3                 # what it reports may lag behind
        while time.monotonic() < end:
            state, at, *_ = self.status()
            if state == "Idle" and all(abs(at["xyz".index(axis)] - v) <= CLOSE for axis, v in where.items()):
                return
            time.sleep(0.1)
        raise Trouble(f"it's not where it should be: {state} at X {at[0]:g} Y {at[1]:g} Z {at[2]:g}")

    def move(self, line, **where):
        """Send a move, and don't go on until the machine has stopped where it should be."""
        self.command(line)
        self.command("M400")                       # its ok comes when the move has finished
        self.check_at(**where)

    def wait_for(self, done, seconds, trouble, steady=1.0):
        """Wait until this has been so for this many seconds."""
        end, since = time.monotonic() + seconds, None
        while time.monotonic() < end:
            state, _, _, tool, _ = self.status()
            if state == "Alarm":
                raise Trouble("the Z1 is in alarm")
            since = (since or time.monotonic()) if done(state, tool) else None
            if since and time.monotonic() - since >= steady:
                return
            time.sleep(0.2)
        raise Trouble(trouble)

    def answer(self, question, seconds=5):
        """The machine has been told to wait. Go on when its main button is pressed, or when `answered` is set.

        It has to be seen waiting first: just after being told, it may still say it's idle, which isn't an answer.
        """
        self.wait_for(lambda state, tool: state == "Tool", seconds, "the Z1 didn't stop to wait for you", steady=0)
        self.answered = False
        self.say(question, True)
        since = None                               # when it stopped waiting
        while since is None or time.monotonic() - since < LAG:
            state = self.status()[0]
            if state == "Alarm":
                raise Trouble("the Z1 is in alarm")
            if state != "Tool":
                since = since or time.monotonic()
            else:
                since = None
                if self.answered:
                    self.answered = False
                    self.command("M490.2")
            time.sleep(0.1)

    def load_probe(self):
        """The Z1's own tool change: it goes to the change position, waits for a person, then measures the probe."""
        self.say("Going to the tool change position…", False)
        self.command(CHECK_TOOL[1])
        self.wait_for(lambda state, tool: tool == -1, 3, "the Z1 didn't forget its tool", steady=0)
        self.command("T0 M6")
        self.answer("Put the probe in, or check that it's there.", 60)
        self.say("Measuring the probe…", False)
        # The Z1 calls it tool 0 only once it's been measured.
        self.wait_for(lambda state, tool: state == "Idle" and tool == 0, 90, "measuring the probe didn't finish")

    def touch(self, z, down, n):
        """Go down from height z by at most this much, and touch the surface twice. Return its height."""
        x, y, first, hit = self.command(f"G38.3 Z-{down:.3f} F{FAST}", probing=True)
        if hit:
            self.move(f"G91 G0 Z{BACK_OFF}", z=first + BACK_OFF)
            x, y, second, hit = self.command(f"G38.3 Z-{BACK_OFF * 2} F{SLOW}", probing=True)
        if not hit:
            self.to_top()
            self.command("M494.2")
            raise Missed(f"point {n} has nothing under it down to {down:.0f} mm below where it started looking, so "
                         "it may be over a hole")
        return second

    def to_top(self):
        self.command("G90")
        self.move(f"G53 G0 Z{TOP:g}", z=TOP)

    def halt(self):
        self.socket.sendall(pack(KEY, HALT))

    def measure(self, spots, wait_each=True, lift=None):
        """Probe these (x, y) spots, measured from the job's zero, then the first one again, and set Z zero there.

        Goes up by lift mm between spots, or to full height if that's None or it waits at each spot.
        Returns (heights above the first spot, how much the first spot had changed when it was probed again).
        """
        if wait_each:
            lift = None
        state, at, work, _, speed = self.status()
        if state != "Idle":
            raise Missed(f"the Z1 isn't idle, it says {state}")
        if speed > 0:
            raise Missed("the spindle is turning")
        places = [(at[0] - work[0] + x, at[1] - work[1] + y) for x, y in spots]
        for n, (x, y) in enumerate(places, 1):
            if not (X_RANGE[0] <= x <= X_RANGE[1] and Y_RANGE[0] <= y <= Y_RANGE[1]):
                raise Missed(f"point {n} is out of reach. Are the job's X and Y zero set?")
        moving = True
        try:
            self.load_probe()
            for line in ("M370", "G90 G21"):       # forget any auto-level heights
                self.command(line)
            self.to_top()
            z, found = TOP, []
            for n, ((x, y), (mx, my)) in enumerate(zip([*spots, spots[0]], [*places, places[0]]), 1):
                again = n > len(spots)
                self.say("Point 1 again…" if again else f"Point {n} of {len(spots)}…", False)
                self.move(f"G0 X{x:.3f} Y{y:.3f}", x=mx, y=my, z=z)
                self.command("M494.1")             # the probe's laser, which also turns the probe on
                if n == 1 or wait_each and not again:
                    self.command("M490.1")
                    moving = False
                    self.answer(f"The laser shows point {n} of {len(spots)}. If there's no laser, it's not the probe: stop.")
                    moving = True
                self.check_at(x=mx, y=my, z=z)
                down = z - LOWEST if z == TOP else min(lift + DEEPER, z - LOWEST)
                found.append(self.touch(z, down, 1 if again else n))
                if again:
                    self.command("G10 L20 P0 Z0")
                if lift and not again and found[-1] + lift < TOP:
                    z = found[-1] + lift
                    self.move(f"G91 G0 Z{lift:g}", z=z)
                    self.command("G90")
                else:
                    z = TOP
                    self.to_top()
            self.command("M494.2")
        except Missed:
            raise
        except Stopped:
            self.stopping = False
            if moving:
                self.halt()
                raise Trouble("you pressed Stop. The Z1 is in alarm now: unlock and home it from Studio") from None
            self.command("M490.2")                 # it was only waiting, so there's no need for an alarm
            self.command("M494.2")
            raise Missed("you pressed Stop. The head is at the top") from None
        except Trouble as e:
            self.halt()
            raise Trouble(f"{e}. The Z1 was sent the stop signal. Look at it before doing anything else, then unlock and "
                          "home it from Studio") from None
        *heights, last = found
        return [0.0] + [h - last for h in heights[1:]], last - heights[0]


if __name__ == "__main__":
    where = sys.argv[1] if len(sys.argv) > 1 else find()
    print("Z1 at", where)
    if where:
        z1 = Z1(where)
        print("state {}, machine {}, work {}, tool {}, spindle {}".format(*z1.status()))
        z1.close()
