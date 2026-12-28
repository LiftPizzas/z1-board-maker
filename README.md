# Board maker for the Makera Z1

Plans a board for the Makera Z1 CNC: arranges your SVG parts on a workpiece, picks bed holes for the screws or clamps,
adds tabs, and saves one SVG or a Makera Studio project (`.mks`). It can also turn a finished job into a "laser trace",
which follows the cutter's path with the probe's laser pointer so you can see where it will cut. It can also cut single
lines out of a job, and probe a workpiece that isn't flat so that a job follows its surface.

![The board layout tab](screenshot.png)

**Unofficial, and use at your own risk.** This isn't made or supported by Makera. The `.mks` format was worked out by
looking at saved projects, so a Makera Studio update could break it. Check every project in Makera Studio, and keep a
hand near the stop button the first time you run a trace. It was made for a Z1 with the standard MDF bed; the commands
in a trace come from the Z1's firmware and may do something else on other machines.

## Getting it
Windows: download `boardmaker.exe` from this repository's Releases page. Or run it from source with Python 3.12 or newer:

    pip install -r requirements.txt
    python boardmaker.py

`build.ps1` makes the exe. Settings and the parts list are kept in `boardmaker settings.json`, next to the program.

## Board layout
1. Open an `.mks` project cut from the same material. It fills in the workpiece size, cutter and tabs, and saving an
   `.mks` later copies its material, tools, depths and speeds. (An `.nc` only fills in the size and cutter.)
2. Set the workpiece size and add SVG parts, with a quantity and tabs for each. Files can be dragged in.
3. **Arrange**, then save an SVG or an `.mks`.

- Holding the workpiece down comes first, then fitting every part, then leaving the biggest strip uncut, with no cut
  far from a screw or clamp.
- Between two parts it leaves two cutter widths plus "Material left between cuts": the strip the tabs hold on to.
  Tabs go on straight edges with solid material behind them.
- Blue holes in the picture can be used, grey ones can't. The purple circle is the tool setter; parts stay off it.
  A workpiece big enough to cover it is taken to have a 1" square cut out of that corner ("Tool setter cut-out").
  An `.mks` can only hold a rectangular workpiece, so Makera Studio doesn't show the cut-out.
- The orange dashed line is as far as the centre of the cutter can go. Parts stay far enough inside it to be cut
  all the way round, so a 200 mm workpiece can't be used right up to its right-hand edge.
- An SVG with several separate outlines counts as several pieces. Text has to be converted to paths first.

Zero is the anchor (the inside corner of the front-left L-bracket) in the SVG: the page's bottom-left corner. In the
`.mks` it is the workpiece's front-left corner, the same place unless "Corner, from the anchor" isn't 0, 0.
In Makera Studio the toolpaths of a saved `.mks` still have to be calculated: one 2D Pocket for the shapes inside
parts, one 2D Contour with tabs for the outlines. Screw holes are there as shapes, with no toolpath.

## Checking the tool
The Z1 can't tell which tool is in; it only remembers what it was last told. So every job saved here starts by stopping
at the tool change position. Change the tool, or check that it's the right one, and press the main button (or confirm
it in Studio). The machine then measures it.

## Laser trace
Turns a job (`.nc`, or an `.mks` with calculated toolpaths) into an `.nc` that follows the cutter's path with the
probe laser. `makeprobe.bat` does the same without a window: run it for the newest job Makera Studio exported, or drag
`.nc` files onto it; those traces go in `traces\`. Options are listed at the top of `makeprobe.py`.

In the window, click a path or drag a rectangle to leave paths out. Dragging down the screen takes only paths fully
inside the rectangle; dragging up also takes the ones it touches.

The laser follows the centre of the cutter, so the cut reaches half the cutter's diameter further out.
Each line is traced once, however many depth passes it has, and the laser is off between cuts. It points at the start
of each path for 3 seconds before following it, so you have time to find it; a checkbox turns that off.

## Cut lines
Makera Studio only cuts closed loops. This tab takes single lines out of a job (`.nc`) and saves a new job that cuts
each one back and forth: down a step, across, down a step, back, until it's at full depth. Draw the shape in Studio so
that one of its sides runs where you want the cut, calculate and export it, then click that side here.

A line keeps the job's zero, depth steps, tabs, feeds, cutter and spindle speed. Corners split a path into lines; a
smooth curve counts as one. Each line is finished before the next one starts. Lines are cut as wide as the cutter, with
material on both sides, which can be harder on the cutter than the last passes of a loop. Check the depth step it shows
before running it: a finishing cut taken from a job goes down in as few steps as it did there.

## Probe
For a workpiece that isn't quite flat, or has a shape that Makera Studio's automatic levelling would miss. You choose
where to probe, and it makes a copy of a job (`.nc`) that goes up and down with the surface.

1. Open the job and click at least 3 points on solid material, near the corners of the cuts. It warns you if they cover
   less than half of the cuts' length or width.
2. Set the X/Y zero the cutting job will have, and press Measure. Board maker runs the Z1 over WiFi: it stops for you to
   put the probe in, the laser shows each point, and the probe goes down when you press the machine's main button or
   Continue. Stay at the machine. Makera Studio may be connected, but don't use its controls meanwhile. Point 1 is probed
   again at the end, which sets Z zero there and shows whether anything moved.
   Without the wait at every point, you can choose how far it goes up in between: a low lift is much quicker on a flat
   sheet, but the probe has to clear everything on the way, screws and clamps included. It then looks for the surface
   down to 10 mm below the last point, and stops if it isn't there.
   Without the WiFi connection, save the probe job instead, run it from Makera Studio and read the heights. They come
   from Studio's log, so Studio has to be on the same computer.
3. The picture then shows the surface in colors, or black to white, so an odd reading is easy to see.
4. Save the new job and run it with Z probe and automatic levelling turned off in Studio, without setting Z zero again.

The surface passes through every point and bends as little as it can in between. Outside the points it's a guess, so
probe near the corners of the cuts. Points nearly in a line can't show a tilt across it, so it's taken as level that
way. The job isn't saved if the surface goes far beyond the heights that were measured. Every
height in the job moves with it, so a cut that goes right through the workpiece goes less deep where the surface is high
and deeper into the bed where it's low, compared with the original.

## How the Z1 does it
From Makera's firmware source (github.com/MakeraInc/MakeraZ1Firmware) and a "scan margins" log:

- `T0 M6` stops for the probe to be put in, waits for the main button (state `Tool`; `M490.2` does the same over WiFi)
  and calibrates it. It ends with the laser off. It does nothing if the machine thinks tool 0 is in.
- `M494.1` laser on, `M494.2` off. `M494.0` (what scan margins uses) is also on, but starts a 300 s timer that
  switches it off. If that timer is already running from a margin scan, it still fires, so the trace
  re-sends `M494.1` as it goes.
- The laser commands act at once, without waiting for queued moves, hence the `M400` before them.
- `M490.1` is the wait used for manual tool changes, ended by a short press of the main button. It doesn't hold
  up a playing file by itself; the `M495 X Y P1` ("go to path origin") after it does.
- `M495 X Y O F` (probe a point) always goes up to the clearance height first. `G38.2` doesn't, but replies to a
  playing job's lines are thrown away, so its reading never reaches Studio's log. `buffer G38.2 …` runs before the
  job's next line and does get its reply through.
- `T1 M6` does nothing, not even measure, if the machine thinks tool 1 is in. Studio's tool question can tell it so
  (`M493.2 T1`) for a cutter that was never measured. `M493.2 T-1` makes it forget.
- `M600` (pause) is no use here: the main button does nothing in that state, only Resume in the software.
- `G53 G0 Z-3` is the clearance height from the machine's config. X/Y maximum is 1200 mm/min.

Not supported (it stops with an error): 4th axis jobs, G91, canned drill cycles, jobs that set their own origin.

## The bed
Hole positions are in `shapes.py` (`Z1_BED`), in mm from the anchor. 36 holes have an M5 thread underneath and can take
screws; 3 of those hold the L-brackets. The tool setter is at 181, 181. The positions were measured from a community
CAD drawing of the bed, so check them against your own machine before relying on them. On the author's Z1
the plate is 206 mm square with its front-left corner at -15, -15, the bottom left dowel hole is at 5, 5, and the soft
limits are -10, -10 to 189, 192.

If yours differ, press **Machine…** to enter an origin offset (it moves the plate, holes and L-brackets) and your soft
limits. They're saved in `machine.txt` next to the program, which can also be edited by hand while it's closed.

## .mks files
A zip of `makera` (empty), `makera.prj` (JSON: stock, tools, toolpath settings, tabs), `prjImg.png` (thumbnail) and
`makera.bin` (the shapes). `mks.py` reads and writes them. In `makera.bin`, strings and blocks start with a u32 length:

- `"scene_v3"`, u32 number of coordinate systems, those nodes, then `"group"`, u32 0.
- Node: name, id, 4x4 f32 matrix, u32 type (1 = mesh), u32 children, u32 flags, (top nodes only) u32 toolpaths,
  18 bytes, the mesh if it is one, then the children.
- Mesh: u32 1, then blocks for positions, normals, uv, one more, and indices; 5 zero bytes; material; 6 x f32 colour;
  u32 0. Outlines are pairs of points, one pair per line. Toolpaths have an extra block and are the same kind of pairs.
- A toolpath with `emPathState` 0 and an empty `gcodemeshuuidmap` counts as not calculated yet.

## Libraries
The exe includes Python, NumPy, SciPy and Qt for Python (PySide6, used under the LGPL). `build.ps1` rebuilds it with
other versions of them.

## Licence
MIT; see `LICENSE`.
