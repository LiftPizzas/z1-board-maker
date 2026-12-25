"""Reads and writes Makera Studio projects (.mks). The format is described in README.md."""
import copy
import datetime
import json
import os
import random
import string
import struct
import zipfile

import numpy as np

COLOURS = ["#2275fc", "#0dcc53", "#fd2e2e", "#a94fff", "#ff9a1f", "#12b8c4", "#e0408a", "#8a8f1c"]
POCKET, CONTOUR = 0, 1         # "type" of a toolpath


class MksError(Exception):
    pass


# ---------------------------------------------------------------- reading

class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def raw(self, n):
        v = self.data[self.at:self.at + n]
        if len(v) != n:
            raise MksError("the project's 3D scene ends early")
        self.at += n
        return v

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def text(self):
        n = self.u32()
        if n > 1000:
            raise MksError("the project's 3D scene has something this app doesn't know")
        return self.raw(n).decode("utf-8", "replace")


def read_scene(data):
    """Every mesh in makera.bin as {uuid: (name, matrix, blocks)}."""
    r, out = Reader(data), {}
    if r.text() != "scene_v3":
        raise MksError("unknown project version")

    def node(depth):
        name, uid = r.text(), r.text()
        matrix = np.frombuffer(r.raw(64), "<f4").reshape(4, 4)
        mesh, children, _ = r.u32(), r.u32(), r.u32()
        toolpaths = r.u32() if depth == 0 else 0
        r.raw(18)
        if mesh == 1:
            r.u32()
            blocks = [r.raw(r.u32()) for _ in range(4)]
            while n := r.u32():
                blocks.append(r.raw(n))
            r.raw(1)
            r.text()
            r.raw(24)
            r.u32()
            out[uid] = (name, matrix, blocks)
        for _ in range(children + toolpaths):
            node(depth + 1)

    for _ in range(r.u32()):
        node(0)
    return out


def read_project(path):
    try:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("makera.prj").decode("utf-8", "replace"))["project"]
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        raise MksError(f"not a Makera Studio project ({e})")


def first_side(project):
    sides = project["lstCoordinate"]
    return sides["0"] if isinstance(sides, dict) else sides[0]


def read_job(path):
    """The calculated toolpaths of a project, in the same form as makeprobe.read_job."""
    project = read_project(path)
    paths = sorted(first_side(project)["path"], key=lambda p: p.get("pathOrder", 0))
    ready = [p for p in paths if p.get("gcodemeshuuidmap") and p.get("showstate", True)]
    if not ready:
        raise MksError("no toolpaths calculated in this project yet; calculate them in Makera Studio and save")
    with zipfile.ZipFile(path) as z:
        scene = read_scene(z.read("makera.bin"))
    items = []
    for p in ready:
        items.append(("name", p["pathName"]))
        for uid in sum(p["gcodemeshuuidmap"].values(), []):
            if uid not in scene:
                continue
            _, m, blocks = scene[uid]
            pts = np.frombuffer(blocks[0], "<f4").reshape(-1, 3).astype(float) @ m[:3, :3] + m[3, :3]
            items += follow(pts.reshape(-1, 2, 3))
    stock = project["stStockInfo"]
    tools = [t for p in ready for t in p["tools"]]
    header = [";@MKR|BEGIN", ";@MKR|SCHEMA|v=1.0.0", ";@MKR|MACHINE|id=Z1|name=Makera Z1",
              f";@MKR|STOCK|id=cuboid|length={stock['length']:g}|width={stock['width']:g}|height={stock['height']:g}",
              f";@MKR|ORIGIN|id=0|type_name=topFrontLeft|x={-stock['length'] / 2:g}|y={-stock['width'] / 2:g}"
              f"|z={stock['height'] / 2:g}",
              ";@MKR|CAM|id=MakeraStudio|name=MakeraStudio", ";@MKR|UNIT|value=mm", ";@MKR|MAXFEEDRATE|value=1200"]
    header += [f";@MKR|TOOL|number={t['toolNumber']}|name={t['toolName']}|diameter={t['diameter']:g}" for t in tools[:1]]
    return header + [";@MKR|TIME|seconds=0", ";@MKR|END"], items


def follow(segments):
    """Turn a toolpath's line segments into cuts and drilled holes."""
    items, line, down = [], [], None
    for a, b in segments:
        sideways = np.hypot(*(b[:2] - a[:2])) > 1e-4
        cutting = min(a[2], b[2]) < 0 and max(a[2], b[2]) <= 1e-3
        if sideways and cutting:
            if line and np.hypot(*(a[:2] - line[-1])) > 1e-3:
                items.append(("path", line))
                line = []
            if not line:
                line = [tuple(a[:2])]
            line.append(tuple(b[:2]))
            down = None
        else:
            if line and (sideways or b[2] > a[2]):
                items.append(("path", line))
                line = []
            if not sideways and b[2] < 0 and b[2] < a[2]:
                down = tuple(b[:2])
            elif down and (sideways or b[2] > 0):
                items.append(("hole", down))
                down = None
    if line:
        items.append(("path", line))
    if down:
        items.append(("hole", down))
    return [(k, [(float(x), float(y)) for x, y in v] if k == "path" else (float(v[0]), float(v[1]))) for k, v in items]


def summary(path):
    """What the layout needs from a project: stock, cutter and tab sizes (missing ones left out)."""
    project = read_project(path)
    stock = project["stStockInfo"]
    out = {"width": stock["length"], "height": stock["width"], "thickness": stock["height"]}
    out["pocket"] = any(p["type"] == POCKET for p in first_side(project)["path"])
    contour = next((p for p in first_side(project)["path"] if p["type"] == CONTOUR and p["tools"]), None)
    if contour:
        out["tool"] = contour["tools"][0]["diameter"]
        out["tool_name"] = contour["tools"][0]["toolName"]
        tab = contour.get("tab") or {}
        if tab.get("supportTabs") and tab.get("tabsAutoNums"):
            out["tabs"] = (tab["tabsAutoNums"], tab["tabsWidth"], tab["tabsHeight"])
    return out


# ---------------------------------------------------------------- writing

def new_uuid():
    pick = lambda n: "".join(random.choices(string.ascii_letters + string.digits, k=n))
    return "-".join(pick(n) for n in (8, 4, 4, 4, 12))


def text(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def node(name, uid, matrix, kind, children, flags, body=b"", toolpaths=None):
    """One item of the scene. Only the top one (the coordinate system) counts its toolpaths."""
    is_layer = name == "svg file"
    out = text(name) + text(uid) + np.asarray(matrix, "<f4").tobytes() + struct.pack("<III", kind, len(children), flags)
    if toolpaths is not None:
        out += struct.pack("<I", toolpaths)
    out += b"\1" + bytes(4) + bytes([is_layer]) + bytes(4) + b"\xff" * 4 + bytes(4)
    return out + body + b"".join(children)


def mesh_body(blocks, material, colour):
    out = struct.pack("<I", 1)
    for b in blocks:
        out += struct.pack("<I", len(b)) + b
    return out + bytes(5) + text(material) + np.array(colour * 2, "<f4").tobytes() + bytes(4)


def place(x, y, z=0.0):
    m = np.eye(4)
    m[3, :3] = x, y, z
    return m


def line_mesh(points, colour):
    """A closed outline, stored as a list of separate segments."""
    ends = np.vstack([points, points[:1]])
    pts = np.repeat(ends, 2, axis=0)[1:-1]
    n = len(pts)
    pts = np.column_stack([pts, np.zeros(n)])
    fill = lambda v: np.tile(np.array(v, "<f4"), (n, 1)).tobytes()
    return mesh_body([pts.astype("<f4").tobytes(), fill([0, 1, 0]), fill([0, 0]), fill([1, 0, 0]),
                      np.arange(n, dtype="<u4").tobytes()], "MeshInstanceLineMaterial", colour)


def tab_mesh(length):
    """The little crossed square Studio draws for a tab."""
    h = length / 2
    a, b, c, d = (-h, -h, 0), (-h, h, 0), (h, h, 0), (h, -h, 0)
    square = [a, b, b, c, c, d, d, a, a, c, b, d]      # the four sides and both diagonals
    n = len(square)
    fill = lambda *v: np.tile(np.array(v, "<f4"), (n, 1)).tobytes()
    return mesh_body([np.array(square, "<f4").tobytes(), fill(1, 0, 0), fill(1, 0), b"",
                      np.arange(n, dtype="<u4").tobytes()],
                     "MeshPhongMaterial", [1.0, 1.0, 1.0])


def write_project(path, template, layers, stock, picture=None):
    """Write a project using the material, tools and cut settings of the `template` project.

    layers: [{"name", "outer": [(points, tabs)], "inner": [points]}] with tabs [(x, y, start, end)], where
            start and end are the straight bit of outline the tab is on; plus tab_width and tab_height.
    stock:  (width, height) of the workpiece.
    """
    if os.path.exists(path) and os.path.samefile(path, template):
        raise MksError("that would overwrite the project the settings came from; pick another name")
    project = copy.deepcopy(read_project(template))
    side = first_side(project)
    pocket = next((p for p in side["path"] if p["type"] == POCKET), None)
    contour = next((p for p in side["path"] if p["type"] == CONTOUR and p["tools"]), None)
    if contour is None:
        raise MksError("the project the settings come from has no 2D Contour toolpath to copy")

    base_layer = new_uuid()
    images = [{"activeState": True, "color": "#8038fa", "id": 0, "list_meshes_uuids": [base_layer],
               "name": "Layer0", "showState": True, "type": 1}]
    nodes = [node("Layer0", base_layer, np.eye(4), 0, [], 256)]
    outers, inners, tab_list = [], [], []
    for i, layer in enumerate(layers):
        hexed = COLOURS[i % len(COLOURS)]
        colour = [int(hexed[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        shapes = []
        for points, tabs in layer["outer"]:
            uid, marks = new_uuid(), []
            for x, y, a, b in tabs:
                mark = new_uuid()
                marks.append(node(mark, mark, place(x, y), 1, [], 64, tab_mesh(layer["tab_width"])))
                d = np.subtract(b, a) / max(np.hypot(*np.subtract(b, a)), 1e-9)
                tab_list.append({
                    "distancenum": 0, "idmesh": mark, "intersect_pointx": x, "intersect_pointy": y,
                    "intersect_pointz": 0, "length": layer["tab_width"], "lineseg_endx": b[0], "lineseg_endy": b[1],
                    "lineseg_endz": 0, "lineseg_startx": a[0], "lineseg_starty": a[1], "lineseg_startz": 0,
                    "mesh_uuid": uid, "normalx": d[0], "normaly": d[1], "normalz": 0, "positionx": x, "positiony": y,
                    "positionz": 0, "shape": 0, "type": 0, "width": layer["tab_height"]})
            shapes.append(node("SvgShape", uid, np.eye(4), 1, marks, 2, line_mesh(points, colour)))
            outers.append(uid)
        for points in layer["inner"]:
            uid = new_uuid()
            shapes.append(node("SvgShape", uid, np.eye(4), 1, [], 2, line_mesh(points, colour)))
            if layer.get("cut", True):
                inners.append(uid)
        uid = new_uuid()
        nodes.append(node("svg file", uid, np.eye(4), 0, shapes, 256))
        images.append({"activeState": False, "color": hexed, "id": i + 1, "list_meshes_uuids": [uid],
                       "name": layer["name"] + "--svg file", "showState": True, "type": 1})

    def reset(p, meshes, order):
        p.update(emPathState=0, gcodemeshuuidmap={}, processingTime=0, selectedmeshes=meshes,
                 nSelectObjCount=len(meshes), pathOrder=order)
        return p

    paths = []
    if pocket and inners:
        paths.append(reset(pocket, inners, len(paths)))
    paths.append(reset(contour, outers, len(paths)))
    contour["support_tab_list"], contour["supportmeshesuuid"] = tab_list, []
    if tab_list:
        first = next(l for l in layers if any(t for _, t in l["outer"]))
        most = max(len(t) for l in layers for _, t in l["outer"])
        contour["tab"] = {**contour["tab"], "supportTabs": 2, "tabsLayout": 1, "tabsAutoNums": most,
                          "tabsWidth": first["tab_width"], "tabsHeight": first["tab_height"]}
    side.update(images=images, path=paths, uuid=new_uuid(), active=True)
    project["lstCoordinate"] = {"0": side}
    project["stStockInfo"].update(length=stock[0], width=stock[1])
    project["strProjectName"] = os.path.splitext(os.path.basename(path))[0]
    project["nSaveDate"] = int(datetime.date.today().strftime("%Y%m%d"))

    zero = place(-stock[0] / 2, -stock[1] / 2, project["stStockInfo"]["height"] / 2)
    scene = text("scene_v3") + struct.pack("<I", 1) + node("Coordinate0", side["uuid"], zero, 0, nodes, 8, toolpaths=0)
    scene += text("group") + bytes(4)
    with zipfile.ZipFile(template) as z:
        picture = picture or z.read("prjImg.png")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("makera", b"")
        z.writestr("makera.bin", scene)
        z.writestr("makera.prj", json.dumps({"project": project}, indent=4).replace("\n", "\r\n") + "\r\n")
        z.writestr("prjImg.png", picture)
