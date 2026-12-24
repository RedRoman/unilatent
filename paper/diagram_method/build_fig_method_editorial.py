#!/usr/bin/env python3
"""Build UniLatent's method figure and its editable PowerPoint layout.

Run with Python 3.9+ from any directory. The only inputs are the three original
PNGs in assets/ beside this file. Geometry is specified once, in viewBox units.
The SVG preserves the full artwork. The PowerPoint exporter accepts only native
rectangles, ellipses, text and straight connectors, projected from the same scene.
"""

import base64
from collections import Counter, defaultdict
import json
from math import cos, hypot, pi, sin
from pathlib import Path
import re
from statistics import median
import struct
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 960, 470
PT = 6.75 * 72 / WIDTH
SLIDE_WIDTH_IN = 13.333
SLIDE_PT = SLIDE_WIDTH_IN * 72 / WIDTH
FACE = "Times New Roman"
FONT = f'"{FACE}", Times, Georgia, serif'
BODY, HEADING, SCRIPT = 13.5, 14.5, 10.5
WHITE, PAPER, INK = "#FFFFFF", "#F8F9FB", "#1A202C"
SLATE, RULE, TAG = "#334155", "#CBD5E1", "#EDF1F7"
INDIGO, BLUE, MID = "#364980", "#EAEFF8", "#6C7DA8"
SAGE, MINT = "#3D7A68", "#EBF4F0"
BRICK, ROSE, FLAME = "#A84A3E", "#F6EAE8", "#B8532F"
GRAFT, OPTIONAL, TRAIN = "#5A6D94", [4, 2.8], [4.5, 3]
ASSETS = ("src3d_beach", "src2d_balloons", "ours_u_comp")


def num(value):
    """Keep coordinates compact and identical in the two serializations."""
    value = round(value, 4)
    return int(value) if value == int(value) else value


def box(x, y, w, h):
    return dict(x=num(x), y=num(y), w=num(w), h=num(h))


def extent(points):
    xs, ys = zip(*points)
    return box(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def load_assets():
    assets = {}
    for key in ASSETS:
        path = HERE / "assets" / (key + ".png")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or data[12:16] != b"IHDR":
            raise ValueError(f"Invalid PNG header: {path}")
        w, h = struct.unpack(">II", data[16:24])
        assets[key] = {
            "file": path.relative_to(HERE).as_posix(), "width": w, "height": h,
            "data_uri": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
        }
    return assets


# Text lines mix normal strings with these explicitly styled editable runs.
def var(text, bold=False, dx=0):
    return dict(text=text, italic=True, bold=bold or text in ("U", "B"), dx=dx)


def sub(text):
    return dict(text=text, script="sub", size=SCRIPT,
                offset=2.8, italic=False, bold=False)


def sup(text):
    return dict(text=text, script="sup", size=SCRIPT, offset=-4.5, italic=False, bold=False)


def indexed(symbol, index):
    return [var(symbol), sub(index)]


class Scene:
    """Flat paint order, with named groups for selecting related native objects."""

    def __init__(self):
        self.assets = load_assets()
        self.shapes = []
        self.group = "canvas"
        self.counts = Counter()

    def add(self, kind, name, **attrs):
        key = self.group + "-" + (name or kind)
        self.counts[key] += 1
        ident = key if self.counts[key] == 1 else f"{key}-{self.counts[key]}"
        self.shapes.append(dict(id=ident, group=self.group, type=kind, **attrs))

    def rect(self, x, y, w, h, fill, stroke=None, sw=0, r=0, dash=None, name=None):
        # Frame arguments are OUTER painted bounds, even for centered SVG strokes.
        i = sw / 2
        self.add("rect", name, **box(x+i, y+i, w-sw, h-sw), fill=fill, stroke=stroke,
                 stroke_width=sw, radius=r, dash=dash,
                 geometry="roundRect" if r else "rect")

    def dot(self, x, y, r, fill, stroke=None, sw=0, name=None):
        self.add("ellipse", name, **box(x-r, y-r, 2*r, 2*r), geometry="ellipse",
                 fill=fill, stroke=stroke, stroke_width=sw)

    def path(self, commands, fill=None, stroke=None, sw=0, name=None,
             opacity=1, cap="round", dash=None):
        cmds = [[op, *map(num, coords)] for op, *coords in commands]
        points = [(x, y) for _, *pts in cmds for x, y in zip(pts[::2], pts[1::2])]
        self.add("path", name, **extent(points), geometry="custGeom", commands=cmds,
                 fill=fill, fill_opacity=opacity, stroke=stroke, stroke_width=sw,
                 dash=dash, line_cap=cap, line_join="round")

    def polygon(self, points, fill, stroke=None, sw=0, name=None, opacity=1):
        self.path([("M", *points[0]), *(("L", *p) for p in points[1:]), ("Z",)],
                  fill, stroke, sw, name, opacity)

    def line(self, x1, y1, x2, y2, color=RULE, sw=.8, dash=None, name=None):
        pts = [[num(x1), num(y1)], [num(x2), num(y2)]]
        self.add("line", name, **extent(pts), geometry="line", points=pts,
                 stroke=color, stroke_width=sw, dash=dash, line_cap="butt")

    def arrow(self, points, style="flow", head=5, both=False, name=None, radius=0):
        color, sw, dash = {"flow": (INK, 1.35, None), "graft": (GRAFT, 1.2, OPTIONAL),
                           "train": (BRICK, 1.2, TRAIN)}[style]
        pts = [[num(x), num(y)] for x, y in points]
        geom = "line" if len(pts) == 2 else f"bentConnector{len(pts)-1}"
        self.add("connector", name or style, **extent(pts), geometry=geom, points=pts,
                 stroke=color, stroke_width=sw, dash=dash, line_cap="butt",
                 line_join="round", radius=radius, start_arrow="triangle" if both else None,
                 end_arrow="triangle", arrow_length=head, arrow_width=num(head*1.04))

    def text(self, cx, baseline, width, parts, size=BODY, color=INK, bold=False,
             tracking=0, name=None, line=None):
        """One editable label. A named SVG line may have several anchored labels."""
        runs = []
        for part in ([parts] if isinstance(parts, str) else parts):
            run = dict(size=size, bold=bold, italic=False, offset=0)
            run.update({"text": part} if isinstance(part, str) else part)
            runs.append(run)
        # Times New Roman hhea metrics, including any shifted script runs.
        top = min(r["offset"] - 1825/2048*r["size"] for r in runs)
        bottom = max(r["offset"] + 443/2048*r["size"] for r in runs)
        self.add("text", name, **box(cx-width/2, baseline+top, width, bottom-top),
                 text="".join(r["text"] for r in runs), runs=runs, anchor_x=cx,
                 baseline_y=baseline, font_size=size, color=color, bold=bold,
                 tracking=tracking, line=self.group+"-"+line if line else None)

    def photo(self, key, x, y, w, h, name):
        src = self.assets[key]
        scale = max(w/src["width"], h/src["height"])
        dx = round(50000 * (1 - w / (src["width"] * scale)))
        dy = round(50000 * (1 - h / (src["height"] * scale)))
        self.add("image", name, **box(x, y, w, h), asset=key, geometry="roundRect",
                 radius=3, fit="cover", crop=dict(l=dx, t=dy, r=dx, b=dy),
                 stroke=INK, stroke_width=1)

    def artwork(self):
        """Full scene for the SVG. The native layout has its own narrower schema."""
        return {
            "background": WHITE,
            "sections": {
                "inference": ["pipeline", "source-inputs", "source-interface", "encoder",
                              "encoder-residual", "canonical-space", "decoder",
                              "target-interface", "target-routing", "downstream"],
                "phase-alignment": ["card-a", "temporal-alignment", "graft-comparison"],
                "substrate": ["card-b", "matrix-folding", "spatiotemporal-substrate"],
                "training": ["card-c", "anchor-tuples", "spectral-pullback", "perceptual-training"],
                "keys": ["legend"],
            },
            "assets": self.assets, "shapes": self.shapes,
        }


def svg_node(parent, tag, **attrs):
    values = {k.replace("_", "-"): str(num(v) if isinstance(v, float) else v)
              for k, v in attrs.items() if v is not None}
    return ET.SubElement(parent, tag, values)


def path_data(commands):
    return " ".join(" ".join(map(str, cmd)) for cmd in commands)


def svg_connector(parent, shape, paint):
    """Trim the shaft inside each filled head so there is no projecting stub."""
    pts = list(shape["points"])
    for idx, near, arrow in ((0, 1, "start_arrow"), (-1, -2, "end_arrow")):
        if not shape[arrow]:
            continue
        x, y = pts[idx]
        dx, dy = x - pts[near][0], y - pts[near][1]
        length = hypot(dx, dy)
        ux, uy = dx/length, dy/length
        a, b = shape["arrow_length"], shape["arrow_width"]/2
        bx, by = x-a*ux, y-a*uy
        pts[idx] = [num(bx+ux*.55), num(by+uy*.55)]
        coords = [(x, y), (bx-b*uy, by+b*ux), (bx+b*uy, by-b*ux)]
        svg_node(parent, "polygon", points=" ".join(f"{num(u)},{num(v)}" for u, v in coords),
                 fill=shape["stroke"])
    if not shape["radius"]:
        svg_node(parent, "polyline", points=" ".join(f"{x},{y}" for x, y in pts), **paint)
        return
    # Shorten each pair of orthogonal legs equally before rounding its elbow.
    commands = [("M", *pts[0])]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        before, after = (hypot(q[0]-b[0], q[1]-b[1]) for q in (a, c))
        r = min(shape["radius"], before/2, after/2)
        start = [num(b[i]+(a[i]-b[i])*r/before) for i in (0, 1)]
        end = [num(b[i]+(c[i]-b[i])*r/after) for i in (0, 1)]
        commands.extend([("L", *start), ("Q", *b, *end)])
    commands.append(("L", *pts[-1]))
    svg_node(parent, "path", d=path_data(commands), **paint)


def svg_text(parent, labels):
    """Keep equations contiguous and anchor related captions independently."""
    first = labels[0]
    node = svg_node(parent, "text", id=first["line"] or first["id"],
                    x=first["anchor_x"], y=first["baseline_y"], text_anchor="middle",
                    font_family=FONT, font_size=first["font_size"], fill=first["color"],
                    font_weight=700 if first["bold"] else 400,
                    aria_label=" ".join(s["text"] for s in labels))
    node.set("xml:space", "preserve")
    for label in labels:
        span = node
        if label["line"]:
            span = svg_node(node, "tspan", id=label["id"], x=label["anchor_x"],
                            y=label["baseline_y"], font_size=label["font_size"],
                            fill=label["color"], font_weight=700 if label["bold"] else 400)
        if label["tracking"]:
            span.set("letter-spacing", str(label["tracking"]))
        offset = 0
        for run in label["runs"]:
            attrs = {"dx": run["dx"]} if run.get("dx") else {}
            if run["italic"]:
                attrs["font_style"] = "italic"
            if run["bold"] != label["bold"]:
                attrs["font_weight"] = 700 if run["bold"] else 400
            if run["size"] != label["font_size"]:
                attrs["font_size"] = run["size"]
            if run["offset"] != offset:
                attrs["dy"] = num(run["offset"] - offset)
                offset = run["offset"]
            if len(label["runs"]) == 1 and not attrs:
                span.text = run["text"]
                continue
            part = svg_node(span, "tspan", **attrs)
            if run.get("script") and len(run["text"]) > 1:
                # One baseline shift per index. Keep its individual math glyphs
                # addressable without injecting spaces between them.
                for ch in run["text"]:
                    svg_node(part, "tspan").text = ch
            else:
                part.text = run["text"]


def as_svg(spec):
    root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg",
                              "viewBox": f"0 0 {WIDTH} {HEIGHT}", "width": str(WIDTH),
                              "height": str(HEIGHT), "font-family": FONT,
                              "style": "font-variant-numeric:lining-nums"})
    defs = svg_node(root, "defs")
    svg_node(root, "rect", width=WIDTH, height=HEIGHT, fill=spec["background"])
    groups = {}
    for section, members in spec["sections"].items():
        layer = svg_node(root, "g", id="section-"+section)
        for group in members:
            groups[group] = svg_node(layer, "g", id=group)
    lines = defaultdict(list)
    for s in spec["shapes"]:
        if s["type"] == "text":
            lines[s["line"] or s["id"]].append(s)
    for s in spec["shapes"]:
        parent = groups[s["group"]]
        kind, ident = s["type"], s["id"]
        if kind == "text":
            labels = lines[s["line"] or ident]
            if s is labels[-1]:
                svg_text(parent, labels)
            continue
        x, y, w, h = (s[k] for k in ("x", "y", "w", "h"))
        paint = dict(fill=s.get("fill") or "none")
        if s.get("stroke"):
            paint.update(stroke=s["stroke"], stroke_width=s["stroke_width"],
                         stroke_linecap=s.get("line_cap"), stroke_linejoin=s.get("line_join"))
        if s.get("dash"):
            paint["stroke_dasharray"] = " ".join(map(str, s["dash"]))
        if s.get("fill_opacity", 1) < 1:
            paint["fill_opacity"] = s["fill_opacity"]
        if kind == "rect":
            svg_node(parent, "rect", id=ident, x=x, y=y, width=w, height=h,
                     rx=s["radius"] or None, **paint)
        elif kind == "ellipse":
            svg_node(parent, "circle", id=ident, cx=x+w/2, cy=y+h/2, r=w/2, **paint)
        elif kind == "path":
            svg_node(parent, "path", id=ident, d=path_data(s["commands"]), **paint)
        elif kind == "line":
            (x1, y1), (x2, y2) = s["points"]
            svg_node(parent, "line", id=ident, x1=x1, y1=y1, x2=x2, y2=y2, **paint)
        elif kind == "connector":
            svg_connector(svg_node(parent, "g", id=ident), s, paint)
        elif kind == "image":
            frame = dict(x=x, y=y, width=w, height=h)
            clip = svg_node(defs, "clipPath", id=ident+"-clip", clipPathUnits="userSpaceOnUse")
            svg_node(clip, "rect", **frame, rx=s["radius"])
            svg_node(parent, "image", id=ident, **frame, clip_path=f"url(#{ident}-clip)",
                     preserveAspectRatio="xMidYMid slice", href=spec["assets"][s["asset"]]["data_uri"])
            svg_node(parent, "rect", **frame, rx=s["radius"], **paint)
        else:
            raise ValueError(kind)
    # Pretty-print without ever injecting spaces into the editable text runs.
    def indent(group, depth=0):
        if not len(group) or group.tag == "text":
            return
        group.text = "\n" + "  "*(depth+1)
        for child in group:
            indent(child, depth+1)
            child.tail = group.text
        group[-1].tail = "\n" + "  "*depth

    indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


# Reusable vector marks -------------------------------------------------------

def snowflake(s, cx, cy, size=13):
    """Six forked spokes in one SVG path, exported as editable line segments."""
    cmds = []
    radius = size / 2
    for i in range(6):
        a = i*pi/3 - pi/2
        ux, uy = cos(a)*radius, sin(a)*radius
        cmds.extend([("M", cx, cy), ("L", cx+ux, cy+uy)])
        for side in (-1, 1):
            cmds.extend([("M", cx+.54*ux, cy+.54*uy),
                         ("L", cx+.77*ux-side*.23*uy, cy+.77*uy+side*.23*ux)])
    s.path(cmds, stroke=INDIGO, sw=num(size*.083), name="snowflake")


def flame(s, cx, cy, size=14, background=WHITE):
    """A two-lobed flame with a small cutout matching the surface beneath."""
    def local(commands):
        return [(op, *(v*size/16 + (cx if i % 2 == 0 else cy)
                       for i, v in enumerate(coords))) for op, *coords in commands]

    s.path(local([("M", -1.3, -8), ("C", 2, -6.5, 3.2, -3.9, 2.6, -1.3),
                  ("C", 3.8, -1.8, 4.1, -3.1, 4.1, -3.7),
                  ("C", 8, 1.5, 5.5, 7.6, .1, 7.8),
                  ("C", -5.1, 7.8, -7.2, 2.7, -4.7, -1.5),
                  ("C", -4.5, -.1, -3.9, .6, -3.4, .9),
                  ("C", -4.1, -2.5, -.3, -4.4, -1.3, -8), ("Z",)]),
           fill=FLAME, name="flame")
    s.path(local([("M", .1, -.3), ("C", .6, 2, 3.4, 3.1, 1.9, 5.6),
                  ("C", .9, 7.3, -1.7, 6.8, -2.1, 5.1),
                  ("C", -2.6, 3.3, -.8, 2.4, .1, -.3), ("Z",)]),
           fill=background, name="flame-core")


def plus(s, cx, cy, r=7.6):
    s.dot(cx, cy, r, WHITE, INDIGO, 1.4, "residual")
    d = r*.55
    s.path([("M", cx-d, cy), ("L", cx+d, cy), ("M", cx, cy-d), ("L", cx, cy+d)],
           stroke=INDIGO, sw=1.45, name="plus")


def grid_face(s, a, b, d, cols, rows, fill, edge, grid, name):
    """Parallelogram with a projected regular grid on its two basis vectors."""
    def at(u, v):
        return tuple(a[k] + u*(b[k]-a[k]) + v*(d[k]-a[k]) for k in (0, 1))

    corners = (a, b, at(1, 1), d)
    s.polygon(corners, fill, name=name)
    cmds = []
    for i in range(1, cols):
        cmds.extend([("M", *at(i/cols, 0)), ("L", *at(i/cols, 1))])
    for i in range(1, rows):
        cmds.extend([("M", *at(0, i/rows)), ("L", *at(1, i/rows))])
    s.path(cmds, stroke=grid, sw=.64, cap="butt", name=name+"-mesh")
    s.polygon(corners, None, edge, .92, name+"-rim")


def cube(s, cx, cy, width):
    h, v = width/2, width*.205
    left, right = (cx-h, cy-v), (cx+h, cy-v)
    front, bottom = (cx, cy+v), (cx, cy+3*v)
    grid_face(s, front, left, bottom, 3, 3, "#A9B8D9", INDIGO, WHITE, "tensor-left")
    grid_face(s, front, right, bottom, 3, 3, MID, INDIGO, WHITE, "tensor-right")
    grid_face(s, (cx, cy-3*v), right, left, 3, 3, BLUE, INDIGO, MID, "tensor-top")


def lattice(s, cx, cy):
    """Three canonical planes with a shared sampling grid and five anchor nodes."""
    for j in (2, 1, 0):
        y = cy + 5.1*j
        points = [(cx, y-11), (cx+48, y), (cx, y+11), (cx-48, y)]
        s.polygon(points, ["#E1F1E9", "#B8DACB", "#91BFAC"][j],
                  SAGE, .92, "canonical-plane", opacity=.925)
        lines = []
        for i in range(1, 8):
            dx, dy = 48*i/8, 11*i/8
            for sign in (-1, 1):
                lines.extend([("M", cx+sign*dx, y-11+dy),
                              ("L", cx+sign*(dx-48), y+dy)])
        s.path(lines, stroke="#679E8A", sw=.58, cap="butt", name="plane-grid")
    for dx, dy in ((0, 0), (-24, 0), (24, 0), (0, -5.5), (0, 5.5)):
        s.dot(cx+dx, cy+dy, 2 if (dx or dy) else 2.5, SAGE, WHITE, .85, "anchor")


def phase_grid(s, x, y, width, reverse=False):
    """A short resampling stencil, reversed at the target interface."""
    a, b = (y+15, y) if reverse else (y, y+15)
    s.line(x-3, a, x+width+3, a, MID, .8)
    s.line(x-3, b, x+width+3, b, MID, .8)
    for i in range(3):
        left = x+i*width/3
        s.polygon([(left, b), (left+width/6, a), (left+width/3, b)], BLUE)
        s.path([("M", left, b), ("L", left+width/6, a), ("L", left+width/3, b)],
               stroke=MID, sw=1.2, name="phase-link")
    for n, row, fill in [(3, a, INDIGO), (4, b, MID)]:
        for i in range(n):
            cx = x+(i+(4-n)/2)*width/3
            s.rect(cx-2.35, row-3, 4.7, 6, fill, r=.5, name="phase-node")


def tier(s, x, y, w, h, label=None, dark=False, detail=1):
    """Show scale by mesh density in the pipeline, with full labels in card (b)."""
    fill, stroke, grid = (INDIGO, INDIGO, "#91A3CB") if dark else (BLUE, MID, "#A2B1CF")
    s.rect(x, y, w, h, fill, stroke, .85, 1.4, name="scale-bar")
    if label is None:
        s.line(x+.8, y+h/2, x+w-.8, y+h/2, grid, .6)
        for n in range(1, detail):
            u = x+w*n/detail
            s.line(u, y+.75, u, y+h-.75, grid, .6)
        return
    cell = min(6.5, h*.36)
    for side in (-1, 1):
        start = x if side == 1 else x+w
        for n in range(1, detail+1):
            u = start+side*cell*n
            s.line(u, y+.75, u, y+h-.75, grid, .6)
        s.line(start+side*.7, y+h/2, start+side*cell*detail, y+h/2, grid, .6)
    s.text(x+w/2, y+h/2+4.3, w-2*cell*detail-2, label, BODY,
           WHITE if dark else INDIGO, True, name="scale", line="tiers")


def steps(s, cx, cy, reverse=False):
    """Three truncated convolution blocks, viewed slightly from above."""
    for i in range(3):
        n = 2-i if reverse else i
        w, h = 10 + 3*n, 12 + 7*n
        x, y = cx+(i-1)*22-w/2-1.5, cy-h/2+1.5
        s.polygon([(x, y), (x+3, y-3), (x+w+3, y-3), (x+w, y)],
                  "#CFD9EE", GRAFT, .7, "trunk-top")
        s.polygon([(x+w, y), (x+w+3, y-3), (x+w+3, y+h-3), (x+w, y+h)],
                  "#96A8CB", GRAFT, .7, "trunk-side")
        grid_face(s, (x, y), (x+w, y), (x, y+h), 2, 2+n,
                  BLUE, GRAFT, "#A6B5D0", "trunk-block")


# Row 1 ---------------------------------------------------------------------

def inputs(s):
    s.group = "source-inputs"
    for step in (6, 3):
        s.rect(14+step, 43-step, 86, 48, BLUE if step == 6 else WHITE,
               SLATE, .9, 3, name="video-stack")
    s.photo("src3d_beach", 14, 43, 86, 48, "video-frame")
    s.text(57, 106, 86, "3D Clip", bold=True, line="captions")
    s.photo("src2d_balloons", 14, 119, 86, 48, "still-frame")
    s.text(57, 183, 86, "2D Still", bold=True, line="captions")
    s.rect(115, 41, 38, 21, WHITE, RULE, .75, 4, name="source-vae")
    snowflake(s, 124.5, 51.5, 12.5)
    s.text(142, 55, 17, indexed("E", "i"), BODY, INDIGO, line="latent")
    s.line(107, 66, 110, 66, INK, 1.35)
    s.line(110, 66, 110, 144, INK, 1.35)
    s.line(101, 144, 110, 144, INK, 1.35)
    s.dot(110, 96, 1.85, INK)
    s.arrow([(110, 96), (116, 96)], head=4.1, name="vae-to-latent")
    cube(s, 133, 96, 31.5)
    s.text(143.5, 132, 19, indexed("z", "i"), HEADING, line="latent")
    s.arrow([(150, 96), (164.5, 96)], name="latent-to-interface")
    s.arrow([(127, 114.5), (127, 198), (186, 198), (186, 183.5)],
            "graft", name="source-trunk")
    s.text(90, 202, 68, ["Trunk ", *indexed("h", "in")], BODY, GRAFT, line="latent")


def interface(s, target=False):
    x, w = (698, 94) if target else (166, 90)
    cx = x+w/2
    s.group = "target-interface" if target else "source-interface"
    s.rect(x, 34, w, 148, WHITE, INDIGO, 1, 5, name="frame")
    s.text(cx-5, 50, w-23, "Target" if target else "Source", HEADING, INDIGO, True,
           line="title")
    flame(s, x+w-11, 45.5, 13)
    symbol = indexed("O", "j") if target else indexed("I", "i")
    s.text(cx, 66, w-7, ["Interface ", *symbol], HEADING, INDIGO, True, line="title")
    s.line(x+8, 74, x+w-8, 74)
    s.text(cx, 89, w-7, "Phase Aligner" if target else "Phase Cores", line="phase-labels")
    phase_grid(s, cx-31, 99, 62, reverse=target)
    s.line(x+8, 125, x+w-8, 125)
    if target:
        steps(s, cx, 153, True)
    else:
        s.text(186, 143, 28, indexed("u", "lin"), line="phase-labels")
        s.text(186, 166, 28, indexed("h", "in"), BODY, GRAFT, line="phase-labels")
        s.arrow([(201, 139), (222, 139)], head=4.4, name="phase-output")
        s.arrow([(201, 162), (222, 162)], "graft", 4.4, name="concat-graft")
        for row in range(4):
            for col in range(2):
                s.rect(225+col*9.5, 133+row*9, 8.9, 8.4, [MID, INDIGO][col]
                       if row < 2 else ["#ACBBDC", "#8B9FC9"][col], name="concat")


def substrate(s, decode=False):
    cx, index, role = (633, "j", "dec") if decode else (323, "i", "enc")
    s.group = "decoder" if decode else "encoder"
    s.rect(cx-49, 38, 98, 116, BLUE, INDIGO, 1.3, 5, name="frame")
    s.text(cx, 55.5, 90, ["Frozen ", var("f", True), sub(role)], HEADING, INDIGO, True,
           line="weights")
    for i, (w, columns) in enumerate(((76, 14), (65, 10), (54, 6))):
        tier(s, cx-w/2, 65+i*19, w, 15, dark=i == 1, detail=columns)
    s.line(cx-39, 125, cx+39, 125, "#BDCAE3", .8)
    snowflake(s, cx-38, 139, 13)
    s.text(cx-21, 143, 21, indexed("W", "0"), line="weights")
    s.text(cx-5, 143, 8, "/", BODY, SLATE, line="weights")
    flame(s, cx+6.5, 138.5, 13.5, BLUE)
    s.text(cx+28, 143, 30, indexed("ΔW", index), line="weights")


def residual_route(s):
    s.group = "encoder-residual"
    s.arrow([(257, 96), (272.5, 96)], name="linear-to-encoder")
    s.dot(264, 96, 2.05, INK)
    s.arrow([(264, 98), (264, 178), (388, 178), (388, 105.4)], name="linear-skip")
    plus(s, 388, 96)
    s.arrow([(372.8, 96), (379.2, 96)], head=4.1, name="delta")
    s.text(385, 81, 23, [var("Δu")], line="terms")
    s.arrow([(396.7, 96), (412.6, 96)], name="to-canonical")
    s.text(404, 88, 14, [var("u")], BODY, SAGE, line="terms")
    s.text(323, 170, 40, indexed("u", "lin"), line="terms")
    # Two short zoom leaders stop on each side of the main frame's border.
    for x, tip in ((211, 211), (323, 338)):
        s.line(x, 186, x, 213, MID, .93, [2.3, 2.3], "zoom-leader")
        if x != tip:
            s.line(x, 217.5, x, 220, MID, .93, name="zoom-leader")
            s.line(x, 220, tip, 220, MID, .93, [2.3, 2.3], "zoom-leader")
        s.line(tip, 220 if x != tip else 217.5, tip, 224, MID, .93, [2.3, 2.3], "zoom-leader")
        s.polygon([(tip-2.7, 223.2), (tip+2.7, 223.2), (tip, 226.6)], INDIGO, name="zoom-tip")


def canonical(s):
    s.group = "canonical-space"
    s.rect(414, 26, 154, 178, MINT, SAGE, 1.2, 5, name="frame")
    s.text(491, 42, 146, ["Canonical Space ", var("U")], 15, SAGE, True, line="header")
    s.text(491, 56.5, 144, "Wan 2.1 · 8×, 4f", BODY, SLATE, line="header")
    lattice(s, 491, 72.4)
    # Leave italic overhang clearance beside the upright parentheses.
    s.text(491, 106.5, 144, [*indexed("T", "i→j"), " = ", *indexed("g", "j"),
                            "(", var("f", dx=3.5), sub("i"), "(", *indexed("z", "i"), "))"],
           13.5, SAGE, name="routing-equation")
    s.photo("ours_u_comp", 433, 114, 116, 56, "native-composite")
    s.line(505, 115, 477, 169, WHITE, .95, [3.5, 2.1], "mask-boundary")
    s.rect(437, 118, 19, 16, WHITE, SAGE, .7, 3, name="mask-badge")
    s.text(446.5, 130, 17, [var("M")], 13, SAGE, line="mask")
    s.text(491, 182.5, 146, ["Native ", var("U"), "-Blend"], BODY, SAGE, True, line="mask")
    s.text(491, 197.3, 146, [var("M"), "⊙", *indexed("u", "A"), " + (1−",
                            var("M", dx=.8), dict(text=")⊙", dx=1.8),
                            *indexed("u", "B")], BODY, name="blend-equation")
    s.arrow([(569, 96), (582.5, 96)], name="to-decoder")


def outputs(s):
    s.group = "target-routing"
    s.arrow([(683, 96), (696.5, 96)], name="to-interface")
    s.arrow([(793, 76), (812.5, 76)], name="to-target")
    # Leave O_j immediately beneath its tallest graft block. The returning
    # branch enters the lower-left face of the target latent independently.
    s.arrow([(723, 183.3), (723, 198), (738.5, 198)], "graft",
            name="symmetric-graft", radius=6)
    s.text(682, 202.3, 75, "Sym. Graft", BODY, GRAFT, line="tail-label")
    s.rect(740, 185.5, 55, 25, WHITE, GRAFT, 1, 5, OPTIONAL, "frozen-tail")
    snowflake(s, 750.5, 198, 12.5)
    s.text(775, 202.3, 33, [*indexed("E", "j"), sup("tail")], BODY, INDIGO,
           line="tail-label")
    s.arrow([(796.3, 198), (803, 198), (803, 101), (821, 101), (821, 89.2)],
            "graft", name="tail-to-target", radius=5)
    s.group = "downstream"
    cube(s, 832, 76, 33)
    s.text(832, 46, 36, indexed("ẑ", "j"), HEADING, line="latent")
    s.arrow([(850, 76), (860.5, 76)], head=4.6, name="to-preview")
    s.rect(885, 25, 40, 22, WHITE, RULE, .75, 4, name="decoder-badge")
    snowflake(s, 895, 36, 12.5)
    s.text(913, 39.5, 19, indexed("D", "j"), BODY, INDIGO, line="latent")
    s.photo("ours_u_comp", 862, 52, 86, 48, "decoded-preview")
    s.arrow([(832, 97.5), (832, 111.5)], name="to-frozen-models")
    for i, label in enumerate(("FlashDecoder", "1K Video SR", "Edit / 5B DiT")):
        y = 113+i*32
        s.rect(812, y, 136, 26, WHITE, RULE, .9, 4, name="frozen-model")
        snowflake(s, 835, y+13, 13)
        s.text(890, y+17.3, 93, label, line="models")


def inference(s):
    s.group = "pipeline"
    s.rect(4, 4, 952, 212, PAPER, SLATE, .95, 6, name="frame")
    s.rect(11, 9, 141, 21, TAG, r=10, name="tag")
    s.text(81.5, 24, 134, "Inference Pipeline", HEADING, SLATE, True)
    for x, right, letter, index in [(166, 397, "f", "i"), (583, 792, "g", "j")]:
        mid = (x+right)/2
        for start, end in ((x, mid-14), (right, mid+14)):
            s.path([("M", start, 24.5), ("L", start, 19.5), ("L", end, 19.5)],
                   stroke="#A6B3CF", sw=.85, name="route-bracket")
        s.text(mid, 23.7, 23, indexed(letter, index), HEADING, INDIGO, line="routes")
    inputs(s)
    interface(s)
    substrate(s)
    residual_route(s)
    canonical(s)
    substrate(s, True)
    interface(s, True)
    outputs(s)


# Row 2 ---------------------------------------------------------------------

def card(s, letter, x, width, heading):
    """A tab with square lower corners inside the exact 206 px painted frame."""
    fill, edge, sw = {
        "a": (BLUE, INDIGO, 1),
        "b": (INDIGO, INDIGO, 1.3),
        "c": (ROSE, BRICK, 1.05),
    }[letter]
    s.group = "card-" + letter
    # Leave white under the gaps in the dashed training outline.
    s.rect(x, 228, width, 206, WHITE, r=5, name="body")
    left, right, top, r = x+sw/2, x+width-sw/2, 228+sw/2, 5
    s.path([("M", left, 254), ("L", left, top+r),
            ("C", left, top+2.24, left+2.24, top, left+r, top),
            ("L", right-r, top), ("C", right-2.24, top, right, top+2.24, right, top+r),
            ("L", right, 254), ("Z",)], fill=fill, name="header-tab")
    s.rect(x, 228, width, 206, None, edge, sw, r, TRAIN if letter == "c" else None, "frame")
    s.text(x+width/2, 246, width-12, heading, 15.5,
           WHITE if letter == "b" else edge, True, name="heading")


def film_frame(s, x, index, selected):
    """A contact-sheet frame with perforated rails and a moving sun over water."""
    y, w, h = 279, 24 if index == 0 else 22, 18
    rail = INDIGO if selected else (SAGE if index == 0 else GRAFT)
    sky = ("#F5FAF8", "#F0F4FA", "#E7EFF9", "#DEEBF8", "#D8E6F6",
           "#DCE9F7", "#E4ECF8", "#EAF1F8", "#F0F4FA")[index]
    s.rect(x, y, w, h, sky, rail, 1.35, 1.05, name="source-frame")
    for dy in (0, h-3):
        s.rect(x+.8, y+dy+.05, w-1.6, 2.95, rail, r=.75, name="film-rail")
        for dx in (-9, -4, 1, 6):
            s.rect(x+w/2+dx, y+dy+.9, 3, 1.2, WHITE, r=.3, name="perforation")
    if index == 0:
        s.text(x+w/2, y+13.25, 21, [var("t"), dict(text="=0", dx=.85)], 13, SAGE,
               name="time-origin", line="source-track")
        return
    # A single scene moves through the strip. The local window is contiguous.
    cx = x+4.5+(index-1)*1.85
    cy = y+5.7+.17*(index-4.5)**2
    s.dot(cx, cy, 1.8, GRAFT if not selected else INDIGO, name="sun")
    s.rect(x+1.6, y+10, w-3.2, 4.65, "#A2C9C1" if selected else "#C2DAD7",
           name="water")
    s.line(x+1.6, y+10, x+w-1.6, y+10, SAGE, .6, name="horizon")
    s.line(cx-2.1, y+11.9, cx+2.1, y+11.9, WHITE, .85, name="reflection")
    s.line(cx-.9, y+13.4, cx+.9, y+13.4, WHITE, .65, name="reflection")


def temporal_alignment(s):
    s.group = "temporal-alignment"
    s.text(159, 269.8, 233, [var("Temporal: 17f → 4f (R=4 Ridge)", True)],
           13, SLATE, True, name="phase-rule")

    # Use two ellipses to abbreviate the 17-frame track without omitting any
    # samples inside the highlighted five-frame window.
    frames = (61, 87.5, 123, 147.5, 172, 196.5, 221, 256.5, 281)
    window = range(2, 7)
    left, right = frames[window[0]]-3.5, frames[window[-1]]+22+3.5
    top, bottom = 300.5, 321
    slot_x, slot_w, pitch = 63, 44, 49
    active = slot_x+2*pitch
    s.polygon([(left+2, top), (right-2, top), (active+slot_w, bottom), (active, bottom)],
              "#DAE4F5", name="window-fan")
    for i in range(len(window)+1):
        # Five equal bands taper directly into the third canonical slot.
        outer = i in (0, len(window))
        f = i/len(window)
        s.line(left+2+(right-left-4)*f, top, active+slot_w*f, bottom,
               GRAFT if outer else "#9AAED1", .95 if outer else .7, name="fan-ray")
    s.rect(left, 275.5, right-left, top-275.5, BLUE, INDIGO, 1.1, 3.2, name="window")
    s.text(35, 292.3, 45, "Src 17f", BODY, INDIGO, True, name="source", line="source-track")
    for i, x in enumerate(frames):
        film_frame(s, x, i, i in window)
    for x in (114.5, 251.5):
        for dx in (-2.7, 0, 2.7):
            s.dot(x+dx, 288, .78, GRAFT, name="ellipsis")
    s.text(112, 314, 39, [*indexed("K", "t"), f"={len(window)}"], BODY, INDIGO,
           name="window-size")
    s.line(130, 310, 139, 310, GRAFT, .85, name="window-leader")

    s.text(35, 334.3, 45, "Tgt 4f", BODY, INDIGO, True, name="target", line="target-track")
    phases = (("Still", "#D9EDE5", SAGE, "#2D6353"),
              ("Warm", "#D6DFF2", MID, INDIGO),
              ("Active", INDIGO, INDIGO, WHITE),
              ("End", "#E2E8EF", "#8796A8", SLATE))
    for i, (label, fill, edge, ink) in enumerate(phases):
        x = slot_x+i*pitch
        s.rect(x, bottom, slot_w, 18, fill, edge, 1, 2.3, name="target-slot")
        s.text(x+slot_w/2, 334.3, slot_w-2, label, 13, ink, True,
               name="phase-"+label.lower(), line="target-track")
    s.arrow([(258, 330), (278, 330)], head=5, name="phase-output")
    s.text(292, 333.5, 24, indexed("u", "lin"), HEADING, INDIGO,
           name="linear-output", line="target-track")
    s.line(15, 345, 303, 345, name="divider")


def stride_grid(s, x, fine):
    """Equal footprints make stride visible through cell density alone."""
    y, side = 355, 52
    if fine:
        shades = (("#E4EFF2", "#DBE9F2", "#AEC3DC", "#B5CDD9"),
                  ("#D5EAE4", "#C3DED9", "#99B4CF", "#ABC9D1"),
                  ("#96B4CC", "#A9C8D2", "#C4E1DA", "#D9EEE7"),
                  ("#ABC4DA", "#BCD4DE", "#D2E7E0", "#E6F3EF"))
        name, edge, weight = "fine", "#49777A", .85
    else:
        shades = (("#E3EAF7", "#BBCBE6"), ("#A9BDDF", "#D4DFF2"))
        name, edge, weight = "coarse", INDIGO, 1.65
    n = len(shades)
    cell = side/n
    for row, colors in enumerate(shades):
        for col, fill in enumerate(colors):
            s.rect(x+col*cell, y+row*cell, cell, cell, fill, name=name+"-cell")
    for i in range(1, n):
        s.line(x+i*cell, y, x+i*cell, y+side, edge, weight, name=name+"-division")
        s.line(x, y+i*cell, x+side, y+i*cell, edge, weight, name=name+"-division")
    s.rect(x, y, side, side, None, edge, 1.2 if fine else weight, name=name+"-grid")


def feature_pyramid(s):
    """Increasing resolution through three frozen, truncated feature maps."""
    for i, (height, cols, rows, fill) in enumerate(((14, 2, 2, BLUE),
                                                   (21, 3, 4, "#D6E0F2"),
                                                   (28, 4, 6, "#BACBE6"))):
        x, y, width = 133+19*i, 406-height, 14
        s.rect(x, y, width, height, fill, GRAFT, 1, .8, name="feature-slab")
        for j in range(1, cols):
            u = x+width*j/cols
            s.line(u, y+.7, u, 405.3, MID, .6, name="feature-mesh")
        for j in range(1, rows):
            v = y+height*j/rows
            s.line(x+.7, v, x+width-.7, v, MID, .6, name="feature-mesh")
    snowflake(s, 159, 376.2, 12)


def phase_card(s):
    card(s, "a", 4, 310, "(a) Phase Alignment & Grafting")
    temporal_alignment(s)
    s.group = "graft-comparison"
    stride_grid(s, 17, False)
    stride_grid(s, 249, True)
    s.text(159, 360.5, 78, "Pure-IO", bold=True, name="direct-label")
    s.arrow([(73, 366.5), (245, 366.5)], name="direct-path")
    s.arrow([(73, 399), (129, 399)], "graft", name="into-graft")
    feature_pyramid(s)
    s.arrow([(189, 399), (245, 399)], "graft", name="out-of-graft")
    s.rect(169, 410.5, 56, 17.5, ROSE, "#D0A49E", .75, 3, name="pixel-bypass")
    for x, width, label, size, ink, key in ((43, 48, "32×", BODY, INDIGO, "source-stride"),
                                           (128, 74, "Sym. Graft", BODY, GRAFT, "graft-label"),
                                           (197, 53, "No RGB", 13, BRICK, "bypass-label"),
                                           (275, 48, "8×", BODY, SAGE, "target-stride")):
        s.text(x, 423.5, width, label, size, ink, True, name=key, line="stride-labels")


def matrix(s, cx, cy, values, palette, pitch, name):
    """Draw individually editable cells, with an optical gap between neighbors."""
    x = cx - len(values[0])*pitch/2
    y = cy - len(values)*pitch/2
    gap = pitch*.105
    for i, row in enumerate(values):
        for j, level in enumerate(row):
            s.rect(x+j*pitch+gap/2, y+i*pitch+gap/2, pitch-gap, pitch-gap,
                   palette[int(level)], r=.68, name=name)


def lora_card(s):
    card(s, "b", 324, 312, ["(b) Frozen Substrate ", var("B"), sub("Θ"),
                            " & LoRA"])
    s.group = "matrix-folding"
    light = ["#E2E8F4", "#D0D9EC", "#BDC9E1", "#ACBBD8"]
    rich = ["#99AACC", "#748AB9", "#53699B", INDIGO, "#273B70"]
    matrix(s, 362, 282, ["13210", "20132", "03210", "21302", "10213"],
           light, 7.7, "base-weight")
    matrix(s, 433, 282, ["34", "23", "33", "42", "24"], rich, 7.7, "factor-b")
    matrix(s, 501, 282, ["12231", "23123"], rich, 7.7, "factor-a")
    matrix(s, 594, 282, ["20313", "13224", "23032", "31413", "42134"],
           rich, 7.7, "folded-weight")
    for x, op in ((402, "+"), (463.5, "×"), (548, "=")):
        s.text(x, 287, 22, op, 14.5, bold=True)
    snowflake(s, 350, 311.2, 12.4)
    s.text(369, 315, 24, indexed("W", "0"), line="factors")
    for x, letter in [(433, "B"), (501, "A")]:
        flame(s, x-10.5, 310.8, 13)
        s.text(x+6, 315, 21, indexed(letter, "k"), line="factors")
    s.text(594, 315, 30, indexed("W", "k"), line="factors")
    s.text(480, 333.5, 250, [*indexed("W", "k"), " = ", *indexed("W", "0"),
                           " + (", var("α"), "/", var("r"), ") ",
                           *indexed("B", "k"), " ", *indexed("A", "k")],
           13.5, name="fold-equation")
    s.line(335, 341, 625, 341)
    s.group = "spatiotemporal-substrate"
    tier(s, 362, 348, 188, 18, "4× Sub-Pixel", detail=3)
    s.arrow([(551.5, 357), (565, 357)], "train", 4.6, name="rgb-tap")
    s.text(599, 361.3, 63, "Aux-RGB", 13, BRICK, True, line="tiers")
    tier(s, 359, 371, 212, 20, "8× STBlock + 2D-RoPE", True, 3)
    tier(s, 366, 396, 204, 18, "16× BlurPool + Temp. Attn", detail=1)
    s.text(343, 366, 30, indexed("u", "lin"), line="residual-terms")
    s.arrow([(333, 381), (357.5, 381)], name="linear-input")
    s.dot(344, 381, 2.1, INK)
    s.path([("M", 344, 383), ("L", 344, 410), ("C", 344, 419.2, 348.8, 424, 358, 424),
            ("L", 579, 424), ("C", 588.2, 424, 593, 419.2, 593, 410)],
           stroke=INK, sw=1.35, cap="butt", name="bypass-arc")
    s.arrow([(593, 410), (593, 390.5)], name="skip-add")
    s.arrow([(572.5, 381), (583.5, 381)], name="substrate-output")
    plus(s, 593, 381)
    s.arrow([(602.5, 381), (614.5, 381)], head=4.8, name="residual-output")
    s.text(622, 385, 15, [var("u")], BODY, SAGE, line="residual-terms")


def training_card(s):
    card(s, "c", 646, 310, "(c) Anchor-Only Training")
    s.group = "anchor-tuples"
    s.dot(699, 270.5, 4.6, INDIGO)
    s.arrow([(706.5, 270.5), (745.5, 270.5)], "train", 4.7, both=True, name="anchor-pair")
    s.dot(753, 270.5, 4.6, SAGE)
    s.text(726, 293.5, 145, ["Anchor (", *indexed("z", "k"), ", ", var("u"),
                            sup("*"), ")"], BODY, INDIGO, True, line="training-pairs")
    s.path([("M", 890.2, 272.5), ("C", 888.5, 283, 872.5, 283.8, 870.1, 272.8),
            ("C", 867, 259.7, 885.5, 255.1, 889.3, 266.7)], stroke=BRICK, sw=1.5,
           name="self-cycle")
    s.polygon([(885.6, 266), (890.7, 270.6), (892.1, 263.7)], BRICK, name="cycle-head")
    for x, y in [(877.5, 268.5), (882.5, 268.5), (880, 273)]:
        s.dot(x, y, 1.45, BRICK)
    s.text(880, 293.5, 140, ["Self-Cycle (", var("u"), "+", var("ε"), ")"],
           BODY, BRICK, True, line="training-pairs")
    s.line(805, 261, 805, 296)
    s.line(657, 302, 945, 302)
    s.line(805, 309, 805, 425)
    s.group = "spectral-pullback"
    s.text(726, 317.5, 142, "Stage 1", BODY, BRICK, True, line="title")
    s.text(726, 334.5, 144, "Spectral Pullback", HEADING, bold=True, line="title")
    ramp = [INDIGO, "#5A6E9C", "#8396BB", "#B6C4DC", "#DEE5F1", "#F2F0F1",
            "#EED9D4", "#DCABA1", "#C87868", BRICK]
    matrix(s, 695, 368.5, ["00124", "01235", "12356", "24578", "46789"],
           ramp, 10.2, "frequency-gain")
    s.text(757, 372.5, 68, [*indexed("Ḡ", "k"), "(", var("ω"), ")"], HEADING)
    s.text(726, 414, 144, [*indexed("L", "S1"), " = ", var("δ"), sup("T"),
                          " ", *indexed("Ḡ", "k"), " ", var("δ")], HEADING,
           name="pullback-loss")
    s.group = "perceptual-training"
    s.text(880, 317.5, 138, "Stage 2", BODY, BRICK, True, line="title")
    s.text(880, 334.5, 143, "Perceptual & [Gen]", HEADING, bold=True, line="title")
    for cx, color, key in [(868.5, INDIGO, "encoded"), (891.5, BRICK, "generated")]:
        curve = [("M", cx-36, 381), ("C", cx-14, 381, cx-17, 344, cx, 344),
                 ("C", cx+17, 344, cx+14, 381, cx+36, 381)]
        s.path(curve+[("Z",)], color, name=key+"-area", opacity=.085)
        s.path(curve, stroke=color, sw=1.7, name=key+"-curve")
    s.line(823, 382, 937, 382, "#8493AA", .8)
    s.text(833, 354, 38, "[Enc]", 13, INDIGO, line="distributions")
    s.text(927, 354, 38, "[Gen]", 13, BRICK, line="distributions")
    s.text(880, 400, 137, "LPIPS · DISTS", line="metrics")
    s.text(880, 418.5, 137, "DiT Guard · [Gen]", line="metrics")


# Row 3 ---------------------------------------------------------------------

def legend(s):
    s.group = "legend"
    s.rect(4, 442, 952, 24, PAPER, RULE, .8, 4, name="frame")
    for i in range(1, 6):
        x = 4+i*952/6
        s.line(x, 447.5, x, 460.5, RULE, .7)
    # Center each icon-and-label pair within one sixth of the strip.
    items = [("Inference", 49, "flow"), ("Optional Graft", 76, "graft"),
             ("Training-Only", 75, "train"), ("Frozen", 36, "snowflake"),
             ("Tunable", 42, "flame"), ("Residual / Blend", 87, "plus")]
    for i, (label, width, style) in enumerate(items):
        cx = 4+(i+.5)*952/6
        mark = 29 if i < 3 else 14
        x = cx-(width+mark+8)/2
        if i < 3:
            s.arrow([(x, 454), (x+mark, 454)], style, name="key-"+style)
        elif style == "snowflake":
            snowflake(s, x+7, 454, 14)
        elif style == "flame":
            flame(s, x+7, 454, 15, PAPER)
        else:
            plus(s, x+7, 454, 6.65)
        s.text(cx+(mark+8)/2, 458.2, width+7, label, 13, line="labels")


# Native PowerPoint layout ---------------------------------------------------

def path_segments(commands, subdivisions=8):
    """Convert stroked artwork to editable lines for the straight-line exporter."""
    for op, *args in commands:
        if op == "M":
            current = start = tuple(args)
        elif op in ("L", "Z"):
            dest = start if op == "Z" else tuple(args)
            if current != dest:
                yield current, dest
            current = dest
        elif op == "C":
            a, b, c, d = current, args[:2], args[2:4], args[4:]
            for step in range(1, subdivisions+1):
                t = step/subdivisions
                u = 1-t
                dest = tuple(num(u**3*a[i] + 3*u*u*t*b[i] + 3*u*t*t*c[i] + t**3*d[i])
                             for i in (0, 1))
                yield current, dest
                current = dest
        else:
            raise ValueError(f"Unknown path operation {op}")


def native_layout(art):
    """Project the SVG scene onto render_and_audit_diagram's native primitives.

    Keep each positioned label editable regardless of how SVG tspans are grouped.
    The exporter's four shape kinds have no image or freeform type. Retain photo
    frames at the original crop bounds and use wireframes for projected meshes.
    """
    canvas = dict(width=WIDTH, height=HEIGHT, slide_width_in=SLIDE_WIDTH_IN)
    shapes, connectors = [], []

    def add_shape(ident, kind, bounds, fill=None, stroke=None, sw=0, dash=False,
                  radius=0, paragraphs=None):
        # DrawingML's roundRect adjustment is a fraction of the shorter side.
        ratio = min(.5, radius/min(bounds["w"], bounds["h"]))
        shapes.append(dict(id=ident, kind=kind, **bounds, fill=fill, stroke=stroke,
                           stroke_width_pt=round(sw*SLIDE_PT, 3), dash="dash" if dash else "solid",
                           radius=num(ratio), valign="ctr", align="ctr", paragraphs=paragraphs or []))

    def add_lines(ident, segments, stroke, sw, dash=None, start=False, end=False):
        for i, ((x1, y1), (x2, y2)) in enumerate(segments):
            connectors.append(dict(id=ident if not i else f"{ident}-leg-{i+1}",
                                   x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke,
                                   stroke_width_pt=round(sw*SLIDE_PT, 3),
                                   dash="dash" if dash else "solid",
                                   arrow_start=bool(start and i == 0),
                                   arrow_end=bool(end and i == len(segments)-1)))

    for item in art["shapes"]:
        ident, kind = item["id"], item["type"]
        x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
        bounds = box(x, y, w, h)
        fill, stroke = item.get("fill"), item.get("stroke")
        sw, dash = item.get("stroke_width", 0), item.get("dash")
        if kind in ("rect", "ellipse", "image"):
            add_shape(ident, item["geometry"], bounds, WHITE if kind == "image" else fill,
                      stroke, sw, dash, item.get("radius", 0))
        elif kind == "text":
            # Supply both the plain paragraph contract and the exporter's rich
            # runs. Only explicit runs preserve the typeface and mixed italics.
            runs = [dict(text=r["text"], size_pt=num(r["size"]*SLIDE_PT),
                         bold=r["bold"], italic=r["italic"], color=item["color"],
                         font_family=FACE) for r in item["runs"]]
            para = dict(text=item["text"], size_px=item["font_size"], bold=item["bold"],
                        italic=all(r["italic"] for r in runs), color=item["color"], runs=runs)
            # Account for the exporter's fixed default insets of 4 x 2 pixels.
            add_shape(ident, "text", box(x-4, y-2, w+8, h+4), paragraphs=[para])
        elif kind in ("line", "connector"):
            pts = item["points"]
            add_lines(ident, list(zip(pts, pts[1:])), stroke, sw, dash,
                      item.get("start_arrow"), item.get("end_arrow"))
        elif kind == "path":
            name = re.sub(r"-[0-9]+$", "", ident[len(item["group"])+1:])
            if name == "header-tab":
                add_shape(ident, "roundRect", bounds, fill, radius=4.5)
                add_shape(ident+"-base", "rect", box(x, y+h-5, w, 5), fill)
            elif name == "trunk-block":
                add_shape(ident, "rect", bounds, fill)
            elif name == "window-fan":
                # Nest rectangles against the wide edge so antialiasing can't
                # leave hairline gaps in the native approximation of the fan.
                inset = item["commands"][3][1]-x
                count = round(2*h)
                for i in range(count):
                    dx = inset*(i+.5)/count
                    strip = box(x+dx, y, w-2*dx, h*(i+1)/count)
                    add_shape(ident if not i else f"{ident}-band-{i+1}", "rect", strip, fill)
            elif name in ("flame", "flame-core"):
                # Two lobes plus the original light core give native editable marks.
                if name == "flame":
                    add_shape(ident, "ellipse", box(x+.12*w, y+.3*h, .76*w, .7*h), fill)
                    add_shape(ident+"-tip", "ellipse", box(x+.36*w, y, .31*w, .7*h), fill)
                else:
                    add_shape(ident, "ellipse", bounds, fill)
            elif name == "zoom-tip":
                add_lines(ident, [((x+w/2, y), (x+w/2, y+h))], fill, 1.2, end=True)
            elif stroke:
                # Only the front lattice needs a mesh in a wireframe projection.
                if name == "plane-grid" and not ident.endswith("-3"):
                    continue
                if stroke == WHITE and name.endswith("-mesh"):
                    stroke = MID
                segs = list(path_segments(item["commands"]))
                add_lines(ident, segs, stroke, sw, dash, end=name == "self-cycle")
            # Remaining filled faces already have separate rim or curve paths.
        else:
            raise ValueError(f"Unknown layout object {kind}")
    return dict(canvas=canvas, shapes=shapes, connectors=connectors)


def validate_layout(layout, art):
    """Validate the actual JSON produced for the native exporter."""
    if set(layout) != {"canvas", "shapes", "connectors"} or layout["canvas"] != {
        "width": WIDTH, "height": HEIGHT, "slide_width_in": 13.333
    }:
        raise ValueError("Unexpected PowerPoint schema or dimensions")
    shapes, connectors = layout["shapes"], layout["connectors"]
    objects = shapes + connectors
    ids = {s["id"] for s in objects}
    if len(objects) < 45 or len(ids) != len(objects) or not connectors:
        raise ValueError("Sparse or duplicate native objects")
    source = {s["id"]: s for s in art["shapes"]}
    if not {k for k, s in source.items() if s["type"] != "path"} <= ids:
        raise ValueError("Missing native module, label or connector")
    for obj in objects:
        if obj["dash"] not in ("solid", "dash") or obj["stroke_width_pt"] < 0:
            raise ValueError(f"Invalid line style: {obj['id']}")
        for color in (obj.get("fill"), obj["stroke"]):
            if color is not None and not re.fullmatch(r"#[0-9A-F]{6}", color):
                raise ValueError(f"Invalid color: {obj['id']}")
    for s in shapes:
        if s["kind"] not in ("rect", "roundRect", "ellipse", "text") or not (
            0 < s["w"] <= WIDTH-s["x"] and 0 < s["h"] <= HEIGHT-s["y"]
            and min(s["x"], s["y"]) >= 0 and 0 <= s["radius"] <= .5
            and s["align"] == s["valign"] == "ctr"
        ):
            raise ValueError(f"Invalid native shape: {s['id']}")
        if s["kind"] == "text":
            p, = s["paragraphs"]
            original = source[s["id"]]
            if (p["text"] != original["text"] or p["size_px"] != original["font_size"]
                    or "".join(r["text"] for r in p["runs"]) != p["text"]):
                raise ValueError(f"Incorrect native text: {s['id']}")
    for c in connectors:
        if not (c["stroke"] and isinstance(c["arrow_start"], bool)
                and isinstance(c["arrow_end"], bool)
                and (c["x1"], c["y1"]) != (c["x2"], c["y2"])
                and all(0 <= c["x"+i] <= WIDTH and 0 <= c["y"+i] <= HEIGHT for i in "12")):
            raise ValueError(f"Invalid connector: {c['id']}")


def validate(svg, art, layout):
    """Check both serializations and the printed layout before writing either."""
    validate_layout(layout, art)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    if [root.get(k) for k in ("viewBox", "width", "height")] != ["0 0 960 470", "960", "470"]:
        raise ValueError("Incorrect canvas")
    if re.search("[\U0001d400-\U0001d7ff\u2102-\u213f\u2744\U0001f525\ufe0f]", svg):
        raise ValueError("Unsupported mathematical or emoji character")
    shapes = art["shapes"]
    ids = [node.get("id") for node in root.iter() if "id" in node.attrib]
    by_id = {s["id"]: s for s in shapes}
    if len(ids) != len(set(ids)) or not by_id.keys() <= set(ids):
        raise ValueError("Missing or duplicate SVG IDs")
    if list(dict.fromkeys(s["group"] for s in shapes)) != [
        g for groups in art["sections"].values() for g in groups
    ]:
        raise ValueError("Mismatched SVG and PowerPoint paint order")
    frames = {"pipeline": (4, 4, 956, 216), "card-a": (4, 228, 314, 434),
              "card-b": (324, 228, 636, 434), "card-c": (646, 228, 956, 434),
              "legend": (4, 442, 956, 466)}
    for key, limits in frames.items():
        frame = by_id[key+"-frame"]
        i = frame["stroke_width"]/2
        x, y = frame["x"], frame["y"]
        bounds = (x-i, y-i, x+frame["w"]+i, y+frame["h"]+i)
        if tuple(map(num, bounds)) != limits:
            raise ValueError(f"Incorrect painted bounds for {key}")

    for s in shapes:
        if s["group"] in ("temporal-alignment", "graft-comparison"):
            pad = s.get("stroke_width", 0)/2
            if not (12+pad <= s["x"] <= 306-s["w"]-pad
                    and 258+pad <= s["y"] <= 428-s["h"]-pad):
                raise ValueError(f"Outside card (a) interior: {s['id']}")
        if s["type"] == "text":
            for run in s["runs"]:
                low, high = (10, 10.5) if run.get("script") else (13, 15.5)
                if not low <= run["size"] <= high:
                    raise ValueError(f"Incorrect type size: {s['id']}")
        if s["type"] == "connector":
            pts = s["points"]
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                if (x1 == x2) == (y1 == y2):
                    raise ValueError(f"Invalid orthogonal segment: {s['id']}")
    target = by_id["target-interface-frame"]
    graft = by_id["target-routing-symmetric-graft"]["points"]
    gx, gy = graft[0]
    tail = by_id["target-routing-frozen-tail"]
    route = by_id["target-routing-tail-to-target"]["points"]
    block = by_id["target-interface-trunk-block"]
    latent = by_id["downstream-tensor-left"]
    if not (block["x"] <= gx <= block["x"]+block["w"]
            and 0 < gy-target["y"]-target["h"] <= 2
            and 0 < tail["x"]-graft[-1][0] <= 3
            and graft[-1][1] == route[0][1] == tail["y"]+tail["h"]/2
            and 0 < route[0][0]-tail["x"]-tail["w"] <= 3
            and route[-1][1] < route[-2][1]
            and latent["x"] <= route[-1][0] <= latent["x"]+latent["w"]
            and latent["y"] <= route[-1][1] <= latent["y"]+latent["h"]):
        raise ValueError("Graft must start under the target interface and enter the tail")
    scales = []
    for group in ("encoder", "decoder"):
        bars = [s for s in shapes if s["id"].startswith(group+"-scale-bar")]
        widths = [s["w"] for s in sorted(bars, key=lambda b: b["y"])]
        if len(widths) != 3 or not widths[0] > widths[1] > widths[2]:
            raise ValueError(f"Incorrect bar order: {group}")
        scales.append(widths)
    if scales[0] != scales[1]:
        raise ValueError("Encoder and decoder scale motifs differ")

    # Count actual SVG text, including math and numbers. The stricter second
    # count also splits hyphenated names such as Sub-Pixel and Self-Cycle.
    lines = list(root.iter(ns+"text"))
    contents = ["".join(line.itertext()) for line in lines]
    words = sum(len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", t)) for t in contents)
    tokens = sum(len(re.findall(r"[A-Za-z0-9]+", t)) for t in contents)
    # The diagram has eight extra tokens when splitting hyphenated names.
    if len(lines) > 46 or words > 125 or tokens > 125+8:
        raise ValueError(f"Text budget exceeded: {len(lines)} lines, {words} words, {tokens} tokens")
    if any(line.get("font-family") != FONT for line in lines):
        raise ValueError("Incorrect font stack")
    nodes = {el.get("id"): el for el in root.iter() if el.get("id")}
    sizes = []
    for s in shapes:
        if s["type"] == "text":
            node = nodes[s["id"]]
            if "".join(node.itertext()) != s["text"]:
                raise ValueError(f"Text mismatch: {s['id']}")
            sizes.append(float(node.get("font-size")))
    if min(sizes)*PT < 6 or median(sizes)*PT < 6.65 or median(
            float(line.get("font-size")) for line in lines) < 13:
        raise ValueError("Print size below the label floor")
    pictures = list(root.iter(ns+"image"))
    if len(pictures) != 4 or {p.get("href") for p in pictures} != {
        a["data_uri"] for a in art["assets"].values()
    }:
        raise ValueError("Missing thumbnail")
    for p in pictures:
        if not p.get("clip-path") or p.get("preserveAspectRatio") != "xMidYMid slice":
            raise ValueError("Invalid thumbnail clipping")
    return (f"{len(lines)} text elements, {words} words ({tokens} alphanumeric tokens), "
            f"median label {median(sizes):g}px / {median(sizes)*PT:.2f}pt, "
            f"{len(layout['shapes'])} native shapes, {len(layout['connectors'])} connectors")


def main():
    scene = Scene()
    inference(scene)
    phase_card(scene)
    lora_card(scene)
    training_card(scene)
    legend(scene)
    art = scene.artwork()
    svg = as_svg(art)
    layout = json.dumps(native_layout(art), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    summary = validate(svg, art, json.loads(layout))
    (HERE / "fig_method_editorial.svg").write_text(svg, encoding="utf-8")
    (HERE / "layout_spec.json").write_text(layout, encoding="utf-8")
    print(f"Built fig_method_editorial.svg and layout_spec.json ({summary})")


if __name__ == "__main__":
    main()
