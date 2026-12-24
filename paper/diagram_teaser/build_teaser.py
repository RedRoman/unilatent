#!/usr/bin/env python3
"""Build the UniLatent teaser with Python 3, using only the standard library.

Run python3 build_teaser_v3.py to write fig_teaser.svg and
teaser_layout_spec.json. The only inputs are the five PNGs in assets/.
Both outputs embed their own copies of the original photographs. The TrueType
measurements at the end make the layout independent of locally installed fonts.

To export the native shapes and pictures in memory, pass the loaded JSON and
render_and_audit_diagram.export_spec_to_pptx to pptx_bytes(). The source
images and the SVG are not needed to reopen the slide specification.

Edit hub() and gallery() to adjust the composition.
Every label is positioned by its visible ink, with y on the type baseline.
"""
import base64
import io
import json
import math
import re
import struct
import zipfile
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
W, H = 920, 356
SLIDE = [13.333, 5.159]
PT = SLIDE[0] * 72 / W
PAPER_PT = 6.75 * 72 / W
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
PAPER, INK, MUTED, RULE = "#FFFFFF", "#1A202C", "#5E6878", "#D6DCE5"
INDIGO, BLUE, ICE = "#364980", "#6C7DA8", "#EAEFF8"
SAGE, MINT = "#3D7A68", "#E7F2EE"
R, B, I, BI = "Arial", "Arial Bold", "Georgia Italic", "Georgia Bold Italic"


def fmt(v):
    return f"{v:.7f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): fmt(v)
                                       for k, v in attrs.items() if v is not None})


def point(p):
    return ",".join(map(fmt, p))


def box(x, y, w, h):
    return dict(x=x, y=y, w=w, h=h)


def expand(rect, d):
    x, y, w, h = rect
    return x-d, y-d, w+2*d, h+2*d


def enclosing(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)


def distance(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return math.hypot(max(0, u-x-w, x-u-s), max(0, v-y-h, y-v-t))


def blend(color, opacity, ground=PAPER):
    def channel(i):
        a, b = int(color[i:i+2], 16), int(ground[i:i+2], 16)
        return f"{round(a*opacity + b*(1-opacity)):02X}"
    return "#" + "".join(channel(i) for i in (1, 3, 5))


def typeset(parts, size):
    """Lay out the actual glyph ink, independent of line box and side bearings."""
    spans, points, cursor = [], [], 0
    for text, face, color in parts:
        offsets, start = [], cursor
        for i, ch in enumerate(text):
            advance, left, bottom, right, top = METRICS[face][ch]
            if i:
                cursor += KERN.get(face, {}).get(text[i-1:i+1], 0) * size / EM
            offsets.append(cursor)
            if not ch.isspace():
                points.extend(((cursor+left*size/EM, -top*size/EM),
                               (cursor+right*size/EM, -bottom*size/EM)))
            cursor += advance * size / EM
        spans.append((text, face, color, start, offsets))
    return spans, enclosing(points), cursor


CX, CY = 172, 188
DISC, ORBIT = 34, 82


def radial(angle, radius, across=0):
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    return CX+radius*c-across*s, CY+radius*s+across*c


class Figure:
    """All dimensions are in figure pixels, including the typesetting baselines."""

    def __init__(self):
        self.svg = ET.Element("svg", {
            "xmlns": SVG, "xmlns:xlink": XLINK, "viewBox": f"0 0 {W} {H}",
            "width": str(W), "height": str(H), "role": "img",
            "aria-label": "UniLatent connects 13 VAEs through a shared latent space.",
        })
        self.defs = add(self.svg, "defs")
        self.layer = self.svg
        self.glyphs = {}
        self.obstacles = []
        self.spec = dict(canvas_px=[W, H], slide_in=SLIDE,
                         canvas=dict(width=W, height=H, slide_width_in=SLIDE[0],
                                     slide_height_in=SLIDE[1]),
                         shapes=[], connectors=[], images=[], arcs=[], dashed_lines=[], order=[])

    def group(self, name, description):
        self.layer = add(self.svg, "g", id=name, aria_label=description)

    def record(self, collection, name, **fields):
        self.spec[collection].append(dict(id=name, group=self.layer.get("id"), **fields))
        self.spec["order"].append(name)

    def shape(self, name, kind, bounds, fill=None, stroke=None, width=0, **opts):
        self.record("shapes", name, kind=kind, **box(*bounds), fill=fill,
                    stroke=stroke, stroke_width_pt=width*PT, **opts)
        if kind != "text" and name != "paper":
            self.obstacles.append((name, expand(bounds, width/2)))

    def rect(self, name, bounds, fill=None, stroke=None, width=0, **opts):
        x, y, w, h = bounds
        add(self.layer, "rect", id=name, x=x, y=y, width=w, height=h, fill=fill or "none",
            stroke=stroke, stroke_width=width if stroke else None)
        self.shape(name, "rect", bounds, fill, stroke, width, **opts)

    def connector(self, name, a, b, color, width, dashed=False, **opts):
        self.record("connectors", name, x1=a[0], y1=a[1], x2=b[0], y2=b[1],
                    stroke=color, stroke_width_pt=width*PT, dash="dash" if dashed else "solid",
                    arrow_start=False, arrow_end=False, **opts)
        self.obstacles.append((name, expand(enclosing((a, b)), width/2)))

    def line(self, name, a, b, color, width=1, alpha=1, dash=None, ground=PAPER):
        add(self.layer, "line", id=name, x1=a[0], y1=a[1], x2=b[0], y2=b[1],
            stroke=color, stroke_width=width, opacity=alpha if alpha < 1 else None,
            stroke_linecap="butt", stroke_dasharray=dash)
        paint = blend(color, alpha, ground)
        if not dash:
            self.connector(name, a, b, paint, width, dasharray=None, stroke_px=width)
            return

        # Some slide readers silently turn DrawingML custom dashes into solid
        # lines. Preserve the original pattern and make each dash a native
        # stroke, just as we preserve the individual dashes of a circular guide.
        on, off = map(float, dash.split())
        self.spec["dashed_lines"].append(dict(
            id=name, group=self.layer.get("id"), x1=a[0], y1=a[1], x2=b[0], y2=b[1],
            stroke=color, opacity=alpha, stroke_width_px=width, dash_px=[on, off]))
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)

        def at(s):
            return a[0]+s*dx/length, a[1]+s*dy/length

        for i in range(math.ceil(length/(on+off))):
            start = i*(on+off)
            if length-start > 1e-6:
                self.connector(f"{name}-{i}", at(start), at(min(start+on, length)),
                               paint, width, dashed_line=name, stroke_px=width)

    def arc(self, name, start, end, dashed):
        """Circular guides. Use short chord segments for straight-only clients."""
        r = ORBIT
        color, alpha, sw = (SAGE, .45, 1) if dashed else (INDIGO, .30, .9)
        a, b = radial(start, r), radial(end, r)
        d = f"M{point(a)} A{r},{r} 0 0 1 {point(b)}"
        add(self.layer, "path", id=name, d=d, fill="none", stroke=color, stroke_width=sw,
            opacity=alpha, stroke_dasharray="3.2 2.5" if dashed else None)
        self.spec["arcs"].append(dict(id=name, cx=CX, cy=CY, r=r, angles_deg=[start, end],
                                      stroke=color, opacity=alpha, stroke_width_px=sw,
                                      dash_px=[3.2, 2.5] if dashed else []))
        length = math.radians(end-start)*r
        step = 5.7 if dashed else length/math.ceil(length/4)
        for i in range(math.ceil(length/step)):
            p = start + math.degrees(i*step/r)
            q = min(end, p + math.degrees((3.2 if dashed else step)/r))
            if q > p + .01:
                self.connector(f"{name}-{i}", radial(p, r), radial(q, r),
                               blend(color, alpha), sw, arc=name)

    def face(self, name, vertices, fill):
        """Preserve the real oblique cut, plus an inset rectangular color core."""
        add(self.layer, "polygon", id=name, points=" ".join(map(point, vertices)), fill=fill)
        x, y, w, h = enclosing(vertices)
        # On the legacy exporter the linework still describes the exact contour.
        # The optional picture-aware pass uses the four vertices directly.
        a, b, c, d = vertices
        if a[0] == d[0] and b[0] == c[0]:
            inset = (x, max(a[1], b[1]), w, min(c[1], d[1])-max(a[1], b[1]))
        else:
            inset = (max(a[0], d[0]), y, min(b[0], c[0])-max(a[0], d[0]), h)
        if inset[2] <= 0:
            # For the deepest extrusion, the front and rear edges don't overlap.
            # Inscribe the maximum-area central rectangle between the sloping edges.
            span = b[0]-a[0]
            inner_w, inner_h = span/2, h*span/(2*(w-span))
            inset = (x+(w-inner_w)/2, y+(h-inner_h)/2, inner_w, inner_h)
        self.shape(name, "rect", inset, fill, vertices=vertices)
        self.obstacles.append((name, (x, y, w, h)))

    def mark(self, parent, face, ch, x, y, size, color):
        key = face, ch
        if key not in self.glyphs:
            gid = f"glyph-{face.replace(' ', '-')}-{ord(ch)}"
            add(self.defs, "path", id=gid, d=OUTLINES[key])
            self.glyphs[key] = gid
        k = size/EM
        add(parent, "use", fill=color, transform=f"translate({fmt(x)} {fmt(y)}) "
            f"scale({k:.11f} {-k:.11f})", **{"xlink:href": "#"+self.glyphs[key]})

    def label(self, name, x, y, size, copy, face=R, color=INK, align="ctr", outline=False):
        """Position by ink. Proof math and small dimension strings as exact paths.

        These groups retain their accessible text in SVG. Every string, including
        the outlined symbols, is a native editable text frame in the slide spec.
        """
        parts = [(copy, face, color)] if isinstance(copy, str) else copy
        runs, (left, top, w, h), advance = typeset(parts, size)
        origin = x-left-w*{"l": 0, "ctr": .5, "r": 1}[align]
        ink = (origin+left, y+top, w, h)
        full = "".join(t for t, _, _ in parts)
        rich = []
        # Keep the math face independent of serif substitution without losing
        # the adjacent live text in a mixed heading or caption.
        mixed = outline or any(font in (I, BI) for _, font, _ in parts)
        if mixed:
            group = add(self.layer, "g", id=name, role="img", aria_label=full, font_size=size,
                        font_family=face.split()[0])
        else:
            group = add(self.layer, "text", id=name, x=origin, y=y, font_size=size,
                        font_family="Arial, Helvetica, sans-serif", fill=color,
                        **{"xml:space": "preserve"})
        for text, font, paint, start, offsets in runs:
            serif, bold = font in (I, BI), font in (B, BI)
            family = "Georgia" if serif else "Arial"
            rich.append(dict(text=text, font_family=family, size_pt=size*PT, size_px=size,
                             color=paint, bold=bold, italic=serif))
            attrs = dict(fill=paint, font_family="Georgia, serif" if serif else "Arial, Helvetica, sans-serif",
                         font_weight="bold" if bold else "normal", font_style="italic" if serif else None)
            if serif or outline:
                row = add(group, "g", **attrs)
                for ch, dx in zip(text, offsets):
                    if not ch.isspace():
                        self.mark(row, font, ch, origin+dx, y, size, paint)
            elif mixed:
                add(group, "text", x=origin+start, y=y, font_size=size,
                    **{"xml:space": "preserve"}, **attrs).text = text
            else:
                add(group, "tspan", **attrs).text = text
        # PowerPoint wraps at the text frame, so allow room for font substitution.
        pad = max(1.25, .038*advance)
        width = advance+2*pad
        frame_x = origin-{"l": 0, "ctr": pad, "r": 2*pad}[align]
        self.shape(name, "text", (frame_x, y-.974*size, width, size*1.24),
                   text=full, baseline_px=y, ink_px=box(*ink), align=align, valign="ctr",
                   pad_x=0, pad_y=0, paragraphs=[dict(runs=rich)])

    def photo(self, name, stem, bounds, stroke, alt, crop=None, loupe=False):
        filename = f"assets/hero_{stem}.png"
        asset_path = ROOT / filename
        if not asset_path.exists():
            filename = f"../teaser_assets/hero_{stem}.png"
            asset_path = ROOT / filename
        data = asset_path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
        iw, ih = struct.unpack(">II", data[16:24])
        x, y, w, h = bounds
        if crop is None:
            s = max(w/iw, h/ih)
            crop = ((iw-w/s)/2, (ih-h/s)/2, w/s, h/s)
            viewport = bounds
        else:
            u, v, cw, ch = crop
            assert math.isclose(cw/ch, w/h) and min(u, v, iw-u-cw, ih-v-ch) >= -1e-6
            s = w/cw
            viewport = (x-u*s, y-v*s, iw*s, ih*s)
        aperture = add(self.defs, "clipPath", id=name+"-clip", clipPathUnits="userSpaceOnUse")
        add(aperture, "rect", id=name+"-mask", x=x, y=y, width=w, height=h, rx=3, ry=3)
        ref = {"xlink:href": "#"+name+"-mask"}
        if loupe:
            add(self.layer, "use", **ref, fill="none", stroke=PAPER, stroke_width=4.6)
            self.shape(name+"-rim", "roundRect", bounds, stroke=PAPER, width=4.6,
                       radius=3/min(w, h))
        window = add(self.layer, "g", id=name+"-window", clip_path=f"url(#{name}-clip)")
        ix, iy, pw, ph = viewport
        uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        add(window, "image", id=name, x=ix, y=iy, width=pw, height=ph, aria_label=alt,
            preserveAspectRatio="xMidYMid slice", **{"xlink:href": uri})
        add(self.layer, "use", **ref, fill="none", stroke=stroke, stroke_width=.8)
        self.shape(name, "roundRect", bounds, stroke=stroke, width=.8,
                   radius=3/min(w, h), image_path=filename)
        self.spec["images"].append(dict(id=name, path=filename, **box(*bounds),
            source_px=[iw, ih], crop_px=box(*crop), fit="cover", corner_radius_px=3,
            preserveAspectRatio="xMidYMid slice", stroke=stroke, stroke_width_pt=.8*PT,
            alt=alt, data_uri=uri))


def lattice(f, name, x, y, w, h, cols, rows, color, fill, tilt=0, weight=.6):
    """A rectilinear tensor face, optionally pitched a little along its width."""
    def p(u, v):
        return x+w*u, y+h*v+tilt*u

    corners = [p(0, 0), p(1, 0), p(1, 1), p(0, 1)]
    if tilt:
        f.face(name, corners, fill)
        for i in range(4):
            f.line(f"{name}-edge-{i}", corners[i], corners[(i+1) % 4], color, 1.25)
    else:
        f.rect(name, (x, y, w, h), fill, color, 1.2)
    for i in range(1, cols):
        heavy = cols == 17 and i % 4 == 0
        f.line(f"{name}-column-{i}", p(i/cols, 0), p(i/cols, 1), color,
               .95 if heavy else weight, .90 if heavy else .71, ground=fill)
    for i in range(1, rows):
        f.line(f"{name}-row-{i}", p(0, i/rows), p(1, i/rows), color, weight, .71, ground=fill)
    return corners


def block(f, name, center, dims, depth, divisions, color, fill):
    """Cabinet projection. The front grid is spatial, the receding cuts are depth."""
    w, h = dims
    dx, dy = depth
    cols, rows, slices = divisions
    x, y = center[0]-(w+dx)/2, center[1]-(h-dy)/2
    a, b, c = (x, y), (x+w, y), (x+w, y+h)
    d, e, g = (x+dx, y-dy), (x+w+dx, y-dy), (x+w+dx, y+h-dy)
    f.face(name+"-top", [d, e, b, a], blend(color, .16))
    f.face(name+"-side", [b, e, g, c], blend(color, .32))
    for i, (p, q) in enumerate([(a, d), (d, e), (e, g), (g, c), (b, e)]):
        f.line(f"{name}-edge-{i}", p, q, color, 1.18)
    for i in range(1, slices):
        u, v = x+dx*i/slices, y-dy*i/slices
        f.line(f"{name}-slice-{i}-top", (u, v), (u+w, v), color, .82)
        f.line(f"{name}-slice-{i}-side", (u+w, v), (u+w, v+h), color, .82)
    if cols == 17:
        for i in range(1, cols):
            u = x+w*i/cols
            f.line(f"{name}-token-{i}", (u, y), (u+dx, y-dy), color, .5, .72)
    lattice(f, name+"-face", x, y, w, h, cols, rows, color, fill,
            weight=.63 if cols > 4 else .73)
    return [a, d, e, g, c, (x, y+h)]


def outline_radius(angle, vertices):
    """Intersect the spoke with the actual tensor silhouette, including its bevel."""
    x, y = radial(angle, 1)
    dx, dy = x-CX, y-CY
    hits = []
    for (u, v), (a, b) in zip(vertices, vertices[1:]+vertices[:1]):
        ex, ey = a-u, b-v
        det = dx*ey - dy*ex
        if abs(det) < 1e-9:
            continue
        t = ((u-CX)*ey - (v-CY)*ex) / det
        s = ((u-CX)*dy - (v-CY)*dx) / det
        if t > 0 and 0 <= s <= 1:
            hits.append(t)
    return min(hits)


def spoke(f, name, angle, silhouette):
    """Open heads at both ends. Two short pins engage the socket on each plug-in."""
    unseen = angle > 0
    color = SAGE if unseen else INDIGO
    start, end = DISC+3.8, outline_radius(angle, silhouette)-3.3

    def segment(tag, r1, r2, a=0, b=0, width=1.45, dash=None):
        f.line(name+"-"+tag, radial(angle, r1, a), radial(angle, r2, b),
               color, width, dash=dash)

    if unseen:
        mid = (start+end)/2
        lo, hi = mid-3.4, mid+3.4
        # Start and finish each half-stem with ink, including the two arrow tips.
        n = 3 if lo-start >= 12 else 2
        dash = fmt((lo-start-2.1*(n-1))/n)+" 2.1"
        segment("stem", start, lo, dash=dash)
        segment("socket", lo, lo, -3.9, 3.9, 1.7)
        for i, offset in enumerate((-2, 2)):
            segment(f"pin-{i}", lo+1.95, hi, offset, offset, 1.22)
        segment("collar", hi, hi, -3.9, 3.9, 1.7)
        segment("lead", hi, end, dash=dash)
    else:
        segment("stem", start, end)
    for i, sign in enumerate((-1, 1)):
        segment(f"inward-{i}", start, start+4.1, 0, 2.55*sign, 1.42)
        segment(f"outward-{i}", end, end-4.1, 0, 2.55*sign, 1.42)


def canonical_space(f):
    f.group("canonical-space", "Canonical latent space U and frozen backbone B subscript Theta")
    add(f.layer, "circle", id="hub", cx=CX, cy=CY, r=DISC, fill=ICE, stroke=INDIGO, stroke_width=2)
    f.shape("hub", "ellipse", (CX-DISC, CY-DISC, 2*DISC, 2*DISC), ICE, INDIGO, 2)
    # Three chords in each direction divide the disc into four rows and columns.
    for i, delta in enumerate((-DISC/2, 0, DISC/2)):
        span = math.sqrt((DISC-1)**2-delta**2)
        f.line(f"grid-x-{i}", (CX+delta, CY-span), (CX+delta, CY+span),
               BLUE, .55, .25, ground=ICE)
        f.line(f"grid-y-{i}", (CX-span, CY+delta), (CX+span, CY+delta),
               BLUE, .55, .25, ground=ICE)
    f.label("space", CX, CY-2.5, 19.2, "U", BI, INDIGO)
    # Center the combined ink of B and its lowered index, with 1.25 px between.
    bw = typeset([("B", I, INK)], 15.6)[1][2]
    tw = typeset([("Θ", I, INK)], 11.8)[1][2]
    f.label("backbone", CX-(tw+1.25)/2, CY+13, 15.6, "B", I)
    f.label("theta", CX+(bw+1.25)/2, CY+16.3, 11.8, "Θ", I)


def hub(f):
    f.group("legend", "Solid indigo denotes pretrained VAEs. Dashed sage denotes unseen VAEs.")
    for key, left, caption, color in [
        ("pretrained", 12, "6 Pretrained", INDIGO),
        ("unseen", 158, "+7 Unseen (Anchor-Only)", SAGE),
    ]:
        f.line(key+"-key", (left, 41.9), (left+24, 41.9), color, 1.65,
               dash="4.5 2" if color == SAGE else None)
        f.label(key, left+32, 46, 11.8, caption, B, color, "l")

    f.group("guides", "Circular guides interrupted at the six latent tensors")
    for name, start, end in (("west-trained", -143, -105), ("east-trained", -75, -35),
                             ("east-unseen", 37, 66), ("west-unseen", 114, 143)):
        f.arc(name, start, end, start > 0)
    canonical_space(f)

    # Every silhouette doubles as the attachment surface for its radial lead.
    angles = dict(sd=-156, wan=-90, dc=-24, flux=156, h3=90, ltx=24)
    centers = {k: radial(a, ORBIT if k in ("wan", "h3") else 98) for k, a in angles.items()}
    outlines = {}
    f.group("tensor-sheets", "Thin spatial sheet shared by SDXL and SD 2.1")
    x, y = centers["sd"]
    outlines["sd"] = lattice(f, "sheet", x-18.5, y-10.9, 37, 26, 5, 4, INDIGO, ICE, tilt=-4.2)
    f.group("temporal-cube", "Wan video latent, four successive time slices")
    outlines["wan"] = block(f, "time", centers["wan"], (21, 21), (12, 8), (4, 4, 4), INDIGO, ICE)
    f.group("compressed-channels", "DC-AE with a narrow spatial grid and a deep channel axis")
    outlines["dc"] = block(f, "depth", centers["dc"], (15, 16), (22, 14), (2, 2, 7), INDIGO, ICE)

    f.group("paired-sheets", "FLUX.1 double-layer spatial latent with 16 channels")
    x, y = centers["flux"]
    f.rect("flux-back", (x-11.5, y-15.5, 30, 24), blend(SAGE, .24), SAGE, 1.2)
    lattice(f, "flux-front", x-18.5, y-8.5, 30, 24, 4, 4, SAGE, MINT)
    outlines["flux"] = [(x-18.5, y-8.5), (x-11.5, y-8.5), (x-11.5, y-15.5),
                        (x+18.5, y-15.5), (x+18.5, y+8.5), (x+11.5, y+8.5),
                        (x+11.5, y+15.5), (x-18.5, y+15.5)]
    f.group("token-strip", "MiniMax-H3 transformer tokens across 17 frames")
    outlines["h3"] = block(f, "tokens", centers["h3"], (54.4, 13.2), (5, 4.2), (17, 3, 1), SAGE, MINT)
    f.group("dense-cube", "Dense 128-channel video latent at 32-fold compression")
    outlines["ltx"] = block(f, "dense", centers["ltx"], (24, 24), (12, 8), (6, 6, 5), SAGE, MINT)

    f.group("spokes", "Bidirectional mappings through the shared canonical space")
    for key, angle in angles.items():
        spoke(f, key, angle, outlines[key])

    f.group("model-labels", "Representative models with modality and compression or frame count")
    for key, x, y, model, tag in [
        ("sd",    77, 102, "SDXL / SD 2.1",  "2D · 8×"),
        ("wan",   CX,  68, "Wan 2.1* / 2.2", "3D Anchor · 8×"),
        ("dc",   267, 102, "DC-AE 32×",      "2D · 32×"),
        ("flux",  77, 269, "FLUX.1",         "2D · 8×"),
        ("h3",    CX, 296, "MiniMax-H3",     "3D ViT · 17f"),
        ("ltx",  267, 269, "LTX-2.3 / HY",   "3D · 32×"),
    ]:
        f.label(key+"-name", x, y, 13, model, B, INDIGO if key == "wan" else INK)
        f.label(key+"-type", x, y+15, 11.8, tag, R, MUTED, outline=True)

    f.group("summary", "All 13 VAEs and their 156 composable directed routes (94 evaluated)")
    f.label("footer", CX, 336, 11.6, [
        ("13 VAEs", B, INK), (" · ", R, MUTED), ("144", B, INDIGO),
        (" Composable (", R, INK), ("116", B, INDIGO), (" Eval)", R, INK), (" · ", R, MUTED),
        ("O(N)", BI, INK), (" vs. ", R, MUTED), ("O(N²)", I, MUTED),
    ])


def gallery(f):
    f.group("gallery", "Zero-decode interoperability across compression factors and modalities")
    f.photo("tiger", "bengal_tiger_full_dcae_flux", (356, 38, 254, 280),
            INDIGO, "Bengal tiger translated from DC-AE to FLUX.1")
    # Image registration: the 376 px detail spans a 143 px field in the 456 px
    # portrait. Use a nested aperture to match the 38 px square exactly.
    s = 280/456
    tx, ty = 483+(186.5-228)*s-19, 178+(222.5-228)*s-19
    for i, (a, b) in enumerate([((tx+38, ty), (602, 226)), ((tx, ty+38), (518, 310))]):
        f.line(f"leader-{i}-key", a, b, INDIGO, 1.7, .85)
        f.line(f"leader-{i}", a, b, PAPER, .92)
    f.rect("target-outer", (tx, ty, 38, 38), stroke=INDIGO, width=2.85)
    f.rect("target-inner", (tx, ty, 38, 38), stroke=PAPER, width=1.3)
    window = 376*38/(143*s)
    start = (376-window)/2
    f.photo("loupe", "bengal_tiger_zoom_dcae_flux", (518, 226, 84, 84), INDIGO,
            "One-to-one detail of the marked cheek", (start, start, window, window), loupe=True)
    f.rect("ratio-ground", (521.5, 229.5, 25.5, 16.5), INK)
    f.label("ratio", 534.25, 242, 11.6, "1:1", B, PAPER)

    # Position the masks to retain the tower finial and the rightmost railcar.
    f.photo("florence", "florence_skyline_h3_hunyuan", (622, 38, 286, 132),
            SAGE, "Florence skyline transferred from MiniMax-H3 to Hunyuan",
            (0, 12, 556, 556*132/286))
    f.photo("meadow", "meadow_woman_flux_wan22", (622, 200, 138, 118),
            INDIGO, "Wildflower meadow transferred from FLUX to Wan 2.2")
    train_width = 319*138/118
    f.photo("train", "alpine_train_wan21_ltx23", (770, 200, 138, 118),
            SAGE, "Alpine train transferred from Wan 2.1 to LTX-2.3",
            (556-train_width, 0, train_width, 319))
    for key, x, y, size, tag, route, paint in [
        ("tiger", 483, 336, 12.5, "32×→8×", "DC-AE → FLUX.1", INDIGO),
        ("florence", 765, 186, 12.5, "Unseen 3D", "MiniMax-H3 → Hunyuan", SAGE),
        ("meadow", 691, 336, 11.8, "2D→3D", "FLUX → W2.2", INDIGO),
        ("train", 839, 336, 11.6, "3D 32×", "W2.1 → LTX-2.3", SAGE),
    ]:
        f.label(key+"-caption", x, y, size, [(tag, B, paint), (" · ", R, MUTED), (route, R, INK)])


def build():
    f = Figure()
    f.group("page", "UniLatent")
    f.rect("paper", (0, 0, W, H), PAPER)
    f.line("divider", (344, 14), (344, 342), RULE, .75)
    f.label("hub-heading", 12, 24, 15.5,
            [("(a) Anchor-Only ", B, INK), ("O(N)", BI, INK), (" Plug-In Hub", B, INK)], align="l")
    f.label("gallery-heading", 356, 24, 15.5, "(b) Pixel-Free Interoperability", B, align="l")
    hub(f)
    gallery(f)
    return f


def pptx_bytes(spec, export_spec_to_pptx):
    """Return an editable, photo-complete slide, without writing another file.

    Pass in the exporter from render_and_audit_diagram and this figure's JSON.
    That exporter writes shapes before all connectors and understands neither
    pictures nor freeforms. Retain its native shapes, text, and connections,
    reinstate paint order and replace the five apertures with cropped pictures.
    """
    class MemoryDeck(io.BytesIO):
        parent = ROOT  # The exporter calls parent.mkdir(exist_ok=True).

    buf = MemoryDeck()
    export_spec_to_pptx(spec, buf)
    with zipfile.ZipFile(buf) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    for prefix, uri in (("a", a[1:-1]), ("p", p[1:-1]), ("r", rel)):
        ET.register_namespace(prefix, uri)
    slide_path = "ppt/slides/slide1.xml"
    rels_path = "ppt/slides/_rels/slide1.xml.rels"
    content_path = "[Content_Types].xml"
    slide = ET.fromstring(files[slide_path])
    rels = ET.fromstring(files[rels_path])
    types = ET.fromstring(files[content_path])
    types.insert(0, ET.Element(types[0].tag, Extension="png", ContentType="image/png"))
    tree = slide.find(".//"+p+"spTree")
    named = {node.find(".//"+p+"cNvPr").get("name"): node for node in list(tree)[2:]}
    scale = spec["slide_in"][0]*914400/spec["canvas_px"][0]

    def emu(val):
        return str(round(val*scale))

    for item in spec["shapes"]:
        node = named[item["id"]]
        if item["kind"] == "text":
            node.find(".//"+a+"bodyPr").set("wrap", "none")
        if "vertices" not in item:
            continue
        # Replace the color core with a four-corner, point-editable DrawingML face.
        pts = item["vertices"]
        x, y, w, h = enclosing(pts)
        pr = node.find(p+"spPr")
        xf = pr.find(a+"xfrm")
        xf.find(a+"off").attrib.update(x=emu(x), y=emu(y))
        xf.find(a+"ext").attrib.update(cx=emu(w), cy=emu(h))
        pr.remove(pr.find(a+"prstGeom"))
        geom = ET.Element(a+"custGeom")
        pr.insert(1, geom)
        for tag in ("avLst", "gdLst", "ahLst", "cxnLst"):
            ET.SubElement(geom, a+tag)
        ET.SubElement(geom, a+"rect", l="l", t="t", r="r", b="b")
        path = ET.SubElement(ET.SubElement(geom, a+"pathLst"), a+"path", w=emu(w), h=emu(h))
        for index, (u, v) in enumerate(pts):
            op = ET.SubElement(path, a+("lnTo" if index else "moveTo"))
            ET.SubElement(op, a+"pt", x=emu(u-x), y=emu(v-y))
        ET.SubElement(path, a+"close")

    for item in spec["connectors"]:
        if item.get("dasharray"):
            ln = named[item["id"]].find(".//"+a+"ln")
            ln.remove(ln.find(a+"prstDash"))
            d, sp = (str(round(float(k)*100000/item["stroke_px"]))
                     for k in item["dasharray"].split())
            ET.SubElement(ET.SubElement(ln, a+"custDash"), a+"ds", d=d, sp=sp)

    for i, photo in enumerate(spec["images"], 1):
        name = photo["id"]
        rid = f"rIdPhoto{i}"
        files[f"ppt/media/{name}.png"] = base64.b64decode(photo["data_uri"].split(",", 1)[1])
        ET.SubElement(rels, rels[0].tag, Id=rid, Type=rel+"/image", Target=f"../media/{name}.png")
        old = named[name]
        pic = ET.Element(p+"pic")
        nv = ET.SubElement(pic, p+"nvPicPr")
        info = old.find(".//"+p+"cNvPr")
        info.set("descr", photo["alt"])
        nv.append(info)
        ET.SubElement(ET.SubElement(nv, p+"cNvPicPr"), a+"picLocks", noChangeAspect="1")
        ET.SubElement(nv, p+"nvPr")
        fill = ET.SubElement(pic, p+"blipFill")
        ET.SubElement(fill, a+"blip", {"{"+rel+"}embed": rid})
        iw, ih = photo["source_px"]
        src = photo["crop_px"]
        l, t = src["x"]/iw, src["y"]/ih
        r, b = 1-l-src["w"]/iw, 1-t-src["h"]/ih
        ET.SubElement(fill, a+"srcRect", {key: str(round(max(0, v)*100000))
                                           for key, v in zip("ltrb", (l, t, r, b))})
        ET.SubElement(ET.SubElement(fill, a+"stretch"), a+"fillRect")
        pr = old.find(p+"spPr")
        pr.remove(pr.find(a+"noFill"))
        pic.append(pr)
        named[name] = pic
    tree[2:] = [named[name] for name in spec["order"]]
    for file, elem in [(slide_path, slide), (rels_path, rels), (content_path, types)]:
        files[file] = ET.tostring(elem, encoding="utf-8", xml_declaration=True)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def check_clearance(f):
    """Test actual unhinted ink against other labels and stroke-inclusive artwork."""
    labels = {s["id"]: tuple(s["ink_px"].values()) for s in f.spec["shapes"]
              if s["kind"] == "text"}
    models = {key for key in labels if key.endswith(("-name", "-type"))}
    assert len(models) == 12
    for (a, first), (b, second) in combinations(labels.items(), 2):
        gap = distance(first, second)
        if {a, b} == {"backbone", "theta"}:
            limit = 1
        elif (a in models or b in models) and a.split("-")[0] != b.split("-")[0]:
            limit = 6
        else:
            limit = 3
        assert gap >= limit, (a, b, gap)
    minimum = W
    for name, ink in labels.items():
        x, y, w, h = ink
        assert 10 <= x and x+w <= 910 and 10 <= y and y+h <= 344, (name, ink)
        if name in models:
            assert x+w <= 334 and y >= 56 and y+h <= 312, (name, ink)
        center = name in ("space", "backbone", "theta")
        if center:
            assert all(math.hypot(i-CX, j-CY) <= DISC-7 for i in (x, x+w) for j in (y, y+h))
        if name == "ratio":
            assert x >= 524 and x+w <= 544 and y >= 232 and y+h <= 244
        for obj, bounds in f.obstacles:
            if center and (obj == "hub" or obj.startswith("grid-")):
                continue  # The grid is a deliberate background for the central notation.
            if name == "ratio" and obj in ("tiger", "loupe", "loupe-rim", "ratio-ground"):
                continue  # The loupe scale is reversed out on its own dark ground.
            gap = distance(ink, bounds)
            assert gap >= (6 if x < 344 else 2), (name, obj, gap)
            if name in models:
                minimum = min(minimum, gap)
    return minimum


def check_loupe(spec):
    """Map both apertures back to portrait pixels and check all four edges."""
    photos = {s["id"]: s for s in spec["images"]}
    tiger, loupe = photos["tiger"], photos["loupe"]
    assert tiger["source_px"] == [456, 456] and loupe["source_px"] == [376, 376]
    assert loupe["w"] == loupe["h"] == 84
    target = next(s for s in spec["shapes"] if s["id"] == "target-inner")
    assert target["w"] == target["h"] == 38
    # The registered 143 × 143 field is centered at (186.5, 222.5).
    for axis, extent, center in (("x", "w", 186.5), ("y", "h", 222.5)):
        for edge in (0, 1):
            frame = target[axis] + edge*target[extent] - tiger[axis]
            portrait_px = tiger["crop_px"][axis] + frame*tiger["crop_px"][extent]/tiger[extent]
            detail_px = loupe["crop_px"][axis] + edge*loupe["crop_px"][extent]
            assert abs(portrait_px - (center + (detail_px/376-.5)*143)) < 1e-5


def audit(f, svg, spec):
    root = ET.fromstring(svg)
    ns = {"s": SVG}
    assert root.get("viewBox") == "0 0 920 356"
    ids = [n.get("id") for n in root.iter() if n.get("id")]
    assert len(ids) == len(set(ids))
    for use in root.findall(".//s:use", ns):
        assert use.get("{"+XLINK+"}href")[1:] in ids
    assert spec["canvas_px"] == [W, H] and spec["slide_in"] == SLIDE
    shapes = spec["shapes"]
    keys = [s["id"] for s in shapes+spec["connectors"]]
    assert len(set(keys)) == len(keys) and sorted(keys) == sorted(spec["order"])
    assert all(s["kind"] in ("rect", "roundRect", "ellipse", "text") for s in shapes)
    assert all(s["w"] > 0 and s["h"] > 0 for s in shapes)
    images = root.findall(".//s:image", ns)
    assert len(images) == len(spec["images"]) == svg.count(b"data:image/png;base64,") == 5
    for img, frame in zip(images, spec["images"]):
        name = frame["id"]
        assert img.get("id") == name and img.get("preserveAspectRatio") == "xMidYMid slice"
        mask = root.find(f".//s:clipPath[@id='{name}-clip']/s:rect", ns)
        assert mask.get("rx") == "3"
        assert [float(mask.get(k)) for k in ("x", "y", "width", "height")] == [frame[k] for k in "xywh"]
        uri = img.get("{"+XLINK+"}href")
        assert uri == frame["data_uri"]
        assert base64.b64decode(uri.split(",", 1)[1], validate=True) == (ROOT/frame["path"]).read_bytes()
    check_loupe(spec)

    labels = [s for s in shapes if s["kind"] == "text"]
    assert all("row" not in s and "value" not in s for s in shapes)
    dashed = {s["id"] for s in spec["dashed_lines"]}
    assert dashed == {"unseen-key"} | {k+"-"+part for k in ("flux", "h3", "ltx")
                                      for part in ("stem", "lead")}
    for name in dashed:
        assert sum(c.get("dashed_line") == name for c in spec["connectors"]) >= 2
    assert [s["baseline_px"] for s in labels if s["id"] in
            ("footer", "tiger-caption", "meadow-caption", "train-caption")] == [336]*4
    for label in labels:
        el = root.find(f".//*[@id='{label['id']}']")
        assert (el.get("aria-label") or "".join(el.itertext())) == label["text"]
    # Check all copy from the editable text, including typeset vector annotations.
    # Panel letters and standalone formulas are notation. Keep model versions,
    # ratios and compact arrow labels intact, and omit punctuation-only fields.
    copy = " ".join(s["text"] for s in labels)
    notation = {"(a)", "(b)", "O(N)", "O(N²)", "U", "B", "Θ"}
    words = [word for word in copy.split() if word not in notation and
             any(c.isalnum() for c in word)]
    assert len(words) <= 58 and not re.search(r"\b(?:v\d+|fm_|exp\d+|ckpt_)", copy)
    # Independently match the external SVG auditor's tokenizer for live text.
    live = ["".join(t.itertext()) for t in root.findall(".//s:text", ns)]
    count = sum(len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", line)) for line in live)
    assert count <= 60 and len(live) <= 28
    sizes = [r["size_px"] for s in labels for r in s["paragraphs"][0]["runs"]]
    assert min(sizes) >= 11.5 and min(sizes)*PAPER_PT >= 6.08
    gap = check_clearance(f)
    print(f"SVG + JSON verified | {W} × {H} | {len(images)} original PNGs | "
          f"{len(words)} words excluding formulas and panel letters | {count} SVG audit tokens")
    print(f"Minimum type {min(sizes):g} px ({min(sizes)*PAPER_PT:.2f} pt on paper) | "
          f"model label to artwork ≥ {gap:.2f} px | zero collisions")
    print(f"{len(labels)} editable text frames | {len(shapes)} shapes, "
          f"{len(spec['connectors'])} connectors")


def main():
    figure = build()
    # Reflow only structural nodes. Whitespace inside mixed text is significant.
    for node in figure.svg.iter():
        if node.tag in ("svg", "g", "defs", "clipPath"):
            node.text = "\n"
            for child in node:
                child.tail = "\n"
    svg = ET.tostring(figure.svg, encoding="utf-8", xml_declaration=True) + b"\n"
    rounded = json.loads(json.dumps(figure.spec, allow_nan=False),
                         parse_float=lambda x: round(float(x), 6))
    layout = json.dumps(rounded, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    audit(figure, svg, json.loads(layout))
    (ROOT/"fig_teaser.svg").write_bytes(svg)
    (ROOT/"teaser_layout_spec.json").write_text(layout, encoding="utf-8")


# Unhinted TrueType ink extrema, including quadratic extrema between control
# points. Each entry is (hmtx advance, left, bottom, right, top) in 2048/em.
# Arial 5.01.2x and Georgia 5.00x-4. Keep only the needed character repertoire.
EM = 2048
METRICS = {
    R: {
        ' ': (569, 0, 0, 0, 0), '(': (682, 124, -431, 608, 1491), ')': (682, 124, -431, 608, 1491),
        '-': (682, 65, 440, 618, 621), '.': (569, 186, 0, 391, 205),
        '1': (1139, 223, 0, 763, 1472), '2': (1139, 61.84, 0, 1031, 1472),
        '3': (1139, 86, -26, 1046, 1472), '4': (1139, 26, 0, 1040, 1466),
        '7': (1139, 97, 0, 1046, 1447), '8': (1139, 83, -25, 1049, 1472), '9': (1139, 85, -25, 1049, 1472), 'A': (1366, -3, 0, 1369, 1466),
        'C': (1479, 102, -25, 1398, 1491), 'D': (1479, 158, 0, 1370, 1466),
        'E': (1366, 162, 0, 1256, 1466), 'F': (1251, 168, 0, 1157, 1466),
        'H': (1479, 164, 0, 1314, 1466), 'L': (1139, 150, 0, 1066, 1466),
        'M': (1706, 152, 0, 1551, 1466), 'R': (1479, 161, 0, 1453, 1466),
        'S': (1366, 92, -25, 1259, 1491), 'T': (1251, 48, 0, 1210, 1466),
        'U': (1479, 161, -25, 1314, 1466), 'V': (1366, 9, 0, 1350, 1466),
        'W': (1933, 25, 0, 1910, 1466), 'X': (1366, 9, 0, 1353, 1466), 'Z': (1251, 41, 0, 1200, 1466),
        'a': (1139, 74, -24, 1052, 1086), 'b': (1139, 134, -24, 1055, 1466), 'c': (1024, 80, -24, 1005, 1086),
        'e': (1139, 75, -24, 1054, 1086), 'f': (569, 19, 0, 640, 1491),
        'h': (1139, 135, 0, 1000, 1466), 'i': (455, 136, 0, 316, 1466), 'l': (455, 131, 0, 311, 1466),
        'm': (1706, 135, 0, 1574, 1086), 'n': (1139, 135, 0, 998, 1086),
        'o': (1139, 68, -24, 1063, 1086), 'p': (1139, 135, -407, 1057, 1086), 'r': (682, 133, 0, 710, 1086),
        's': (1024, 63, -24, 945, 1086), 't': (569, 36, -14, 554, 1433),
        'u': (1139, 131, -24, 992, 1062), 'v': (1024, 26, 0, 1000, 1062),
        'x': (1024, 15, 0, 1009, 1062), 'y': (1024, 33, -431, 1006, 1062),
        '·': (682, 238, 637, 443, 842), '×': (1196, 161, 288, 1033, 1160),
        '→': (2048, 79, 157, 1968, 876),
    },
    B: {
        ' ': (569, 0, 0, 0, 0), '(': (682, 107, -431, 616, 1491), ')': (682, 67, -431, 576, 1491),
        '*': (797, 28, 792, 753, 1491), '+': (1196, 85, 211, 1110, 1236),
        '-': (682, 115, 391, 667, 672), '.': (569, 147, 0, 428, 281), '/': (569, -3, -25, 571, 1491),
        '1': (1139, 162, 0, 806, 1472), '2': (1139, 51, 0, 1036, 1472),
        '3': (1139, 77, -25, 1051, 1472), '4': (1139, 38, 0, 1092, 1472), '5': (1139, 91, -25, 1077, 1446),
        '6': (1139, 87, -25, 1066, 1472), '7': (1139, 87, 0, 1048, 1446),
        '8': (1139, 83, -26, 1047, 1472), ':': (682, 201, 0, 482, 1062), 'A': (1479, 0, 0, 1471, 1466),
        'C': (1479, 97, -25, 1374, 1491), 'D': (1479, 148, 0, 1377, 1466),
        'E': (1366, 149, 0, 1264, 1466), 'F': (1251, 151, 0, 1156, 1466),
        'H': (1479, 150, 0, 1322, 1466), 'I': (569, 140, 0, 436, 1466),
        'L': (1251, 157, 0, 1189, 1454), 'M': (1706, 145, 0, 1561, 1466),
        'N': (1479, 152, 0, 1315, 1466), 'O': (1593, 89, -25, 1511, 1491),
        'P': (1366, 149, 0, 1272, 1466), 'R': (1479, 150, 0, 1468, 1466),
        'S': (1366, 74, -26, 1266, 1491), 'T': (1251, 44, 0, 1209, 1466),
        'U': (1479, 147, -25, 1316, 1466), 'V': (1366, -1, 0, 1364, 1466),
        'W': (1933, 7, 0, 1931, 1466), 'X': (1366, 0, 0, 1363, 1466), 'Y': (1366, -3, 0, 1368, 1466),
        'Z': (1251, 22, 0, 1213, 1466), 'a': (1139, 73, -24, 1070, 1086),
        'b': (1251, 135, -24, 1172, 1466), 'c': (1139, 85, -24, 1087, 1086),
        'd': (1251, 84, -24, 1121, 1466), 'e': (1139, 65, -24, 1057.251748, 1086),
        'g': (1251, 84, -431, 1120, 1086), 'h': (1251, 146, 0, 1113, 1466),
        'i': (569, 147, 0, 428, 1466), 'l': (569, 147, 0, 428, 1466), 'n': (1251, 145, 0, 1113, 1086),
        'o': (1251, 82, -24, 1178, 1086), 'p': (1251, 139, -404, 1175, 1086),
        'r': (797, 135, 0, 823, 1086), 's': (1139, 48, -24, 1040, 1086),
        't': (682, 31, -24, 657, 1437), 'u': (1251, 141, -24, 1107, 1062),
        'x': (1139, 12, 0, 1120, 1062), 'y': (1139, 14, -431, 1106, 1062),
        '×': (1196, 109, 235, 1085, 1211), '→': (2048, 79, 157, 1968, 876),
    },
    I: {
        '(': (768, 107, -328, 910, 1532), ')': (768, -91, -328, 712, 1532),
        'B': (1339, -29, 0, 1298, 1419), 'N': (1571, -75, -14, 1759, 1419),
        'O': (1496, 100, -34, 1477, 1453), '²': (1024, 139, 490, 987, 1453),
        'Θ': (1496, 100, -34, 1477, 1453),
    },
    BI: {
        '(': (915, 92, -328, 1067, 1532), ')': (915, -125, -328, 850, 1532),
        'N': (1699, -89, -8, 1883, 1419), 'O': (1679, 87, -39, 1661, 1458),
        'U': (1707, 218, -39, 1907, 1419),
    },
}
KERN = {
    R: {
        ' A': -113, ' T': -37, '11': -152, 'A ': -113, 'AT': -152, 'AV': -152, 'AW': -76,
        'Av': -37, 'Ay': -37, 'F.': -227, 'FA': -113, 'L ': -76, 'LT': -152, 'LV': -152,
        'LW': -152, 'Ly': -76, 'RT': -37, 'RV': -37, 'RW': -37, 'T ': -37, 'T-': -113, 'T.': -227,
        'TA': -152, 'Ta': -227, 'Tc': -227, 'Te': -227, 'Ti': -76, 'To': -227, 'Tr': -76,
        'Ts': -227, 'Tu': -76, 'Ty': -113, 'V-': -113, 'V.': -188, 'VA': -152, 'Va': -152,
        'Ve': -113, 'Vi': -37, 'Vo': -113, 'Vr': -76, 'Vu': -76, 'Vy': -76, 'W-': -37, 'W.': -113,
        'WA': -76, 'Wa': -76, 'We': -37, 'Wo': -37, 'Wr': -37, 'Wu': -37, 'Wy': -18, 'ff': -37,
        'r.': -113, 'v.': -152, 'y.': -152,
    },
    B: {
        ' A': -76, ' Y': -37, '11': -113, 'A ': -76, 'AT': -152, 'AV': -152, 'AW': -113,
        'AY': -188, 'Ay': -76, 'F.': -227, 'FA': -113, 'L ': -37, 'LT': -152, 'LV': -152,
        'LW': -113, 'LY': -188, 'Ly': -76, 'P ': -37, 'P.': -264, 'PA': -152, 'RV': -37,
        'RW': -37, 'RY': -76, 'T-': -113, 'T.': -227, 'T:': -227, 'TA': -152, 'TO': -37,
        'Ta': -152, 'Tc': -152, 'Te': -152, 'Ti': -37, 'To': -152, 'Tr': -113, 'Ts': -152,
        'Tu': -152, 'Ty': -152, 'V-': -113, 'V.': -188, 'V:': -113, 'VA': -152, 'Va': -113,
        'Ve': -113, 'Vi': -37, 'Vo': -152, 'Vr': -113, 'Vu': -76, 'Vy': -76, 'W-': -41,
        'W.': -113, 'W:': -37, 'WA': -113, 'Wa': -76, 'We': -37, 'Wi': -18, 'Wo': -37, 'Wr': -37,
        'Wu': -37, 'Wy': -37, 'Y ': -37, 'Y-': -113, 'Y.': -227, 'Y:': -152, 'YA': -188,
        'Ya': -113, 'Ye': -113, 'Yi': -76, 'Yo': -152, 'Yp': -113, 'Yu': -113, 'r.': -113,
        'y.': -152,
    },
}

# Quadratic TrueType outlines for the serif math and tensor dimensions.
OUTLINES = {
    (R, '1'): (
        "M763 0H583V1147Q518 1085 412.5 1023.0Q307 961 223 930V1104Q374 1175 487.0 1276.0Q600 1377 "
        "647 1472H763Z"
    ),
    (R, '2'): (
        "M1031 173V0H62Q60 65 83 125Q120 224 201.5 320.0Q283 416 437 542Q676 738 760.0 852.5Q844 "
        "967 844 1069Q844 1176 767.5 1249.5Q691 1323 568 1323Q438 1323 360.0 1245.0Q282 1167 281 "
        "1029L96 1048Q115 1255 239.0 1363.5Q363 1472 572 1472Q783 1472 906.0 1355.0Q1029 1238 1029 "
        "1065Q1029 977 993.0 892.0Q957 807 873.5 713.0Q790 619 596 455Q434 319 388.0 270.5Q342 222 "
        "312 173Z"
    ),
    (R, '3'): (
        "M86 387 266 411Q297 258 371.5 190.5Q446 123 553 123Q680 123 767.5 211.0Q855 299 855 "
        "429Q855 553 774.0 633.5Q693 714 568 714Q517 714 441 694L461 852Q479 850 490 850Q605 850 "
        "697.0 910.0Q789 970 789 1095Q789 1194 722.0 1259.0Q655 1324 549 1324Q444 1324 374.0 "
        "1258.0Q304 1192 284 1060L104 1092Q137 1273 254.0 1372.5Q371 1472 545 1472Q665 1472 766.0 "
        "1420.5Q867 1369 920.5 1280.0Q974 1191 974 1091Q974 996 923.0 918.0Q872 840 772 794Q902 764 "
        "974.0 669.5Q1046 575 1046 433Q1046 241 906.0 107.5Q766 -26 552 -26Q359 -26 231.5 89.0Q104 "
        "204 86 387Z"
    ),
    (R, '7'): (
        "M97 1274V1447H1046V1307Q906 1158 768.5 911.0Q631 664 556 403Q502 219 487 0H302Q305 173 "
        "370.0 418.0Q435 663 556.5 890.5Q678 1118 815 1274Z"
    ),
    (R, '8'): (
        "M362 795Q250 836 196.0 912.0Q142 988 142 1094Q142 1254 257.0 1363.0Q372 1472 563 1472Q755 "
        "1472 872.0 1360.5Q989 1249 989 1089Q989 987 935.5 911.5Q882 836 773 795Q908 751 978.5 "
        "653.0Q1049 555 1049 419Q1049 231 916.0 103.0Q783 -25 566 -25Q349 -25 216.0 103.5Q83 232 83 "
        "424Q83 567 155.5 663.5Q228 760 362 795ZM326 1100Q326 996 393.0 930.0Q460 864 567 864Q671 "
        "864 737.5 929.5Q804 995 804 1090Q804 1189 735.5 1256.5Q667 1324 565 1324Q462 1324 394.0 "
        "1258.0Q326 1192 326 1100ZM268 423Q268 346 304.5 274.0Q341 202 413.0 162.5Q485 123 568 "
        "123Q697 123 781.0 206.0Q865 289 865 417Q865 547 778.5 632.0Q692 717 562 717Q435 717 351.5 "
        "633.0Q268 549 268 423Z"
    ),
    (R, 'A'): (
        "M-3 0 560 1466H769L1369 0H1148L977 444H364L203 0ZM420 602H917L764 1008Q694 1193 660 "
        "1312Q632 1171 581 1032Z"
    ),
    (R, 'D'): (
        "M158 0V1466H663Q834 1466 924 1445Q1050 1416 1139 1340Q1255 1242 1312.5 1089.5Q1370 937 "
        "1370 741Q1370 574 1331.0 445.0Q1292 316 1231.0 231.5Q1170 147 1097.5 98.5Q1025 50 922.5 "
        "25.0Q820 0 687 0ZM352 173H665Q810 173 892.5 200.0Q975 227 1024 276Q1093 345 1131.5 "
        "461.5Q1170 578 1170 744Q1170 974 1094.5 1097.5Q1019 1221 911 1263Q833 1293 660 1293H352Z"
    ),
    (R, 'T'): (
        "M531 0V1293H48V1466H1210V1293H725V0Z"
    ),
    (R, 'V'): (
        "M577 0 9 1466H219L600 401Q646 273 677 161Q711 281 756 401L1152 1466H1350L776 0Z"
    ),
    (R, 'c'): (
        "M828 389 1005 366Q976 183 856.5 79.5Q737 -24 563 -24Q345 -24 212.5 118.5Q80 261 80 527Q80 "
        "699 137.0 828.0Q194 957 310.5 1021.5Q427 1086 564 1086Q737 1086 847.0 998.5Q957 911 988 "
        "750L813 723Q788 830 724.5 884.0Q661 938 571 938Q435 938 350.0 840.5Q265 743 265 532Q265 "
        "318 347.0 221.0Q429 124 561 124Q667 124 738.0 189.0Q809 254 828 389Z"
    ),
    (R, 'f'): (
        "M178 0V922H19V1062H178V1175Q178 1282 197 1334Q223 1404 288.5 1447.5Q354 1491 472 1491Q548 "
        "1491 640 1473L613 1316Q557 1326 507 1326Q425 1326 391.0 1291.0Q357 1256 357 "
        "1160V1062H564V922H357V0Z"
    ),
    (R, 'h'): (
        "M135 0V1466H315V940Q441 1086 633 1086Q751 1086 838.0 1039.5Q925 993 962.5 911.0Q1000 829 "
        "1000 673V0H820V673Q820 808 761.5 869.5Q703 931 596 931Q516 931 445.5 889.5Q375 848 345.0 "
        "777.0Q315 706 315 581V0Z"
    ),
    (R, 'i'): (
        "M136 1259V1466H316V1259ZM136 0V1062H316V0Z"
    ),
    (R, 'n'): (
        "M135 0V1062H297V911Q414 1086 635 1086Q731 1086 811.5 1051.5Q892 1017 932.0 961.0Q972 905 "
        "988 828Q998 778 998 653V0H818V646Q818 756 797.0 810.5Q776 865 722.5 897.5Q669 930 597 "
        "930Q482 930 398.5 857.0Q315 784 315 580V0Z"
    ),
    (R, 'o'): (
        "M68 531Q68 826 232 968Q369 1086 566 1086Q785 1086 924.0 942.5Q1063 799 1063 546Q1063 341 "
        "1001.5 223.5Q940 106 822.5 41.0Q705 -24 566 -24Q343 -24 205.5 119.0Q68 262 68 531ZM253 "
        "531Q253 327 342.0 225.5Q431 124 566 124Q700 124 789.0 226.0Q878 328 878 537Q878 734 788.5 "
        "835.5Q699 937 566 937Q431 937 342.0 836.0Q253 735 253 531Z"
    ),
    (R, 'r'): (
        "M133 0V1062H295V901Q357 1014 409.5 1050.0Q462 1086 525 1086Q616 1086 710 1028L648 861Q582 "
        "900 516 900Q457 900 410.0 864.5Q363 829 343 766Q313 670 313 556V0Z"
    ),
    (R, '·'): (
        "M238 637V842H443V637Z"
    ),
    (R, '×'): (
        "M161 409 476 724 162 1038 284 1160 598 846 911 1159 1031 1038 719 725 1033 411 911 289 597 "
        "603 282 288Z"
    ),
    (I, '('): (
        "M910 1532 894 1451Q765 1428 651.5 1316.5Q538 1205 453 1015Q378 849 336.0 633.0Q294 417 294 "
        "221Q294 24 356.5 -102.0Q419 -228 559 -254L542 -328Q335 -302 221.0 -142.0Q107 18 107 "
        "289Q107 787 338.5 1136.5Q570 1486 910 1532Z"
    ),
    (I, ')'): (
        "M712 915Q712 417 480.5 67.5Q249 -282 -91 -328L-75 -247Q54 -224 167.5 -112.5Q281 -1 366 "
        "189Q440 355 482.5 571.0Q525 787 525 983Q525 1180 462.5 1306.0Q400 1432 260 1458L277 "
        "1532Q484 1506 598.0 1346.0Q712 1186 712 915Z"
    ),
    (I, 'B'): (
        "M1181 1363Q1236 1333 1267.0 1283.5Q1298 1234 1298 1168Q1298 1077 1262.0 1008.0Q1226 939 "
        "1168 892Q1109 844 1034.5 812.5Q960 781 884 766V757Q942 750 1004.0 729.5Q1066 709 1116 "
        "675Q1169 640 1202.5 584.5Q1236 529 1236 453Q1236 340 1183.5 253.5Q1131 167 1051 113Q965 55 "
        "866.5 27.5Q768 0 664 0H-29L-13 66Q11 68 59.0 74.5Q107 81 128 90Q163 104 181.5 128.5Q200 "
        "153 208 188L445 1218Q447 1228 448.5 1237.5Q450 1247 450 1257Q450 1278 441.5 1293.5Q433 "
        "1309 412 1320Q383 1336 350.5 1343.5Q318 1351 290 1353L306 1419H932Q1003 1419 1064.5 "
        "1406.5Q1126 1394 1181 1363ZM969 902Q1016 957 1036.5 1018.5Q1057 1080 1057 1158Q1057 1211 "
        "1038.0 1248.0Q1019 1285 986 1307Q953 1328 913.0 1336.5Q873 1345 829 1345Q796 1345 755.5 "
        "1343.5Q715 1342 687 1341L560 789H685Q783 789 854.5 820.0Q926 851 969 902ZM904 216Q947 275 "
        "969.0 345.0Q991 415 991 483Q991 590 919.0 651.0Q847 712 717 712Q654 712 609.0 710.5Q564 "
        "709 541 708L428 219Q425 205 423.5 193.0Q422 181 422 170Q422 118 475.0 95.0Q528 72 610 "
        "72Q711 72 785.5 113.5Q860 155 904 216Z"
    ),
    (I, 'N'): (
        "M1759 1419 1743 1353Q1716 1352 1654.0 1337.0Q1592 1322 1564 1306Q1521 1281 1493.5 "
        "1210.5Q1466 1140 1440 1030L1199 -14H1109L527 1184L349 410Q337 358 329.0 305.0Q321 252 321 "
        "219Q321 184 328.0 162.5Q335 141 347 127Q364 106 432.0 87.0Q500 68 522 66L507 0H-75L-60 "
        "66Q-27 69 37.0 85.5Q101 102 122 117Q162 144 190.0 204.5Q218 265 248 399L407 1087Q414 1120 "
        "417.0 1143.5Q420 1167 420 1187Q420 1211 414.5 1232.5Q409 1254 389 1278Q354 1318 303.5 "
        "1333.5Q253 1349 213 1353L229 1419H636L1176 310L1339 1017Q1351 1070 1359.0 1120.5Q1367 1171 "
        "1367 1207Q1367 1240 1360.5 1262.5Q1354 1285 1341 1296Q1317 1317 1260.0 1332.5Q1203 1348 "
        "1166 1353L1182 1419Z"
    ),
    (I, 'O'): (
        "M1477 873Q1477 683 1407.0 515.5Q1337 348 1224 229Q1108 107 959.5 36.5Q811 -34 652 -34Q404 "
        "-34 252.0 127.0Q100 288 100 540Q100 734 170.0 900.5Q240 1067 352 1188Q465 1311 615.5 "
        "1382.0Q766 1453 925 1453Q1169 1453 1323.0 1295.5Q1477 1138 1477 873ZM1095 339Q1166 463 "
        "1204.0 619.0Q1242 775 1242 931Q1242 1131 1157.0 1250.0Q1072 1369 907 1369Q779 1369 669.0 "
        "1293.0Q559 1217 477 1070Q406 941 370.5 786.0Q335 631 335 494Q335 284 421.5 167.0Q508 50 "
        "669 50Q806 50 915.0 132.0Q1024 214 1095 339Z"
    ),
    (I, '²'): (
        "M987 1225Q987 1145 957.0 1080.5Q927 1016 880 971Q832 925 774.0 890.0Q716 855 646 824Q575 "
        "793 473.0 738.5Q371 684 300 629H924L892 490H139L165 601Q230 681 333.0 744.5Q436 808 528 "
        "863Q571 889 628.5 932.0Q686 975 717 1013Q756 1060 778.0 1111.0Q800 1162 800 1235Q800 1305 "
        "759.0 1344.0Q718 1383 650 1383Q599 1383 554.5 1364.5Q510 1346 486 1317Q486 1308 487.5 "
        "1291.5Q489 1275 489 1253Q489 1186 459.0 1152.0Q429 1118 359 1118Q320 1118 303.0 1140.5Q286 "
        "1163 286 1193Q286 1235 315.5 1279.5Q345 1324 398 1364Q449 1403 522.5 1428.0Q596 1453 682 "
        "1453Q817 1453 902.0 1392.5Q987 1332 987 1225Z"
    ),
    (I, 'Θ'): (
        "M1477 873Q1477 683 1407.0 515.5Q1337 348 1224 229Q1108 107 959.5 36.5Q811 -34 652 -34Q404 "
        "-34 252.0 127.0Q100 288 100 540Q100 734 170.0 900.5Q240 1067 352 1188Q465 1311 615.5 "
        "1382.0Q766 1453 925 1453Q1169 1453 1323.0 1295.5Q1477 1138 1477 873ZM1096 339Q1167 463 "
        "1205.5 619.0Q1244 775 1244 931Q1244 1131 1158.0 1250.0Q1072 1369 907 1369Q779 1369 668.5 "
        "1293.0Q558 1217 476 1070Q404 941 368.5 786.0Q333 631 333 494Q333 284 420.5 167.0Q508 50 "
        "669 50Q806 50 915.5 132.0Q1025 214 1096 339ZM1015 483H951Q951 517 949.0 550.5Q947 584 938 "
        "604Q930 622 895.5 628.5Q861 635 771 635Q677 635 641.5 628.5Q606 622 590 604Q567 579 553.0 "
        "552.0Q539 525 521 483H457L562 934H626Q626 888 627.5 863.5Q629 839 639 815Q646 797 677.5 "
        "790.5Q709 784 806 784Q895 784 934.0 790.5Q973 797 987 815Q1009 840 1023.5 865.0Q1038 890 "
        "1056 934H1120Z"
    ),
    (BI, '('): (
        "M667 -328Q556 -313 452.0 -266.0Q348 -219 267 -135Q187 -52 139.5 67.5Q92 187 92 346Q92 596 "
        "177.5 813.0Q263 1030 416 1190Q555 1337 731.5 1424.0Q908 1511 1067 1532L1047 1442Q921 1420 "
        "801.5 1310.0Q682 1200 593 1024Q509 857 462.0 650.0Q415 443 415 235Q415 38 481.0 -87.5Q547 "
        "-213 687 -240Z"
    ),
    (BI, ')'): (
        "M275 1532Q386 1517 490.0 1470.0Q594 1423 675 1339Q755 1256 802.5 1136.5Q850 1017 850 "
        "858Q850 608 764.5 391.0Q679 174 526 14Q386 -132 210.0 -219.5Q34 -307 -125 -328L-105 "
        "-238Q21 -216 140.5 -106.0Q260 4 349 180Q433 346 480.0 553.5Q527 761 527 969Q527 1166 461.0 "
        "1291.5Q395 1417 255 1444Z"
    ),
    (BI, 'N'): (
        "M1883 1419 1866 1346Q1838 1343 1784.5 1335.5Q1731 1328 1680 1296Q1637 1269 1606.5 "
        "1203.0Q1576 1137 1546 1010L1311 -8H1143L530 1129L368 419Q355 363 348.0 314.0Q341 265 341 "
        "236Q341 195 349.0 172.5Q357 150 372 135Q395 112 452.5 95.0Q510 78 538 73L521 0H-89L-72 "
        "73Q-45 77 13.5 87.0Q72 97 114 123Q158 151 188.0 214.5Q218 278 247 408L401 1076Q406 1099 "
        "409.5 1119.5Q413 1140 413 1157Q413 1187 406.0 1214.5Q399 1242 380 1265Q352 1299 311.0 "
        "1317.5Q270 1336 215 1346L233 1419H757L1293 419L1426 1000Q1440 1064 1446.5 1104.5Q1453 1145 "
        "1453 1180Q1453 1219 1444.5 1243.5Q1436 1268 1420 1284Q1398 1306 1342.5 1323.5Q1287 1341 "
        "1257 1346L1274 1419Z"
    ),
    (BI, 'O'): (
        "M1661 875Q1661 695 1593.5 527.5Q1526 360 1404 236Q1279 109 1110.0 35.0Q941 -39 727 -39Q447 "
        "-39 267.0 122.5Q87 284 87 545Q87 735 160.0 902.5Q233 1070 362 1195Q488 1318 657.5 "
        "1388.0Q827 1458 1015 1458Q1297 1458 1479.0 1300.0Q1661 1142 1661 875ZM1138 351Q1206 489 "
        "1239.0 651.5Q1272 814 1272 972Q1272 1155 1202.0 1260.0Q1132 1365 993 1365Q871 1365 774.5 "
        "1283.0Q678 1201 612 1070Q546 939 511.0 774.0Q476 609 476 446Q476 269 546.0 161.5Q616 54 "
        "756 54Q877 54 975.5 138.0Q1074 222 1138 351Z"
    ),
    (BI, 'U'): (
        "M755 -39Q495 -39 356.5 61.5Q218 162 218 345Q218 377 222.0 409.5Q226 442 234 480L398 "
        "1189Q403 1210 405.0 1222.0Q407 1234 407 1243Q407 1285 367.0 1308.0Q327 1331 228 1346L245 "
        "1419H1005L988 1346Q955 1344 916.0 1337.5Q877 1331 850 1323Q809 1311 790.0 1283.5Q771 1256 "
        "763 1221L601 522Q591 480 585.0 431.0Q579 382 579 349Q579 220 653.0 158.5Q727 97 869 "
        "97Q1041 97 1166.5 211.5Q1292 326 1335 515L1447 1001Q1461 1063 1467.5 1107.0Q1474 1151 1474 "
        "1181Q1474 1219 1465.5 1244.0Q1457 1269 1441 1284Q1416 1307 1358.5 1324.5Q1301 1342 1275 "
        "1346L1292 1419H1907L1890 1346Q1860 1343 1803.5 1332.5Q1747 1322 1703 1296Q1659 1271 1628.5 "
        "1204.5Q1598 1138 1568 1011L1445 478Q1387 230 1201.5 95.5Q1016 -39 755 -39Z"
    ),
}


if __name__ == "__main__":
    main()
