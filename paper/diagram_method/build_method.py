#!/usr/bin/env python3
"""Build the UniLatent method SVG and native slide layout with Python 3 only.

Run python3 build_method_v2.py. All dimensions and font advances are local.
The two outputs share a single drawing pass and need no source artwork.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import math
import re

HERE = Path(__file__).resolve().parent
W, H = 920, 412
PRINT_PT = 6.75 * 72 / W
SLIDE = (13.333, 5.971)
PT = 72 * SLIDE[0] / W  # Editable slide points, distinct from printed paper points.
WHITE, MIST, RULE, INK, MUTED = '#FFFFFF', '#F6F7FA', '#D6DCE5', '#1A202C', '#5E6878'
INDIGO, ICE, SLATE = '#364980', '#EAEFF8', '#6C7DA8'
SAGE, MINT = '#3D7A68', '#E7F2EE'
BRICK, CHALK = '#A84A3E', '#FBF7F6'
DASH = '4.5 3.2'
SANS = 'Arial, Helvetica, sans-serif'
SERIF = 'Georgia, "Times New Roman", serif'
ROMAN = '"Times New Roman", Times, serif'
COLUMNS = [(16, 190), (218, 288), (518, 178), (708, 196)]


def num(v):
    return round(v, 4) if isinstance(v, float) else v


def fmt(v):
    return f'{v:.4f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)


def point(p):
    return ','.join(map(fmt, p))


def tint(fg, amount, bg=WHITE):
    """Precompose Scheme D tints for the opaque native slide primitives."""
    def channel(i):
        a, b = int(fg[i:i+2], 16), int(bg[i:i+2], 16)
        return round(b + (a - b) * amount)
    return '#' + ''.join(f'{channel(i):02X}' for i in (1, 3, 5))


# Advance widths in thousandths of an em. These keep mixed-face equations and
# editable slide baselines aligned without loading a font or graphics library.
CHARS = ' !"#&()*+,-./0123456789:=ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz·×αδΔΘ→∘ẑᵀ\u0304'
WIDTHS = [dict(zip(CHARS, table)) for table in (
    (278,278,355,556,667,333,333,389,584,278,333,278,278,556,556,556,556,556,556,556,556,556,556,278,584,
     667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611,
     278,278,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,278,556,500,722,500,500,500,
     333,584,578,557,668,778,1000,650,500,433,0),
    (278,333,474,556,722,333,333,389,584,278,333,278,278,556,556,556,556,556,556,556,556,556,556,333,584,
     722,722,722,722,667,611,778,722,278,556,722,611,833,722,778,667,778,722,667,611,722,667,944,667,667,611,
     333,333,556,611,556,611,556,333,611,611,278,278,556,278,889,611,611,611,611,389,556,333,611,556,778,556,556,500,
     333,584,615,606,719,778,1000,650,500,433,0),
    (241,331,412,643,710,375,375,472,643,270,374,270,469,614,430,559,552,565,528,566,497,596,566,384,643,
     671,654,642,749,653,599,725,815,390,518,694,604,927,767,730,610,730,702,561,619,756,666,976,710,615,602,
     375,375,573,554,454,575,472,329,573,562,297,291,528,285,879,590,537,578,555,461,431,347,575,538,822,501,560,444,
     279,643,598,539,668,730,1000,650,444,433,0),
)]


@dataclass(frozen=True)
class Run:
    text: str
    size: float
    face: int = 0              # Arial, Arial Bold, Georgia Italic, upright serif digit
    offset: float = 0          # Baseline displacement in logical pixels
    before: float = 0          # Mathematical spacing

    @property
    def width(self):
        # Reserve the same tabular digit cell in the original Georgia formula.
        table = WIDTHS[2 if self.face == 3 else self.face]
        return self.size * sum(table[c] for c in self.text) / 1000


def math_runs(base, index='', size=16, gap=0):
    runs = [Run(base, size, 2, before=gap)]
    if index:
        runs.append(Run(index, 11.6, 3 if index.isdecimal() else 2, 3.15, .45))
    return runs


class Figure:
    """Draw once. Keep text as text, with a portable native fallback for curves."""
    def __init__(self):
        self.root = ET.Element('svg', {
            'xmlns': 'http://www.w3.org/2000/svg', 'viewBox': '0 0 920 412',
            'width': '6.75in', 'height': '3.02in', 'role': 'img',
            'aria-label': 'UniLatent architecture and anchor-only onboarding',
            'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        })
        self.parent = self.root
        self.section = 'Page'
        self.counts = Counter()
        self.boxes = []
        self.spec = {
            'canvas_px': [W, H], 'slide_in': list(SLIDE),
            'canvas': {'width': W, 'height': H, 'slide_width_in': SLIDE[0],
                       'slide_height_in': SLIDE[1]},
            'shapes': [], 'connectors': []
        }

    @contextmanager
    def group(self, name):
        old = self.parent, self.section
        self.parent = self.element('g', id=name)
        self.section = name.replace('-', ' ').title()
        yield
        self.parent, self.section = old

    def element(self, tag, **attrs):
        return ET.SubElement(self.parent, tag,
                             {k.replace('_', '-'): fmt(v) for k, v in attrs.items() if v is not None})

    def name(self, what):
        key = self.section + ' / ' + what
        self.counts[key] += 1
        return key + ' ' + str(self.counts[key])

    def shape(self, kind, x, y, w, h, fill, stroke=None, sw=0, dash=False, **options):
        item = dict(id=self.name(kind), kind=kind, x=x, y=y, w=w, h=h,
                    fill=fill, stroke=stroke, stroke_width_pt=sw*PT,
                    dash='dash' if dash else 'solid', **options)
        self.spec['shapes'].append({k: num(v) for k, v in item.items()})

    def rect(self, x, y, w, h, fill, stroke=None, sw=1, r=0, dash=False):
        self.element('rect', x=x, y=y, width=w, height=h, rx=r or None, fill=fill or 'none',
                     stroke=stroke, stroke_width=sw if stroke else None,
                     stroke_dasharray=DASH if dash else None)
        radius = {'radius': num(r / min(w, h))} if r else {}
        self.shape('roundRect' if r else 'rect', x, y, w, h, fill, stroke, sw, dash, **radius)

    def dot(self, x, y, r, fill, stroke=None, sw=1):
        self.element('circle', cx=x, cy=y, r=r, fill=fill or 'none', stroke=stroke,
                     stroke_width=sw if stroke else None)
        self.shape('ellipse', x-r, y-r, 2*r, 2*r, fill, stroke, sw)

    def segment(self, a, b, color, sw, dash=False, end=False, start=False):
        item = dict(id=self.name('Line'), x1=a[0], y1=a[1], x2=b[0], y2=b[1],
                    stroke=color, stroke_width_pt=sw*PT, dash='dash' if dash else 'solid',
                    arrow_end=end, arrow_start=start)
        self.spec['connectors'].append({k: num(v) for k, v in item.items()})

    def polygon(self, pts, fill, stroke=None, sw=1):
        self.element('polygon', points=' '.join(map(point, pts)), fill=fill or 'none',
                     stroke=stroke, stroke_width=sw if stroke else None)
        edges = list(zip(pts, pts[1:] + pts[:1]))
        # The exporter has no freeform shape. Partition each sloping face into
        # editable horizontal rectangles. Edges and lattice lines stay separate.
        if fill:
            levels = sorted({p[1] for p in pts})
            for y0, y1 in zip(levels, levels[1:]):
                n = max(1, math.ceil((y1-y0) / .66))
                step = (y1-y0) / n
                for j in range(n):
                    y = y0 + (j+.5)*step
                    xs = sorted(x + (y-v)*(u-x)/(w-v) for (x, v), (u, w) in edges
                                if min(v, w) <= y < max(v, w))
                    for l, r in zip(xs[::2], xs[1::2]):
                        # Overlap adjacent native bands to suppress hairline seams.
                        top = max(levels[0], y-step/2-.25)
                        bottom = min(levels[-1], y+step/2+.25)
                        self.shape('rect', l, top, r-l, bottom-top, fill)
        if stroke:
            for a, b in edges:
                self.segment(a, b, stroke, sw)

    def head(self, a, b, length, color):
        dx, dy = b[0]-a[0], b[1]-a[1]
        k = length / math.hypot(dx, dy)
        dx, dy = k*dx, k*dy
        x, y = b[0]-dx, b[1]-dy
        pts = [b, (x+.53*dy, y-.53*dx), (x-.53*dy, y+.53*dx)]
        self.element('polygon', points=' '.join(map(point, pts)), fill=color)
        return (b[0]-.74*dx, b[1]-.74*dy)

    def line(self, x1, y1, x2, y2, color=INK, sw=1.2, arrow=0, dash=False, both=False):
        a, b = (x1, y1), (x2, y2)
        self.segment(a, b, color, sw, dash, bool(arrow), both)
        if arrow:
            b = self.head(a, b, arrow, color)
            if both:
                a = self.head(b, a, arrow, color)
        self.element('line', x1=a[0], y1=a[1], x2=b[0], y2=b[1], stroke=color,
                     stroke_width=sw, stroke_dasharray=DASH if dash else None)

    def curve(self, a, b, c, d, color, sw=1.2, arrow=0, steps=10):
        """Cubic in SVG, piecewise linear connectors in the editable layout."""
        tip = self.head(c, d, arrow, color) if arrow else d
        self.element('path', d=f'M{point(a)} C{point(b)} {point(c)} {point(tip)}',
                     fill='none', stroke=color, stroke_width=sw)
        last = a
        for i in range(1, steps+1):
            t = i / steps
            s = 1-t
            p = tuple(s**3*x + 3*s*s*t*y + 3*s*t*t*z + t**3*q
                      for x, y, z, q in zip(a, b, c, d))
            self.segment(last, p, color, sw, end=bool(arrow and i == steps))
            last = p

    def text(self, x, y, content, size=13, color=INK, bold=False, align='center'):
        runs = [Run(content, size, int(bold))] if isinstance(content, str) else content
        width = sum(run.before + run.width for run in runs)
        x -= width * {'center': .5, 'left': 0, 'right': 1}[align]
        parent = self.element('text', x=x, y=y, fill=color, font_size=runs[0].size,
                              font_family=SANS)
        left = x
        for run in runs:
            x += run.before
            baseline = y + run.offset
            node = parent if len(runs) == 1 else ET.SubElement(parent, 'tspan')
            # Times has a tall, upright lining zero. Center its half-em glyph
            # in the reserved cell without shifting either neighbor of W_0.
            ink_x = x + ((run.width - run.size*.5)/2 if run.face == 3 else 0)
            node.attrib.update({'x': fmt(ink_x), 'y': fmt(baseline), 'font-size': fmt(run.size),
                                'font-family': (SANS, SANS, SERIF, ROMAN)[run.face]})
            if run.face == 1:
                node.set('font-weight', '700')
            if run.face == 2:
                node.set('font-style', 'italic')
            elif run.face == 3:
                node.set('font-style', 'normal')
            node.text = run.text
            native = dict(text=run.text, color=color, size_pt=num(run.size*PT),
                          font_family=('Arial', 'Arial', 'Georgia', 'Times New Roman')[run.face],
                          bold=run.face == 1, italic=run.face == 2)
            # A little spare width prevents PowerPoint's word wrap on substitution.
            self.shape('text', ink_x, baseline-.99*run.size, run.width*1.04+2.3, 1.28*run.size,
                       None, align='l', valign='ctr', pad_x=0, pad_y=0,
                       paragraphs=[{'runs': [native]}])
            x += run.width
        self.boxes.append((left, min(y+r.offset-.77*r.size for r in runs), x,
                           max(y+r.offset+.21*r.size for r in runs),
                           ''.join(r.text for r in runs)))

    def save(self):
        # Whitespace inside a text element is meaningful, so indent only groups.
        def indent(node, depth):
            if node.tag in ('svg', 'g'):
                node.text = '\n' + '  '*(depth+1)
                for child in node:
                    indent(child, depth+1)
                    child.tail = '\n' + '  '*(depth+1)
                node[-1].tail = '\n' + '  '*depth
        indent(self.root, 0)
        svg = ET.tostring(self.root, encoding='unicode', xml_declaration=True) + '\n'
        spec = json.dumps(self.spec, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        root = ET.fromstring(svg)
        data = json.loads(spec)
        lines = [''.join(n.itertext()) for n in root.findall('.//{*}text')]
        words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", '\n'.join(lines))
        smallest = min(float(n.attrib['font-size']) for n in root.iter() if 'font-size' in n.attrib)
        assert root.get('viewBox') == '0 0 920 412'
        assert smallest >= 11.4 and smallest * PRINT_PT >= 6
        assert 90 <= len(words) <= 108 and len(lines) <= 48, (len(words), len(lines))
        assert not re.search(r'\b(?:v[0-9]+|fm_|ckpt_)', ' '.join(lines), re.I)
        shapes, links = data['shapes'], data['connectors']
        assert len(shapes) + len(links) >= 1000 and links
        assert len({s['id'] for s in shapes + links}) == len(shapes) + len(links)
        assert all(s['kind'] in ('rect', 'roundRect', 'ellipse', 'text') for s in shapes)
        assert all(0 <= s['x'] < s['x']+s['w'] <= W and
                   0 <= s['y'] < s['y']+s['h'] <= H for s in shapes)
        svg_text = [n for n in root.iter() if n.tag.endswith(('}text', '}tspan')) and n.text]
        native_text = [s['paragraphs'][0]['runs'][0] for s in shapes if s['kind'] == 'text']
        assert [n.text for n in svg_text] == [r['text'] for r in native_text]
        zero, = [n for n in svg_text if n.text == '0']
        assert zero.get('font-style') == 'normal' and zero.get('font-family') == ROMAN
        assert all(not r['italic'] for r in native_text if r['text'] == '0')
        for i, (x0, y0, x1, y1, label) in enumerate(self.boxes):
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, label
            for l, t, r, b, other in self.boxes[:i]:
                assert min(x1, r) <= max(x0, l) or min(y1, b) <= max(y0, t), (label, other)
        (HERE / 'fig_method.svg').write_text(svg, encoding='utf-8')
        (HERE / 'method_layout_spec.json').write_text(spec, encoding='utf-8')
        print(f'{W} × {H} · {len(words)} words · {len(lines)} labels · minimum {smallest:g} px')
        print(f"{len(data['shapes'])} native shapes · {len(data['connectors'])} connectors")


def heading(f, x, w, title, symbol, index, color):
    runs = [Run(title + ' ', 13.7, 1)] + math_runs(symbol, index, 16.5, 1)
    f.text(x+w/2, 60, runs, color=color)


def page(f):
    f.rect(0, 0, W, H, WHITE)
    with f.group('Title-and-legend'):
        f.text(16, 25, 'UniLatent Architecture & Anchor-Only Onboarding', 15, bold=True, align='left')
        f.line(534, 20.5, 567, 20.5, INK, 1.5, 5.8)
        f.text(574, 25, 'Inference', 12, align='left')
        f.line(650, 20.5, 683, 20.5, SLATE, 1.35, 5.8, True)
        f.text(690, 25, 'Optional graft', 12, SLATE, align='left')
        f.line(790, 20.5, 823, 20.5, BRICK, 1.4, 5.8, True)
        f.text(830, 25, 'Training-only', 12, BRICK, align='left')
    headings = [
        ('1. Source Interface', 'I', 'i', INK),
        ('2. Frozen Backbone', 'B', 'Θ', INDIGO),
        ('3. Canonical Space', 'U', '', SAGE),
        ('4. Target Endpoint', 'g', 'j', INK)
    ]
    with f.group('Inference-band'):
        for i, (x, w) in enumerate(COLUMNS):
            body, cap, frame, weight = [(MIST, MIST, RULE, 1.15),
                                        (WHITE, ICE, INDIGO, 1.5),
                                        (WHITE, MINT, SAGE, 1.4),
                                        (MIST, MIST, RULE, 1.15)][i]
            f.rect(x, 40, w, 268, body, r=7)
            if body != cap:
                f.rect(x, 40, w, 29.5, cap, r=7)
                f.rect(x, 55, w, 14.5, cap)
            f.line(x+1, 69.5, x+w-1, 69.5, RULE, .9)
            f.rect(x, 40, w, 268, None, frame, weight, 7)
            heading(f, x, w, *headings[i])


def plus(f, x, y, r, color=INK, sw=1.55):
    f.line(x-r, y, x+r, y, color, sw)
    f.line(x, y-r, x, y+r, color, sw)


def lattice(f, origin, a, b, na, nb, color, sw=.7, nodes=()):
    """Two independent basis vectors define a projected rectangular grid."""
    x, y = origin
    for direction, (u, v, n, m) in enumerate(((a, b, na, nb), (b, a, nb, na))):
        for i in range(1, n):
            px, py = x+u[0]*i/n, y+u[1]*i/n
            # The slide exporter puts all lines above all shapes. Leave real
            # openings in lattice lines at the five marked anchor locations.
            stops = [0]
            for j in sorted(p[1-direction] for p in nodes if p[direction] == i):
                gap = (3.2 if i == j == 4 else 2.45) / math.hypot(*v)
                stops.extend([j/m-gap, j/m+gap])
            stops.append(1)
            for l, r in zip(stops[::2], stops[1::2]):
                f.line(px+l*v[0], py+l*v[1], px+r*v[0], py+r*v[1], color, sw)


def cube(f, cx, top, span, depth):
    """A 4 by 4 spatial lattice on top, with three temporal slices on each side."""
    a, b = span/2, span*.217
    left, right = (cx-a, top+b), (cx+a, top+b)
    front, back = (cx, top+2*b), (cx, top)
    low = (cx, front[1]+depth)
    ll, lr = (cx-a, left[1]+depth), (cx+a, right[1]+depth)
    f.polygon([left, front, low, ll], tint(SLATE, .50))
    f.polygon([front, right, lr, low], SLATE)
    f.polygon([back, right, front, left], ICE)
    lattice(f, back, (a, b), (-a, b), 4, 4, tint(SLATE, .83), .67)
    lattice(f, left, (a, b), (0, depth), 4, 3, WHITE, .8)
    lattice(f, front, (a, -b), (0, depth), 4, 3, ICE, .8)
    f.polygon([back, right, lr, low, ll, left], None, INDIGO, 1.05)
    f.line(*left, *front, INDIGO, .95)
    f.line(*front, *right, INDIGO, .95)
    f.line(*front, *low, INDIGO, .95)


def phase_lattice(f, cx, top, *, reverse=False):
    """Map nonuniform codec samples to four canonical phases, or back again."""
    f.rect(cx-75, top, 150, 60, WHITE, RULE, .8, 3)
    f.text(cx, top+16, 'Phase Aligner' if reverse else 'Phase Basis', 13, bold=True)
    codec = [cx-44, cx-12.5, cx+46]
    canonical = [cx-51, cx-17, cx+17, cx+51]
    y1, y2 = top+27.5, top+48.5
    yc, yu = (y2, y1) if reverse else (y1, y2)
    sign = -1 if reverse else 1
    half_tick, half_width = 4.1, 2.3

    # Each codec tick is incident on two adjacent canonical slots. Draw the
    # rails in pieces so PowerPoint's foreground connectors never cut a tick.
    for xs, y, col in ((codec, yc, SLATE), (canonical, yu, INDIGO)):
        left = cx-65
        for x in xs:
            f.line(left, y, x-half_width, y, tint(col, .58), .95)
            f.rect(x-half_width, y-half_tick, 2*half_width, 2*half_tick, col)
            left = x+half_width
        f.line(left, y, cx+65, y, tint(col, .58), .95)

    for i, x in enumerate(codec):
        f.polygon([(x, yc+sign*half_tick)] + [(d, yu-sign*half_tick) for d in canonical[i:i+2]], '#EBF0F8')
        for dst in canonical[i:i+2]:
            f.line(x, yc+sign*half_tick, dst, yu-sign*half_tick, tint(SLATE, .82), 1.1)


def feature_pyramid(f, cx, cy, *, reverse=False, scale=1):
    """Three projected feature maps with increasing or decreasing resolution."""
    stages = [(9, 16, '#ECEFF4'), (13, 25, '#E4EAF4'), (17, 34, '#DCE4F2')]
    x = cx - 28*scale
    dx, dy = 3*scale, 2.1*scale
    for w, h, fill in (reversed(stages) if reverse else stages):
        w, h = w*scale, h*scale
        y = cy - (h-dy)/2
        edge = tint(SLATE, .93)
        f.polygon([(x, y), (x+dx, y-dy), (x+w+dx, y-dy), (x+w, y)],
                  tint(SLATE, .28), edge, .7)
        f.polygon([(x+w, y), (x+w+dx, y-dy), (x+w+dx, y+h-dy), (x+w, y+h)],
                  tint(SLATE, .63), edge, .7)
        f.rect(x, y, w, h, fill, edge, .85)
        grid = tint(SLATE, .5)
        rows = round(h/(8.4*scale))
        for j in range(1, rows):
            f.line(x+.4, y+h*j/rows, x+w-.4, y+h*j/rows, grid, .66)
        if rows >= 3:
            f.line(x+w/2, y+.4, x+w/2, y+h-.4, grid, .66)
        x += w + 7*scale


def channel_concat(f, x, y):
    """One tensor, with adjoining hosts' channels and a shared spatial grid."""
    for i, fill in enumerate((SLATE, INDIGO)):
        f.rect(x+11*i, y, 11, 28, fill)
    for j in (1, 2, 3):
        f.line(x+.4, y+7*j, x+21.6, y+7*j, tint(WHITE, .7, SLATE), .78)
    f.rect(x, y, 22, 28, None, INDIGO, .85)
    f.text(x+11, y+40, 'Concat', 11.8, MUTED)


def source(f):
    with f.group('Source-latent'):
        cube(f, 111, 79, 71, 27)
        f.text(54, 113.5, math_runs('z', 'i', 20), color=INDIGO)
        f.text(174, 112, '2D/3D', 12.5, MUTED)
        # Branch at the latent, before interpolation. The outer route supplies
        # the optional decoder features without crossing the phase lattice.
        f.line(111, 147, 29, 147, SLATE, 1.25, dash=True)
        f.line(29, 147, 29, 276, SLATE, 1.25, dash=True)
        f.line(29, 276, 41.5, 276, SLATE, 1.25, 4.7, True)
        f.line(111, 137.5, 111, 160.5, INK, 1.4, 5.2)
    with f.group('Phase-basis'):
        phase_lattice(f, 117, 162)
        f.line(167.5, 223, 167.5, 260.5, INK, 1.45, 5.2)
        f.text(186, 244, math_runs('u', 'lin', 15.5), color=INDIGO)
    with f.group('Trunk-graft'):
        f.rect(43, 232, 77, 68, WHITE, SLATE, 1, 3, True)
        f.text(81.5, 249, 'Trunk Graft', 12.25, bold=True)
        feature_pyramid(f, 81.5, 276)
        f.text(135.5, 265, math_runs('h', 'in', 15), color=INDIGO)
        f.line(121, 276, 149.5, 276, SLATE, 1.35, 5.2, True)
    with f.group('Channel-concat'):
        channel_concat(f, 151, 262)
        f.line(173.5, 276, 192, 276, INK, 1.65)


def matrix(f, x, y, cols, rows, step, shades, gap=.8):
    for j in range(rows):
        for i in range(cols):
            c = shades[(j*3 + i*2 + i*j + j//2) % len(shades)]
            f.rect(x+i*step, y+j*step, step-gap, step-gap, c, r=.42)


def folded_weights(f):
    with f.group('Folded-LoRA'):
        # Frozen dense weight, rank factors and a single dense result.
        matrix(f, 245, 79, 6, 6, 5.3, [tint(SLATE, .46), tint(SLATE, .34), RULE], .65)
        f.rect(244.3, 78.3, 32.5, 32.5, None, SLATE, .9, 1.2)
        # The shackle sits in the clear space just beyond the matrix corner.
        f.curve((276, 100), (276, 92.2), (285, 92.2), (285, 100), INDIGO, 2.1)
        f.rect(273.1, 99.6, 14.8, 11.8, INDIGO, WHITE, 1.2, 2)
        f.dot(280.5, 104.6, 1.35, WHITE)
        f.rect(279.8, 104.5, 1.4, 3.65, WHITE, r=.5)
        plus(f, 302.5, 94.5, 4.7)
        matrix(f, 321, 78.8, 2, 6, 5.45, [INDIGO, SLATE, INDIGO, SLATE, SLATE])
        f.line(346, 91, 353, 98, INK, 1.5)
        f.line(353, 91, 346, 98, INK, 1.5)
        matrix(f, 367, 89.5, 6, 2, 5.45, [SLATE, INDIGO, SLATE, SLATE, INDIGO])
        for y in (92, 97):
            f.line(411, y, 421, y, INK, 1.55)
        matrix(f, 435, 79, 6, 6, 5.3, [INDIGO, tint(INDIGO, .7), SLATE, INDIGO,
                                      tint(SLATE, .72), INDIGO, SLATE], .65)
        f.rect(434.3, 78.3, 32.5, 32.5, None, INDIGO, 1, 1.2)
        f.text(235, 131, 'Folded LoRA', 12.5, INDIGO, True, 'left')
        formula = (math_runs('W', 'k', 15) + [Run('=', 14.5, before=5)] +
                   math_runs('W', '0', 15, 4) + [Run('+', 14.5, before=4.5),
                   Run('(α/r)', 15, 2, before=4)] + math_runs('B', 'k', 15, 4) +
                   math_runs('A', 'k', 15, 3.5))
        f.text(401, 131, formula)
        f.line(233, 141.5, 472, 141.5, RULE, .9)


def tier(f, x, y, width, title, divisions, fill, edge, lettering, size):
    """Shallow projected feature planes, with a scale-dependent tile pitch."""
    h, z, dx = 21.5, 3.3, 4
    f.polygon([(x, y), (x+dx, y-z), (x+width+dx, y-z), (x+width, y)],
              tint(edge, .25), edge, .75)
    f.polygon([(x+width, y), (x+width+dx, y-z), (x+width+dx, y+h-z), (x+width, y+h)],
              edge, edge, .75)
    f.rect(x, y, width, h, fill, edge, .95)
    pitch = 8.25 if divisions < 4 else 9.2
    line_color = tint(WHITE, .49, INDIGO) if fill == INDIGO else tint(edge, .62)
    for side, step in ((x, pitch), (x+width, -pitch)):
        for col in range(1, divisions+1):
            f.line(side+step*col, y+.3, side+step*col, y+h-.3, line_color, .64)
        f.line(side, y+h/2, side+step*divisions, y+h/2, line_color, .64)
    f.text(x+width/2, y+15, title, size, lettering, True)


def backbone(f):
    folded_weights(f)
    with f.group('Multiscale-backbone'):
        tier(f, 237, 152.5, 222, '4× Sub-Pixel', 5, ICE, SLATE, INDIGO, 12.65)
        tier(f, 261, 191, 174, '8× STBlock + 2D-RoPE', 2, INDIGO, INDIGO, WHITE, 12.05)
        tier(f, 292, 229.5, 112, '16× Temp. Attn', 1, ICE, SLATE, INDIGO, 12.2)
        # Distinct up/down lanes make the return to the 8× trunk explicit.
        for y in (175.7, 214.2):
            f.line(323, y, 323, y+10.8, INK, 1.35, 4.6)
            f.line(375, y+10.8, 375, y, INK, 1.35, 4.6)
    with f.group('Residual-merge'):
        f.line(230, 276, 244, 276, INK, 1.65)
        f.dot(244, 276, 2.75, INK)
        f.line(244, 276, 244, 211, INK, 1.4)
        f.curve((244, 211), (244, 204), (246, 201.5), (252, 201.5), INK, 1.4)
        f.line(252, 201.5, 260, 201.5, INK, 1.4, 5)
        f.curve((244, 276), (272, 298), (377, 294), (418, 278), INK, 1.55, 5.6, 24)
        f.text(327, 277, math_runs('u', 'lin', 16), color=INDIGO)
        f.line(428, 213, 428, 265.5, INK, 1.45, 5.2)
        f.text(406, 266.5, math_runs('Δu', size=15.5), color=INDIGO)
        f.dot(428, 276, 9.1, WHITE, INDIGO, 1.65)
        plus(f, 428, 276, 4.2, INDIGO, 1.6)
        f.line(437.5, 276, 479, 276, INK, 1.6)
        f.text(474, 293.5, math_runs('u', size=16), color=INDIGO)
        f.curve((479, 276), (486, 276), (489, 273), (489, 266), INK, 1.6)
        f.line(489, 266, 489, 117, INK, 1.6)
        f.curve((489, 117), (489, 110), (492, 107), (499, 107), INK, 1.6)
    with f.group('Auxiliary-RGB-tap'):
        # The auxiliary route passes *behind* the solid inference bus.
        f.dot(457, 174, 2.25, BRICK)
        f.line(457, 176, 457, 226, BRICK, 1.25, dash=True)
        f.text(458, 239, 'Aux-RGB', 11.6, BRICK)
        f.line(457, 245, 457, 270, BRICK, 1.25, dash=True)
        f.rect(453, 306.9, 8, 2.2, WHITE)
        f.line(457, 282, 457, 325.8, BRICK, 1.25, 5.6, True)


def anchor(f):
    with f.group('Canonical-anchor'):
        cx, cy, a, b = 607, 99.5, 57, 21
        for dy, color, edge in [(17, tint(SAGE, .35), tint(SAGE, .82)),
                                (8.5, tint(SAGE, .19), tint(SAGE, .92)),
                                (0, MINT, SAGE)]:
            y = cy + dy
            if dy:
                dx = 4.25*a/b
                face = [(cx-a, y), (cx-a+dx, y-4.25), (cx, y+b-8.5),
                        (cx+a-dx, y-4.25), (cx+a, y), (cx, y+b)]
            else:
                face = [(cx-a, y), (cx, y-b), (cx+a, y), (cx, y+b)]
            f.polygon(face, color, edge, 1)
            if dy:
                # Just the exposed front edges of the two lower planes are visible.
                for sign in (-1, 1):
                    for j in range(1, 8):
                        px, py = cx+sign*j*a/8, y+b*(1-j/8)
                        f.line(px, py, px-sign*a/8, py-b/8, edge, .65)
        nodes = [(2, 2), (2, 6), (6, 2), (6, 6), (4, 4)]
        lattice(f, (cx, cy-b), (a, b), (-a, b), 8, 8, tint(SAGE, .75), .68, nodes)
        for i, j in nodes:
            px, py = cx+(i-j)*a/8, cy-b+(i+j)*b/8
            f.dot(px, py, 2.9 if i == j == 4 else 2.15, SAGE, WHITE, .85)
        f.text(607, 154, 'Wan 2.1 Anchor · 8×, 4f', 12.4, INK, True)
        route = (math_runs('T', 'i→j', 17) + [Run('=', 15, before=6)] +
                 math_runs('g', 'j', 17, 5) + [Run('∘', 16, before=4.5)] +
                 math_runs('f', 'i', 17, 4))
        f.text(607, 178, route, color=SAGE)
        f.line(532, 191, 682, 191, RULE, .9)


def compositing(f):
    with f.group('Native-compositing'):
        f.text(607, 210.5, 'Native U-Compositing', 13, SAGE, True)
        # The same stair-step mask is used in all three tiles. Every output
        # cell has a visibly identifiable source in one of the two operands.
        mask = [2, 3, 3, 4, 5, 5]
        for t, (cx, index) in enumerate([(551, 'A'), (607, 'B'), (663, 'mix')]):
            size, pitch = 35.5, 6
            for j in range(6):
                for i in range(6):
                    a = j < mask[i]
                    present = t == 2 or (a and t == 0) or (not a and t == 1)
                    base = INDIGO if a else SAGE
                    paint = tint(base, (.94, .71, .83, .58)[(i+2*j)%4]) if present else ICE if a else MINT
                    f.rect(cx-size/2+i*pitch, 221+j*pitch, 5.45, 5.45, paint, r=.45)
            f.text(cx, 272, math_runs('u', index, 15), color=[INDIGO, SAGE, INK][t])
        plus(f, 579, 238.5, 3.9)
        f.line(628.5, 238.5, 641.5, 238.5, INK, 1.4, 5.3)
        f.text(607, 295.5, '2D / 3D Blend', 12.4, MUTED)


def target(f):
    with f.group('Shared-decoder'):
        f.rect(728, 84, 163, 34, WHITE, RULE, 1, 4)
        for j, ht in enumerate((11, 17, 25)):
            f.rect(737+j*7, 101-ht/2, 4.8, ht, (SLATE, INDIGO, SLATE)[j], r=.75)
        f.text(801, 105.5, [Run('Shared ', 12.8, 1)] + math_runs('f', 'dec', 15.4))
        f.rect(844, 88.5, 32, 25, ICE, SLATE, .9, 2.5)
        f.polygon([(869, 88.5), (876, 95.5), (869, 95.5)], SLATE)
        f.text(860, 105.5, math_runs('W', 'j', 15), color=INDIGO)
        f.line(735, 119, 735, 160.5, INK, 1.45, 5.2)
    with f.group('Symmetric-graft'):
        # The target tail is optional as well. Keep its route outside the
        # aligner so a pure latent prediction has an unbroken solid path.
        f.line(735, 140, 746.5, 140, SLATE, 1.25, 4.5, True)
        f.rect(748, 123, 143, 34, WHITE, SLATE, 1, 3, True)
        f.text(800, 144, 'Symmetric Graft', 11.9, bold=True)
        feature_pyramid(f, 868, 140, reverse=True, scale=.635)
        f.line(885, 158, 885, 251, SLATE, 1.25, dash=True)
        f.line(885, 251, 831.5, 251, SLATE, 1.25, 5, True)
    with f.group('Phase-aligner'):
        phase_lattice(f, 800, 162, reverse=True)
        f.line(806, 223, 806, 232.5, INK, 1.35, 4.8)
    with f.group('Target-latent'):
        cube(f, 806, 234, 48, 17)
        f.text(753, 257, math_runs('ẑ', 'j', 19), color=INDIGO)
        f.line(806, 272, 806, 277, INK, 1.25)
        f.line(747, 277, 857, 277, INK, 1.25)
        for x, label in [(747, 'Decoders'), (799, '1K SR'), (857, 'Editors / DiT')]:
            f.line(x, 277, x, 286, INK, 1.25, 4.5)
            f.text(x, 299, label, 11.75)
        for x in (776, 820.5):
            f.dot(x, 295, 1.05, MUTED)


def inference(f):
    with f.group('Inference'):
        # White knockouts open the column outlines at signal ports only.
        for left, right, y, a, b in [(206, 218, 276, 192, 232),
                                      (506, 518, 107, 499, 544),
                                      (696, 708, 107, 670, 726)]:
            for x in (left, right):
                f.rect(x-1.2, y-4.3, 2.4, 8.6, WHITE)
            f.line(a, y, b, y, INK, 1.65, 6.2)


def pair_loop(f):
    with f.group('Anchor-pairs'):
        f.curve((60.5, 359), (54, 361.5), (47.5, 357), (47.5, 350.5), BRICK, 1.45)
        f.curve((47.5, 350.5), (47.5, 345.2), (51.7, 341), (57, 341), BRICK, 1.45)
        f.curve((57, 341), (64.1, 341), (68.2, 346), (65.3, 356.6), BRICK, 1.45, 4.9)
        for x, y, r in ((53, 349.5, 1.1), (57, 352.5, 1.4), (60, 348.5, 1.1)):
            f.dot(x, y, r, BRICK)
        f.dot(40, 365, 4.1, INDIGO)
        f.dot(74, 365, 4.1, SAGE)
        f.line(46, 365, 68, 365, BRICK, 1.25, 4.2, both=True)
        f.text(40, 382, math_runs('z', 'k', 14.5), color=INDIGO)
        f.text(74, 382, [Run('u', 14.5, 2), Run('*', 11.6, 2, -3, .6)], color=SAGE)


def spectrum(f):
    with f.group('Spectral-sensitivity'):
        weights = [[INDIGO, .95, .55, .22], [.94, .68, .13, -.22],
                   [.55, .12, -.46, -.73], [.25, -.24, -.78, BRICK]]
        for j, row in enumerate(weights):
            for i, v in enumerate(row):
                color = v if isinstance(v, str) else tint(INDIGO if v > 0 else BRICK, abs(v))
                f.rect(336.5+i*11, 342.5+j*11, 9.7, 9.7, color, r=1)


def perceptual(f):
    with f.group('Perceptual-alignment'):
        for dx, color in [(0, INDIGO), (10, BRICK)]:
            f.curve((631+dx, 365), (642+dx, 365), (642+dx, 344), (652+dx, 344),
                    color, 1.55, steps=13)
            f.curve((652+dx, 344), (662+dx, 344), (662+dx, 365), (673+dx, 365),
                    color, 1.55, steps=13)
        f.line(631, 365.5, 683, 365.5, MUTED, .75)
        for y in (368, 386.5):
            f.curve((644.5, 377.5), (652, y), (662, y), (669.5, 377.5), INK, 1.3)
        f.dot(657, 377.5, 4.1, INDIGO)
        f.dot(658.1, 376.4, 1.15, WHITE)


def supervision(f):
    with f.group('Training-only'):
        for x in (16, 316, 616):
            f.rect(x, 328, 288, 72, WHITE, BRICK, 1.15, 6.5, True)
        for x in (212, 512, 702):
            f.line(x, 327.7, x, 322.7, BRICK, 1.3, dash=True)
            for offset in (-18, 18):
                f.line(x, 322.7, x+offset, 309.6, BRICK, 1.3, 5.2, True)
    pair_loop(f)
    spectrum(f)
    perceptual(f)
    with f.group('Supervision-labels'):
        pullback = ([Run('δᵀ', 15, 2)] + math_runs('Ḡ', 'k', 15, 3.2) +
                    [Run('δ', 15, 2, before=3.5), Run('·', 12.9, before=5.5),
                     Run('4× Aux-RGB', 12.9, before=5.5)])
        for x, title, note in [
            (98, 'Anchor-Only Onboarding', 'Anchor pairs · Self-cycle'),
            (398, 'Stage 1: Spectral Pullback', pullback),
            (698, 'Stage 2: Perceptual & [Gen]', 'LPIPS · DISTS · [Gen] Latents')
        ]:
            f.text(x, 358, title, 13.6, BRICK, True, 'left')
            f.text(x, 379.5, note, 12.9, INK, align='left')


def main():
    figure = Figure()
    page(figure)
    source(figure)
    backbone(figure)
    anchor(figure)
    compositing(figure)
    target(figure)
    inference(figure)
    supervision(figure)
    figure.save()


if __name__ == '__main__':
    main()
