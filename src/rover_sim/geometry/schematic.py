"""Engineering-style 2D schematics (side + top view) as pure-Python SVG.

The drawing is generated from `geometry.layout`, the same layout the simulator
scores - what you see is what was simulated.

Styling uses CSS custom properties with fallbacks (``var(--ink, #1d232a)``) so a
page embedding the SVG inline can re-theme it (e.g. dark mode) without the
renderer knowing about pages.
"""

from __future__ import annotations

import math
import re
from html import escape

from rover_sim.catalog.design import Design
from rover_sim.catalog.parts import Catalog
from rover_sim.geometry.layout import RoverGeometry, layout

SVG_NS = "http://www.w3.org/2000/svg"

STYLE = """
.bg{fill:var(--paper,#f6f5f1)}
.frame{fill:none;stroke:var(--rule,#c9c6bd);stroke-width:1}
.ground{stroke:var(--ink,#1d232a);stroke-width:1.5}
.hatch{stroke:var(--ink-3,#8a8f96);stroke-width:.75}
.chassis{fill:var(--body,#e7e4dc);stroke:var(--ink,#1d232a);stroke-width:1.5}
.wheel{fill:var(--paper,#f6f5f1);stroke:var(--ink,#1d232a);stroke-width:1.5}
.wheel-top{fill:var(--body,#e7e4dc);stroke:var(--ink,#1d232a);stroke-width:1.25}
.grouser{stroke:var(--ink,#1d232a);stroke-width:1}
.hub{fill:var(--ink,#1d232a)}
.suspension-link{stroke:var(--ink,#1d232a);stroke-width:2.5;stroke-linecap:round;fill:none}
.pivot{fill:var(--paper,#f6f5f1);stroke:var(--ink,#1d232a);stroke-width:1.25}
.mast{stroke:var(--ink,#1d232a);stroke-width:2.5;stroke-linecap:round}
.camera-head{fill:var(--ink,#1d232a)}
.solar-array{fill:var(--cell,#2f4f6f);stroke:var(--ink,#1d232a);stroke-width:1}
.array-outline{fill:var(--cell-tint,rgba(47,79,111,.14));stroke:var(--cell,#2f4f6f);stroke-width:1.25;stroke-dasharray:5 3}
.rtg{fill:var(--rtg,#b8b2a4);stroke:var(--ink,#1d232a);stroke-width:1.25}
.fin{stroke:var(--ink,#1d232a);stroke-width:.75}
.arm{stroke:var(--ink-2,#4b525a);stroke-width:2;fill:none;stroke-linecap:round;stroke-linejoin:round}
.arm-envelope{fill:none;stroke:var(--ink-3,#8a8f96);stroke-width:1;stroke-dasharray:2 4}
.comms{fill:var(--paper,#f6f5f1);stroke:var(--ink,#1d232a);stroke-width:1.25}
.dim{stroke:var(--ink-2,#4b525a);stroke-width:.75;fill:none}
.ext{stroke:var(--ink-3,#8a8f96);stroke-width:.5;stroke-dasharray:3 2}
.dim-text{fill:var(--ink-2,#4b525a);font:500 11px ui-monospace,"JetBrains Mono",Menlo,monospace}
.label{fill:var(--ink,#1d232a);font:600 11px ui-monospace,"JetBrains Mono",Menlo,monospace;letter-spacing:.04em}
.meta{fill:var(--ink-2,#4b525a);font:400 10px ui-monospace,"JetBrains Mono",Menlo,monospace}
.com-ring{fill:var(--paper,#f6f5f1);stroke:var(--signal,#d0461d);stroke-width:1.5}
.com-q{fill:var(--signal,#d0461d)}
.centerline{stroke:var(--ink-3,#8a8f96);stroke-width:.5;stroke-dasharray:10 3 2 3}
"""

W_PX, H_PX = 640, 400
MARGIN = 48


def _m(v: float) -> str:
    """Full-precision metres for data-* attributes (drawing coords use _f)."""
    return f"{v:.6g}"


def _f(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


class _Svg:
    def __init__(self, w: int, h: int, scale: float, view: str, geo: RoverGeometry, title: str):
        self.parts: list[str] = []
        self.w, self.h, self.scale = w, h, scale
        self.head = (
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'data-view="{view}" data-scale="{_f(scale)}" data-design="{geo.design_hash}" '
            f'role="img" aria-label="{escape(title)}">'
        )
        self.title = title

    def add(self, s: str) -> None:
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, cls, extra="") -> None:
        self.add(f'<line class="{cls}" x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}"{extra}/>')

    def text(self, x, y, s, cls, anchor="start") -> None:
        self.add(f'<text class="{cls}" x="{_f(x)}" y="{_f(y)}" text-anchor="{anchor}">{escape(s)}</text>')

    def done(self) -> str:
        return (
            self.head
            + f"<title>{escape(self.title)}</title><style>{STYLE}</style>"
            + f'<rect class="bg" width="{self.w}" height="{self.h}"/>'
            + "".join(self.parts)
            + "</svg>"
        )


def _arrow(svg: _Svg, x: float, y: float, dx: float, dy: float) -> None:
    """Small filled arrowhead pointing along (dx, dy)."""
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    px, py = -uy, ux
    a, b = 6.0, 2.2
    pts = [(x, y), (x - a * ux + b * px, y - a * uy + b * py), (x - a * ux - b * px, y - a * uy - b * py)]
    svg.add('<polygon class="hub" points="' + " ".join(f"{_f(u)},{_f(v)}" for u, v in pts) + '"/>')


def _dim_v(svg: _Svg, x: float, y1: float, y2: float, label: str, cls: str) -> None:
    svg.add(f'<g class="{cls}">')
    svg.line(x, y1, x, y2, "dim")
    _arrow(svg, x, y1, 0, y1 - y2)
    _arrow(svg, x, y2, 0, y2 - y1)
    svg.text(x + 6, (y1 + y2) / 2 + 4, label, "dim-text")
    svg.add("</g>")


def _dim_h(svg: _Svg, y: float, x1: float, x2: float, label: str, cls: str) -> None:
    svg.add(f'<g class="{cls}">')
    svg.line(x1, y, x2, y, "dim")
    _arrow(svg, x1, y, x1 - x2, 0)
    _arrow(svg, x2, y, x2 - x1, 0)
    svg.text((x1 + x2) / 2, y - 5, label, "dim-text", "middle")
    svg.add("</g>")


def _title_block(svg: _Svg, geo: RoverGeometry, view: str, name: str, score: float | None) -> None:
    x, y = svg.w - 16, svg.h - 30
    svg.text(16, 24, f"{view} VIEW", "label")
    svg.text(16, 38, name, "meta")
    svg.text(x, y, f"{geo.design_hash}", "meta", "end")
    line2 = f"{geo.total_mass_kg:.1f} kg  {geo.wheel_count} wheels"
    if score is not None:
        line2 += f"  score {score:.3f}"
    svg.text(x, y + 14, line2, "meta", "end")


def _scale_bar(svg: _Svg, s: float) -> None:
    for meters in (0.1, 0.25, 0.5, 1.0, 2.0):
        if meters * s >= 60:
            break
    x0, y0 = 16, svg.h - 18
    svg.add('<g class="scale-bar">')
    svg.line(x0, y0, x0 + meters * s, y0, "ground")
    svg.line(x0, y0 - 4, x0, y0 + 4, "ground")
    svg.line(x0 + meters * s, y0 - 4, x0 + meters * s, y0 + 4, "ground")
    svg.text(x0 + meters * s + 6, y0 + 4, f"{meters:g} m", "dim-text")
    svg.add("</g>")


def _side_extent(geo: RoverGeometry) -> tuple[float, float]:
    """Horizontal drawing extent incl. arm envelope and the clearance dimension."""
    lo, hi = geo.x_extent
    arm_hi = geo.shoulder_x + geo.arm_reach_m * math.cos(math.radians(20))
    return lo - 0.05, max(hi + 0.35, arm_hi + 0.05)


def auto_scale(geo: RoverGeometry, w: int = W_PX, h: int = H_PX) -> float:
    """Pixels per metre that fit the side view of ``geo`` in a ``w`` x ``h`` canvas."""
    lo, hi = _side_extent(geo)
    span_x = hi - lo
    span_z = geo.z_top + 0.25
    return min((w - 2 * MARGIN) / span_x, (h - 2 * MARGIN - 30) / span_z)


def render_side(
    design: Design,
    cat: Catalog,
    scale: float | None = None,
    name: str | None = None,
    score: float | None = None,
    width: int = W_PX,
    height: int = H_PX,
) -> str:
    """Side-view engineering schematic of a design as an SVG string."""
    geo = layout(design, cat)
    s = scale or auto_scale(geo, width, height)
    lo, hi = _side_extent(geo)
    cx = (width - (hi - lo) * s) / 2 - lo * s
    gy = height - MARGIN - 18

    def X(x: float) -> float:
        return cx + x * s

    def Z(z: float) -> float:
        return gy - z * s

    title = name or "Rover design"
    svg = _Svg(width, height, s, "side", geo, f"Side view schematic: {title}")
    r = geo.wheel_radius_m

    # ground + hatching
    svg.add('<g class="ground-group">')
    svg.line(MARGIN / 2, gy, width - MARGIN / 2, gy, "ground")
    for i in range(int((width - MARGIN) / 10)):
        x = MARGIN / 2 + i * 10
        svg.line(x, gy, x - 6, gy + 6, "hatch")
    svg.add("</g>")

    # arm envelope (behind everything)
    sx, sz = X(geo.shoulder_x), Z(geo.shoulder_z)
    R = geo.arm_reach_m * s
    a0, a1 = math.radians(-80), math.radians(20)
    pts = []
    for i in range(41):
        a = a0 + (a1 - a0) * i / 40
        px, pz = sx + R * math.cos(a), sz - R * math.sin(a)
        pts.append((px, min(pz, gy)))
    svg.add(
        f'<path class="arm-envelope" data-reach-m="{_m(geo.arm_reach_m)}" d="M{_f(sx)},{_f(sz)} '
        + " ".join(f"L{_f(u)},{_f(v)}" for u, v in pts)
        + ' Z"/>'
    )

    # suspension
    top_z = geo.body_top_z
    hubs = [(X(x), Z(r)) for x in geo.wheel_x]
    svg.add(f'<g class="suspension" data-kind="{geo.suspension_kind}">')
    if geo.suspension_kind == "rocker_bogie" and len(hubs) >= 3:
        piv = (X(0.08 * geo.wheelbase_m), Z(geo.clearance_m + 0.12 * geo.body_height_m))
        rest = hubs[1:]
        bx = sum(h[0] for h in rest[-2:]) / 2
        bz = Z(r + 0.45 * (geo.clearance_m + 0.12 * geo.body_height_m - r))
        svg.line(piv[0], piv[1], hubs[0][0], hubs[0][1], "suspension-link rocker")
        svg.line(piv[0], piv[1], bx, bz, "suspension-link rocker")
        for h in rest[-2:]:
            svg.line(bx, bz, h[0], h[1], "suspension-link bogie")
        for h in rest[:-2]:
            svg.line(piv[0], piv[1], h[0], h[1], "suspension-link rocker")
        svg.add(f'<circle class="pivot" cx="{_f(piv[0])}" cy="{_f(piv[1])}" r="3.5"/>')
        svg.add(f'<circle class="pivot" cx="{_f(bx)}" cy="{_f(bz)}" r="3"/>')
    elif geo.suspension_kind == "rocker_bogie":
        piv = (X(0.0), Z(geo.clearance_m + 0.12 * geo.body_height_m))
        for h in hubs:
            svg.line(piv[0], piv[1], h[0], h[1], "suspension-link rocker")
        svg.add(f'<circle class="pivot" cx="{_f(piv[0])}" cy="{_f(piv[1])}" r="3.5"/>')
    else:
        for (hx, hz), x in zip(hubs, geo.wheel_x):
            ax = X(max(min(x, geo.body_length_m / 2 - 0.05), -geo.body_length_m / 2 + 0.05))
            svg.line(ax, Z(geo.clearance_m), hx, hz, "suspension-link strut")
    svg.add("</g>")

    # chassis
    svg.add(
        f'<rect class="chassis" x="{_f(X(-geo.body_length_m / 2))}" y="{_f(Z(top_z))}" '
        f'width="{_f(geo.body_length_m * s)}" height="{_f(geo.body_height_m * s)}" '
        f'data-length-m="{_m(geo.body_length_m)}"/>'
    )

    # power
    if geo.power_kind == "solar":
        t = math.radians(geo.array_tilt_deg)
        half = geo.array_length_m / 2
        thick = max(0.025, 0.012 * geo.array_length_m)
        pz = geo.deck_z + 0.03
        dx, dz = math.cos(t), math.sin(t)
        corners = [(-half, 0), (half, 0), (half, thick), (-half, thick)]
        poly = [(X(u * dx - v * dz), Z(pz + u * dz + v * dx)) for u, v in corners]
        svg.line(X(0), Z(top_z), X(0), Z(pz), "mast")
        svg.add(
            f'<polygon class="power solar-array" data-tilt-deg="{_f(geo.array_tilt_deg)}" '
            f'data-length-m="{_m(geo.array_length_m)}" points="' + " ".join(f"{_f(a)},{_f(b)}" for a, b in poly) + '"/>'
        )
    else:
        d, length = geo.rtg_dims_m
        rx, rz = geo.rtg_center
        ang = -30.0
        svg.add(
            f'<g class="power rtg-group" transform="rotate({_f(ang)} {_f(X(rx))} {_f(Z(rz))})">'
            f'<rect class="rtg" x="{_f(X(rx - length / 2))}" y="{_f(Z(rz + d / 2))}" '
            f'width="{_f(length * s)}" height="{_f(d * s)}" rx="3"/>'
        )
        for i in range(1, 6):
            fx = X(rx - length / 2 + i * length / 6)
            svg.line(fx, Z(rz + d / 2) - 5, fx, Z(rz - d / 2) + 5, "fin")
        svg.add("</g>")

    # comms dish on deck
    cxp = X(geo.comms_xy[0])
    svg.add(f'<ellipse class="comms" cx="{_f(cxp)}" cy="{_f(Z(top_z) - 5)}" rx="{_f(max(6, 0.12 * s))}" ry="3"/>')

    # mast + camera head
    head_w = max(7.0, min(0.16, 0.22 * geo.body_length_m) * s)
    head_h = max(4.0, head_w * 0.55)
    if geo.camera_on_body:
        hx, hz = X(geo.body_length_m / 2) - head_w * 0.6, Z(min(geo.mast_height_m, top_z))
        svg.add(f'<g class="mast" data-height-m="{_m(geo.mast_height_m)}">')
    else:
        mx = X(geo.mast_x)
        svg.add(f'<g class="mast" data-height-m="{_m(geo.mast_height_m)}">')
        svg.line(mx, Z(top_z), mx, Z(geo.mast_height_m) + head_h / 2, "mast")
        hx, hz = mx - head_w / 2, Z(geo.mast_height_m)
    svg.add(
        f'<rect class="camera-head" x="{_f(hx)}" y="{_f(hz - head_h / 2)}" '
        f'width="{_f(head_w)}" height="{_f(head_h)}" rx="1.5"/></g>'
    )

    # stowed arm
    ex, ez = sx + 0.28 * R, sz + 0.10 * R
    wx, wz = sx + 0.08 * R, min(sz + 0.25 * R, gy - 0.25 * r * s)
    svg.add(f'<polyline class="arm" points="{_f(sx)},{_f(sz)} {_f(ex)},{_f(ez)} {_f(wx)},{_f(wz)}"/>')

    # wheels (near side)
    for hx2, hz2 in hubs:
        svg.add(
            f'<circle class="wheel" cx="{_f(hx2)}" cy="{_f(hz2)}" r="{_f(r * s)}" '
            f'data-diameter-m="{_m(geo.wheel_diameter_m)}"/>'
        )
        for i in range(12):
            a = i * math.pi / 6
            svg.line(
                hx2 + math.cos(a) * r * s * 0.86,
                hz2 + math.sin(a) * r * s * 0.86,
                hx2 + math.cos(a) * r * s,
                hz2 + math.sin(a) * r * s,
                "grouser",
            )
        svg.add(f'<circle class="hub" cx="{_f(hx2)}" cy="{_f(hz2)}" r="{_f(max(2.0, r * s * 0.12))}"/>')

    # dimensions
    front = X(max(geo.wheelbase_m / 2 + r, geo.body_length_m / 2)) + 22
    svg.line(X(geo.body_length_m / 2), Z(geo.clearance_m), front + 6, Z(geo.clearance_m), "ext")
    _dim_v(svg, front, gy, Z(geo.clearance_m), f"{geo.clearance_m:.2f} m", "dim-clearance")
    wy = gy + 24
    x_f, x_r = hubs[0][0], hubs[-1][0]
    svg.line(x_f, hubs[0][1], x_f, wy + 4, "ext")
    svg.line(x_r, hubs[-1][1], x_r, wy + 4, "ext")
    _dim_h(svg, wy, x_r, x_f, f"{geo.wheelbase_m:.2f} m", "dim-wheelbase")

    _scale_bar(svg, s)
    _title_block(svg, geo, "SIDE", title, score)
    return svg.done()


_VAR = re.compile(r"var\(--[a-z0-9-]+,\s*([^()]+(?:\([^()]*\))?)\)")


def flatten_vars(svg: str) -> str:
    """Replace ``var(--x, fallback)`` with its fallback, for renderers without CSS variables
    (resvg/PNG export, some image viewers)."""
    return _VAR.sub(lambda m: m.group(1).strip(), svg)


def _top_extent(geo: RoverGeometry) -> tuple[float, float, float]:
    lo, hi = geo.x_extent
    half_y = max(geo.track_width_m / 2 + geo.wheel_width_m / 2, geo.body_width_m / 2, geo.array_width_m / 2)
    return lo - 0.05, hi + 0.05, half_y


def render_top(
    design: Design,
    cat: Catalog,
    scale: float | None = None,
    name: str | None = None,
    score: float | None = None,
    width: int = W_PX,
    height: int = H_PX,
) -> str:
    """Plan view: footprint, wheels, track width, array outline, mast, CoM marker."""
    geo = layout(design, cat)
    lo, hi, half_y = _top_extent(geo)
    span_x, span_y = hi - lo + 0.5, 2 * half_y + 0.4
    s = scale or min((width - 2 * MARGIN) / span_x, (height - 2 * MARGIN - 40) / span_y)
    ox = (width - (hi - lo) * s) / 2 - lo * s - 0.2 * s
    oy = height / 2 - 6

    def X(x: float) -> float:
        return ox + x * s

    def Y(y: float) -> float:
        return oy - y * s

    title = name or "Rover design"
    svg = _Svg(width, height, s, "top", geo, f"Top view schematic: {title}")
    svg.head = svg.head.replace(">", f' data-origin-x="{_f(ox)}" data-origin-y="{_f(oy)}">', 1)

    svg.line(X(lo) - 10, oy, X(hi) + 10, oy, "centerline")

    # suspension rails along each side
    for side in (1, -1):
        y = side * geo.track_width_m / 2
        svg.line(X(geo.wheel_x[-1]), Y(y), X(geo.wheel_x[0]), Y(y), "suspension-link")
        svg.line(X(0), Y(side * geo.body_width_m / 2), X(0), Y(y), "suspension-link")

    # body footprint
    svg.add(
        f'<rect class="chassis" x="{_f(X(-geo.body_length_m / 2))}" y="{_f(Y(geo.body_width_m / 2))}" '
        f'width="{_f(geo.body_length_m * s)}" height="{_f(geo.body_width_m * s)}"/>'
    )

    # power
    if geo.power_kind == "solar":
        al, aw = geo.array_length_m, geo.array_width_m
        foreshort = math.cos(math.radians(geo.array_tilt_deg))
        svg.add(
            f'<rect class="power array-outline" x="{_f(X(-al / 2 * foreshort))}" y="{_f(Y(aw / 2))}" '
            f'width="{_f(al * foreshort * s)}" height="{_f(aw * s)}" '
            f'data-length-m="{_m(al)}" data-width-m="{_m(aw)}"/>'
        )
    else:
        d, length = geo.rtg_dims_m
        rx, _ = geo.rtg_center
        proj = length * math.cos(math.radians(30))
        svg.add(
            f'<rect class="power rtg" x="{_f(X(rx - proj / 2))}" y="{_f(Y(d / 2))}" '
            f'width="{_f(proj * s)}" height="{_f(d * s)}" rx="3"/>'
        )

    # comms + mast
    cx_, cy_ = geo.comms_xy
    svg.add(f'<circle class="comms" cx="{_f(X(cx_))}" cy="{_f(Y(cy_))}" r="{_f(max(5, 0.12 * s))}"/>')
    mx = geo.body_length_m / 2 if geo.camera_on_body else geo.mast_x
    svg.add(f'<circle class="camera-head mast" cx="{_f(X(mx))}" cy="{_f(Y(0))}" r="{_f(max(3.5, 0.06 * s))}"/>')

    # wheels
    for x in geo.wheel_x:
        for y in (geo.track_width_m / 2, -geo.track_width_m / 2):
            svg.add(
                f'<rect class="wheel-top" x="{_f(X(x - geo.wheel_radius_m))}" '
                f'y="{_f(Y(y + geo.wheel_width_m / 2))}" width="{_f(geo.wheel_diameter_m * s)}" '
                f'height="{_f(geo.wheel_width_m * s)}" rx="2" data-diameter-m="{_m(geo.wheel_diameter_m)}"/>'
            )

    # CoM marker: quartered circle (drafting convention)
    cx, cy = X(geo.com[0]), Y(geo.com[1])
    rr = 7.0
    svg.add(
        f'<g class="com" data-x-m="{_m(geo.com[0])}" data-y-m="{_m(geo.com[1])}" '
        f'data-z-m="{_m(geo.com[2])}" data-cx="{_f(cx)}" data-cy="{_f(cy)}">'
        f'<circle class="com-ring" cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(rr)}"/>'
        f'<path class="com-q" d="M{_f(cx)},{_f(cy)} L{_f(cx)},{_f(cy - rr)} A{_f(rr)},{_f(rr)} 0 0 1 {_f(cx + rr)},{_f(cy)} Z"/>'
        f'<path class="com-q" d="M{_f(cx)},{_f(cy)} L{_f(cx)},{_f(cy + rr)} A{_f(rr)},{_f(rr)} 0 0 1 {_f(cx - rr)},{_f(cy)} Z"/>'
        "</g>"
    )
    svg.text(cx, cy + rr + 14, f"CoM  h {geo.com[2]:.2f} m", "dim-text", "middle")

    # track width dimension (right of the vehicle)
    dx = X(hi) + 22
    yl, yr = Y(geo.track_width_m / 2), Y(-geo.track_width_m / 2)
    svg.line(X(geo.wheel_x[0] + geo.wheel_radius_m), yl, dx + 6, yl, "ext")
    svg.line(X(geo.wheel_x[0] + geo.wheel_radius_m), yr, dx + 6, yr, "ext")
    _dim_v(svg, dx, yr, yl, f"{geo.track_width_m:.2f} m", "dim-track")

    _scale_bar(svg, s)
    _title_block(svg, geo, "TOP", title, score)
    return svg.done()
