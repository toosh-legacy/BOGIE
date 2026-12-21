"""Gallery export (F2.3): render N designs to a contact sheet.

Writes, into `out_dir`:

    gallery.json        manifest the web app reads (hash, label, score, mass, failure mode, svg paths)
    svg/<hash>-side.svg
    svg/<hash>-top.svg
    index.html          self-contained static contact sheet (works from disk, no build step)
    contact-sheet.png   optional raster sheet (needs the `png` extra: resvg-py + Pillow)

Scores and failure modes are passed in by the caller from real simulator or
surrogate output; this module never invents them.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from rover_sim.catalog.design import Design
from rover_sim.catalog.parts import Catalog
from rover_sim.geometry.layout import layout
from rover_sim.geometry.schematic import flatten_vars, render_side, render_top


@dataclass
class GalleryEntry:
    """One design to render, with its label, score and failure mode."""

    design: Design
    label: str = ""
    score: float | None = None
    failure_mode: str | None = None
    score_kind: str = "simulated"  # or "predicted" - the UI must label predictions
    extra: dict = field(default_factory=dict)


PAGE_CSS = """
:root{
  --paper:#f2ede1;--sheet:#faf7ef;--rail:#e7dbbd;--ink:#1f2328;--ink-2:#4a4f55;--ink-3:#7b7f84;
  --contour:#9c7a55;--rule:#d8cdb4;--ochre:#c08326;--rust:#a3412a;--sage:#6f8460;--basalt:#4c5a68;
  --body:#e9e3d4;--cell:#33506b;--signal:#a3412a;
  color-scheme:light;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --paper:#16191b;--sheet:#1d2124;--rail:#24282b;--ink:#e9e3d3;--ink-2:#b9b3a5;--ink-3:#8b877d;
  --contour:#a88a66;--rule:#34393d;--ochre:#d49a3e;--rust:#d0694d;--sage:#93a884;--basalt:#8a9bab;
  --body:#2a2f33;--cell:#6f93b5;--signal:#e0805f;color-scheme:dark}}
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0;color:var(--ink);background:var(--paper);
  font:400 14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-variant-numeric:tabular-nums}
::selection{background:var(--ochre);color:#fff}
header{padding:28px 24px 18px;border-bottom:1px solid var(--rule);background:var(--rail)}
h1{margin:0;font-size:20px;font-weight:650;letter-spacing:-.01em}
.prov{margin-top:6px;color:var(--ink-2);font-size:12px}
main{padding:20px 16px 48px;display:grid;gap:16px;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr))}
figure{margin:0;background:var(--sheet);border:1px solid var(--rule);border-radius:4px;overflow:hidden}
figure svg{display:block;width:100%;height:auto}
figure svg .bg{fill:var(--sheet)}
.views{display:grid;grid-template-columns:1fr}
.views svg+svg{border-top:1px dashed var(--rule)}
figcaption{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline;padding:10px 12px 12px;border-top:1px solid var(--rule);font-size:12px;color:var(--ink-2)}
figcaption b{color:var(--ink);font-weight:600;font-size:13px;margin-right:auto}
.k{font-variant-caps:all-small-caps;letter-spacing:.04em;color:var(--ink-3)}
.mode{font-weight:600}
.mode.ok{color:var(--sage)}.mode.fail{color:var(--rust)}
.pred{color:var(--contour)}
code{font:500 11px ui-monospace,Menlo,Consolas,monospace;color:var(--ink-2)}
"""


def _caption(e: GalleryEntry, mass: float) -> str:
    bits = [
        f"<b>{escape(e.label or 'Design')}</b>",
        f"<code>{e.design.hash}</code>",
        f'<span><span class="k">mass</span> {mass:.1f} kg</span>',
    ]
    if e.score is not None:
        if e.score_kind == "predicted":
            bits.append(f'<span class="pred">predicted score {e.score:.3f}</span>')
        else:
            bits.append(f"<span>score {e.score:.3f}</span>")
    if e.failure_mode:
        ok = e.failure_mode == "SUCCESS"
        bits.append(f'<span class="mode {"ok" if ok else "fail"}">{escape(e.failure_mode)}</span>')
    return "<figcaption>" + " ".join(bits) + "</figcaption>"


def export_gallery(
    entries: list[GalleryEntry],
    cat: Catalog,
    out_dir: Path | str,
    title: str = "BOGIE gallery",
    provenance: str = "",
    png: bool = True,
    shared_scale: bool = False,
) -> Path:
    """Render entries to side/top SVGs, a gallery.json manifest, an HTML sheet and an optional PNG."""
    out = Path(out_dir)
    (out / "svg").mkdir(parents=True, exist_ok=True)
    geos = [layout(e.design, cat) for e in entries]
    scale_side = scale_top = None
    if shared_scale and entries:
        from rover_sim.geometry.schematic import auto_scale

        scale_side = min(auto_scale(g) for g in geos)
        scale_top = scale_side

    manifest = {"title": title, "catalog_version": cat.version, "provenance": provenance, "entries": []}
    figures, svgs_for_png = [], []
    for e, g in zip(entries, geos):
        side = render_side(e.design, cat, scale=scale_side, name=e.label or None, score=e.score)
        top = render_top(e.design, cat, scale=scale_top, name=e.label or None, score=e.score)
        sp, tp = out / "svg" / f"{e.design.hash}-side.svg", out / "svg" / f"{e.design.hash}-top.svg"
        sp.write_text(side, encoding="utf-8", newline="\n")
        tp.write_text(top, encoding="utf-8", newline="\n")
        manifest["entries"].append(
            {
                "hash": e.design.hash,
                "label": e.label,
                "score": e.score,
                "score_kind": e.score_kind,
                "failure_mode": e.failure_mode,
                "mass_kg": round(g.total_mass_kg, 3),
                "design": e.design.model_dump(),
                "side_svg": f"svg/{sp.name}",
                "top_svg": f"svg/{tp.name}",
                **e.extra,
            }
        )
        figures.append(
            f'<figure id="d-{e.design.hash}"><div class="views">{side}{top}</div>{_caption(e, g.total_mass_kg)}</figure>'
        )
        svgs_for_png.append(side)

    (out / "gallery.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    prov = escape(provenance or f"catalog {cat.version}")
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{PAGE_CSS}</style></head><body>"
        f'<header><h1>{escape(title)}</h1><div class="prov">{len(entries)} designs · {prov}</div></header>'
        f"<main>{''.join(figures)}</main></body></html>"
    )
    path = out / "index.html"
    path.write_text(html, encoding="utf-8", newline="\n")
    if png and svgs_for_png:
        contact_sheet_png(svgs_for_png, out / "contact-sheet.png")
    return path


def contact_sheet_png(svgs: list[str], path: Path, cols: int = 3) -> Path:
    """Rasterize SVGs into a single PNG contact sheet (needs the ``png`` extra)."""
    import resvg_py
    from PIL import Image

    ims = [
        Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=flatten_vars(s))))).convert("RGB") for s in svgs
    ]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), "#f2ede1")
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(path, optimize=True)
    return path
