# Phase 2: Schematic renderer

## What we built

- `geometry.layout(design, catalog)` places every part in 3D (x forward, y left, z up) and computes the centre of mass from per-part masses.
- `schematic.render_side` and `render_top` draw engineering-style SVGs from that layout: rocker-bogie links or struts, wheels at true diameter, tilted array or RTG, mast and camera, arm envelope, clearance, wheelbase and track dimensions, a CoM marker and a scale bar.
- `gallery.export_gallery` writes a contact sheet: a JSON manifest for the web app, per-design SVGs, a static HTML page and a PNG sheet.
- A Playwright helper (`tools/shoot.py`) screenshots pages at desktop and mobile widths, in light and dark.

## Concepts you now own

**Rocker-bogie geometry.** Each side has a *rocker* pivoting on the body: one end holds the front wheel, the other end holds a *bogie*, which carries the middle and rear wheels on its own pivot. There are no springs, so all six wheels stay loaded on uneven ground, and a wheel can climb an obstacle about as tall as its diameter while the others push. Lunokhod used 8 independently sprung wheels instead, which is why its drawing shows struts.
*Try:* render `lunokhod1` and `perseverance` side by side and compare how the load paths are drawn.

**CoM and stability.** Tip-over on a side slope happens when the CoM's ground projection leaves the support polygon, roughly when tan(slope) > (track/2)/CoM height. A tall mast, a deck-mounted array and a heavy body all raise the CoM. The top view prints `h`, the CoM height, because Phase 3's stability margin is computed from exactly that number.
*Try:* change `mast_perseverance` height to 3.5 m in a copy of the catalog and watch the CoM `h` rise.

**Schematic as spec.** The drawing reads the same `layout()` the simulator will read, so there is nowhere for the picture and the physics to disagree. The `data-*` attributes on SVG elements (wheel diameter, CoM) are what the tests check: the drawing is tested like code.

## Decisions and trade-offs

- **Pure-Python SVG**, with no matplotlib and no CAD dependency. Output is small and diffable, can be inlined in HTML, and can be re-themed with CSS variables. `flatten_vars` makes the same SVG usable by renderers that don't understand CSS variables (resvg for PNG).
- **One shared layout function** instead of separate drawing and physics geometry. The cost is that layout heuristics (pivot height, where the RTG sits) also affect CoM, so they are documented as estimates.
- **Snapshot test** on Perseverance's side view catches accidental drawing changes. Regenerate it intentionally with `UPDATE_SNAPSHOTS=1`.
- **Frontend stack:** you chose Vite + React for the main app. The Python HTML page stays as a zero-build fallback and test target. The visual direction is a planetary geologic map sheet (recorded in `.impeccable/surfaces/`), and its signature is the traverse strip, which lands with Phase 3 data.

## Check yourself

1. Why does a rocker-bogie keep all six wheels on the ground without springs, and what does that buy on rocks?
2. Which three parts in the catalog move Perseverance's CoM height the most?
3. Why test SVG `data-*` attributes instead of comparing images?

## Where it can break

- Part placement (pivot heights, mast position, comms offset) is heuristic. CoM is credible to within a few centimetres, not exact.
- Synthetic designs can mix parts into odd shapes, for example a huge array on a small body. The drawing shows the oddity honestly, but labels can collide.
- The side view shows only the near-side wheels, and the arm is drawn stowed, with its reach shown only as an envelope.
