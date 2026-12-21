"""Geometry of a design: part layout and centre of mass, SVG schematics, OpenCascade CAD.

``layout`` is the single source of positions; the schematics, the stability model and
the CAD solids all read it, so drawing, physics and B-rep agree.
"""

__all__ = ["cad", "layout", "schematic"]
