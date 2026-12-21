"""Catalog and design space: parts, designs, compatibility rules, missions, bodies.

Everything here is configuration or pure data plumbing: YAML under ``catalog/`` becomes
typed Pydantic models, a design picks one part per slot, and ``compat`` rejects
invalid combinations before any simulation is spent on them.
"""

__all__ = ["bodies", "compat", "design", "experiment", "mission", "parts", "synthetic"]
