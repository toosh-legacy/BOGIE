"""Data and provenance: training corpus builder, experience log, real-world importers, run folders.

Anything written to ``runs/`` goes through ``runs.new_run`` or ``datagen`` so it carries
the catalog version, code hash and git commit that produced it.
"""

__all__ = ["datagen", "experience", "external_data", "runs"]
