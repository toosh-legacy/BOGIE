"""Higher-fidelity tiers: MuJoCo cross-checks, CAD-built route drives, multi-fidelity loop.

These modules are opt-in (``pip install -e .[physics,cad]``) and never run inside the fast
simulator; they verify its answers.
"""

__all__ = ["mujoco_check", "mujoco_rover", "multifidelity", "verify"]
