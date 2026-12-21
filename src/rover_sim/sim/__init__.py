"""Fast mission simulator: terrain, terramechanics, environment, vectorized physics.

``simulator.simulate_batch`` drives N designs over one seeded traverse; ``physics`` and
``terramechanics`` hold the closed-form models, ``environment`` the per-sol weather and
ageing, and ``jax_physics`` a jit/vmap/grad port of the same equations.
"""

__all__ = ["environment", "jax_physics", "physics", "simulator", "terrain", "terramechanics"]
