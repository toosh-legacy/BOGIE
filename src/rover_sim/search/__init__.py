"""Design search and repair: genetic search, BoTorch knobs, closed loop, warm start, self-fixing, LLM critic.

Every search returns designs that were simulated; predictions only rank candidates.
"""

__all__ = ["bo", "experiments", "fixing", "genetic", "learning", "llm"]
