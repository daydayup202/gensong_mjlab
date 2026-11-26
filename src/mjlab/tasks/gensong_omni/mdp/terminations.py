"""Termination terms for Gensong Omni unified locomotion."""

from __future__ import annotations

from mjlab.tasks.gensong_2w_stair.mdp.terminations import illegal_contact
from mjlab.tasks.velocity.mdp.terminations import out_of_terrain_bounds

__all__ = [
  "illegal_contact",
  "out_of_terrain_bounds",
]
