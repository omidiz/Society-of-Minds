"""Randomness that depends only on the seed and on where we are in the run.

There is no generator state to save: any day of any run can be recomputed, resumed or
forked, and adding a new random decision never shifts the existing ones.
"""

import hashlib
import random


def rng(seed: int, *keys: object) -> random.Random:
    material = "|".join([str(seed), *map(str, keys)])
    return random.Random(int.from_bytes(hashlib.sha256(material.encode()).digest()[:8]))
