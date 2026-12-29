"""A ship with a part on one side only (a cockpit, say) gets its middle back.

Its hull is mirrored at x = 0, but the part moves the centre of mass and the middle of the bounds
away from there, and the game may take either for the middle of the ship. So some hull on the
other side becomes armour, which is heavier, and one plate there reaches out a little further.
"""

from collections import Counter
from dataclasses import replace

from avogen.interior.values import load_data, part_of, usable_material
from avogen.shipfile import Block

# share of the blocks with a mirror image from which on x = 0 is the middle of the hull
_MIRRORED = 0.8
# a plate is widened by at most this share of the ship's width
_WIDER = 0.03
# a centre of mass this close to the middle is left as it is, as a share of the width
_CLOSE = 1e-4


def centred(blocks: list[Block], armor_of: dict[int, int]) -> list[Block]:
    """The blocks with centre of mass and bounds at x = 0 as far as possible. armor_of: the
    armour type for every type of hull that may be exchanged; empty: none is."""
    if not _mirrored(blocks):
        return blocks
    blocks = _widened(blocks)
    data = load_data()

    def moment(block: Block) -> tuple[float, float]:
        part, _ = part_of(block, data)
        mass = data["components"][part.name]["density"][part.material] * part.volume
        return mass, mass * part.centre[0]

    masses, moments = zip(*map(moment, blocks))
    width = max(b.upper[0] for b in blocks) - min(b.lower[0] for b in blocks)
    # positive: missing on the right
    side = -1 if sum(moments) > 0 else 1
    missing = abs(sum(moments))
    if missing <= _CLOSE * width * sum(masses):
        return blocks
    gains = []
    for k, block in enumerate(blocks):
        if block.type in armor_of and min(side * block.lower[0], side * block.upper[0]) >= 0:
            heavier = replace(block, type=armor_of[block.type], material=usable_material(
                data["components"]["Armor"]["materials"], block.material))
            gains.append((side * (moment(heavier)[1] - moments[k]), k, heavier))
    blocks = list(blocks)
    for gain, k, heavier in sorted(gains, key=lambda g: (-g[0], g[1])):
        if 0 < gain <= missing:
            blocks[k] = heavier
            missing -= gain
    return blocks


def _mirrored(blocks: list[Block]) -> bool:
    def key(low: float, high: float, block: Block) -> tuple:
        return tuple(round(v, 3) + 0.0 for v in (
            low, high, *block.lower[1:], *block.upper[1:]))

    places = Counter(key(b.lower[0], b.upper[0], b) for b in blocks)
    twins = sum(key(-b.upper[0], -b.lower[0], b) in places for b in blocks)
    return twins >= _MIRRORED * len(blocks)


def _widened(blocks: list[Block]) -> list[Block]:
    """The narrower side with its outermost plate as far out as the other side reaches."""
    low, high = min(b.lower[0] for b in blocks), max(b.upper[0] for b in blocks)
    more = -low - high  # positive: the left side reaches further out
    if not 1e-6 < abs(more) <= _WIDER * (high - low):
        return blocks
    edge = high if more > 0 else low
    plates = [k for k, b in enumerate(blocks) if b.type == 1
              and abs((b.upper if more > 0 else b.lower)[0] - edge) < 1e-6]
    if not plates:
        return blocks
    # the smallest face: the least change
    chosen = min(plates, key=lambda k: blocks[k].size[1] * blocks[k].size[2])
    block = blocks[chosen]
    if more > 0:
        block = replace(block, upper=(-low, *block.upper[1:]))
    else:
        block = replace(block, lower=(-high, *block.lower[1:]))
    return [block if k == chosen else b for k, b in enumerate(blocks)]
