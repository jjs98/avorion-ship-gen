"""Find the guns and cockpits in the pictures of a ship with OWLv2, which looks for what words describe."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from avogen.shape.setup import MODELS_DIR

FILE, COCKPITS = "guns.json", "cockpits.json"  # in the folder of a job: boxes by image number
_GUNS = (
    "a gun turret", "a turret with gun barrels", "a quad laser cannon", "a naval gun turret",
    "a machine gun")
# what looks similar: a box counts only if no other word fits better
_OTHERS = (
    "a radar dish", "a satellite dish", "an antenna", "a cockpit window", "a rocket engine nozzle",
    "an exhaust pipe", "a wing", "a hatch", "a spaceship", "a round vent", "a hull panel",
    "a jet engine")
# the same for cockpits
_COCKPITS = (
    "a cockpit", "a cockpit window", "a glass cockpit canopy", "a spaceship cockpit with windows",
    "a ship's bridge with windows")
_NO_COCKPITS = (
    "a gun turret", "a radar dish", "a satellite dish", "an antenna", "a rocket engine nozzle",
    "an exhaust pipe", "a wing", "a hatch", "a spaceship", "a round vent", "a hull panel",
    "a jet engine")
_LEAST = 0.15
# sides of a box as shares of the longer side of the ship
_SMALLEST, _LARGEST = 0.01, 0.25
_SAME = 0.3  # boxes that overlap by this share mean the same gun
_BATCH = 4
# People are of one size: a cockpit that is found for sure is about 0.2 of the length of a fighter
# and 0.04 of a ship such as the Enterprise.
_SURE, _GIANT = 0.5, 0.07


def find(cutouts: dict[int, Image.Image]) -> tuple[dict[int, list], dict[int, list]]:
    """[score, left, top, right, bottom] in pixels by image number, of every gun and of every
    cockpit."""
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    folder = str(MODELS_DIR / "OWLv2")
    processor = Owlv2Processor.from_pretrained(folder, local_files_only=True)
    model = Owlv2ForObjectDetection.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.float16).to("cuda").eval()

    def look(parts, words):
        inputs = processor(
            text=[words] * len(parts), images=parts, return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            found = model(**inputs)
        return (found.logits.float().sigmoid().cpu().numpy(),
                found.pred_boxes.float().cpu().numpy())

    return tuple(
        {n: _in_picture(picture, lambda parts: look(parts, [*wanted, *others]), len(wanted))
         for n, picture in cutouts.items()}
        for wanted, others in ((_GUNS, _OTHERS), (_COCKPITS, _NO_COCKPITS)))


def _in_picture(rgba: Image.Image, look, wanted: int) -> list:
    """look: the scores of all words and the boxes; the first `wanted` words count."""
    ys, xs = np.nonzero(np.asarray(rgba.convert("RGBA"))[..., 3] > 127)
    if not len(xs):
        return []
    rgb = rgba.convert("RGB")
    tiles = _tiles(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    longer = max(tiles[0][2] - tiles[0][0], tiles[0][3] - tiles[0][1])
    found = []
    for start in range(0, len(tiles), _BATCH):
        batch = tiles[start:start + _BATCH]
        for tile, scores, boxes in zip(batch, *look([rgb.crop(tile) for tile in batch])):
            # the model sees the tile filled up to a square
            side = max(tile[2] - tile[0], tile[3] - tile[1])
            gun, other = scores[:, :wanted].max(1), scores[:, wanted:].max(1)
            for k in np.flatnonzero((gun > _LEAST) & (gun > other)):
                x, y, width, height = boxes[k] * side
                if (max(width, height) < _LARGEST * longer
                        and min(width, height) > _SMALLEST * longer):
                    found.append([float(gun[k]), *(float(v) for v in (
                        tile[0] + x - width / 2, tile[1] + y - height / 2,
                        tile[0] + x + width / 2, tile[1] + y + height / 2))])
    kept = []
    for box in sorted(found, reverse=True):
        if all(_overlap(box[1:], other[1:]) < _SAME for other in kept):
            kept.append(box)
    return kept


def _tiles(left: int, top: int, right: int, bottom: int) -> list[tuple]:
    """The whole ship, then overlapping parts of half its length: guns are small."""
    size = max((max(right - left, bottom - top)) // 2, 2)
    return [(left, top, right, bottom)] + [
        (x, y, min(x + size, right), min(y + size, bottom))
        for x in range(left, max(right - size // 2, left + 1), size // 2)
        for y in range(top, max(bottom - size // 2, top + 1), size // 2)]


def _overlap(one, other) -> float:
    width = min(one[2], other[2]) - max(one[0], other[0])
    height = min(one[3], other[3]) - max(one[1], other[1])
    shared = max(width, 0) * max(height, 0)
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in (one, other))
    return shared / max(area - shared, 1e-9)


def is_giant(cockpits: dict[int, list], lengths: dict[int, float]) -> bool:
    """Whether the ship is meant to be huge. lengths: its longer side in pixels by image number."""
    best = max(((box, lengths[n]) for n, boxes in cockpits.items() if lengths.get(n)
                for box in boxes), key=lambda found: found[0][0], default=None)
    if best is None or best[0][0] < _SURE:
        return False
    (_, left, top, right, bottom), length = best
    return max(right - left, bottom - top) < _GIANT * length


def save(folder: Path, guns: dict[int, list], file: str = FILE) -> None:
    (folder / file).write_text(json.dumps(guns), encoding="utf-8")


def load(folder: Path, file: str = FILE) -> dict[int, list]:
    """What save wrote; empty for a job without."""
    try:
        found = json.loads((folder / file).read_text(encoding="utf-8"))
        return {int(n): [[float(v) for v in box] for box in boxes] for n, boxes in found.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}
