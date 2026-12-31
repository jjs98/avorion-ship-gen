"""Measure the shape of every block type by casting rays at single blocks in the game."""

import itertools
import json

from avogen.blockshapes import DEFAULT_LOOK, DEFAULT_UP, SHAPES_FILE, rotation_from_axes, shape_from_name
from avogen.calibration import probes
from avogen.calibration.server import CalibrationError
from avogen.shipfile import Block, Ship, Vec3, ship_to_xml

# half edge lengths of the measured block; all different, so that axes cannot be confused
HALF = (4, 6, 8)
AXES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
ORIENTATIONS = tuple(
    (look, up) for look, up in itertools.product(range(6), repeat=2) if look // 2 != up // 2
)
# the block type that shows each shape
SHAPE_TYPES = {
    "Box": "Hull",
    "Edge": "EdgeHull",
    "Corner": "CornerHull",
    "InnerCorner": "InnerCornerHull",
    "OuterCorner": "OuterCornerHull",
    "TwistedCorner1": "TwistedCorner1",
    "TwistedCorner2": "TwistedCorner2",
    "FlatCorner": "FlatCornerHull",
}
# Ray positions on a face, as fractions of the half edge. Every edge of a shape projects onto
# the rim or a diagonal of the face; |a| and |b| never match, so no ray grazes an edge.
FRACTIONS_A = (-0.8, -0.4, 0.0, 0.4, 0.8)
FRACTIONS_B = (-0.7, -0.3, 0.1, 0.5, 0.9)
MISS = -1.0
TOLERANCE = 0.03
SCAN_TIMEOUT_S = 180
NOTES = [
    "corners are numbered 4x + 2y + z (0 = lower, 1 = upper coordinate) at look=1, up=3",
    "volume_factors is the volume the game reports / box volume; costs and mass follow it "
    "(checked on Hull shapes only). "
    "For TwistedCorner1, TwistedCorner2 and FlatCorner the game reports 1/4, "
    "the shapes themselves have 1/6, 1/6 and 1/3",
    "assumed lists the types that cannot be measured; their shape is taken from their name",
]


def rays(half) -> list[tuple[Vec3, Vec3]]:
    """(origin, unit direction) of the rays at a block around (0, 0, 0), from all six sides."""
    result = []
    distance = 3 * max(half)
    for axis, side in itertools.product(range(3), (1, -1)):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for fraction_a, fraction_b in itertools.product(FRACTIONS_A, FRACTIONS_B):
            origin, direction = [0.0] * 3, [0.0] * 3
            origin[axis], direction[axis] = side * distance, -side
            origin[a], origin[b] = fraction_a * half[a], fraction_b * half[b]
            result.append((tuple(origin), tuple(direction)))
    return result


def corner_points(corners, half) -> list[Vec3]:
    return [tuple(h if corner & bit else -h for bit, h in zip((4, 2, 1), half)) for corner in corners]


def hit_distances(points: list[Vec3], cast: list) -> list[float]:
    """Distance of every ray to the convex hull of the points, MISS if it passes by."""
    planes = _face_planes(points)
    return [_hit(planes, origin, direction) for origin, direction in cast]


def all_corner_sets() -> list[tuple[int, ...]]:
    """Every set of box corners that encloses a volume."""
    return [
        corners
        for count in range(4, 9)
        for corners in itertools.combinations(range(8), count)
        if _face_planes(corner_points(corners, HALF))
    ]


def best_fit(hits: list[float], cast: list, corner_sets, half) -> tuple[tuple[int, ...], float]:
    """The corner set that explains most hits, and the share of rays it explains."""
    scored = (
        (_share(hit_distances(corner_points(corners, half), cast), hits), tuple(corners))
        for corners in corner_sets
    )
    share, corners = max(scored, key=lambda item: item[0])
    return corners, share


def scan(blocks: dict[str, Block], half) -> tuple[dict[str, list[float]], dict[str, str]]:
    """Cast rays(half) at every block in the game; returns hits and error messages by id."""
    cast = rays(half)
    entries = [{"id": key, "xml": ship_to_xml(Ship([block]))} for key, block in blocks.items()]
    hits, errors = {}, {}
    for start in range(0, len(entries), probes.GRID_CELLS):
        records = probes._probe(
            scans=entries[start:start + probes.GRID_CELLS], rays=cast, timeout_s=SCAN_TIMEOUT_S
        )
        hits.update({r["id"]: r["hits"] for r in records if r["kind"] == "scan"})
        errors.update({r["id"]: r["message"] for r in records if r["kind"] == "error"})
    missing = [key for key in blocks if key not in hits and key not in errors]
    if missing:
        raise CalibrationError(f"Without a result: {', '.join(missing[:10])}")
    wrong = [key for key, distances in hits.items() if len(distances) != len(cast)]
    if wrong:
        raise CalibrationError(f"The number of hits does not fit {len(cast)} rays: {', '.join(wrong[:10])}")
    return hits, errors


def single_block(type_id: int, look: int = DEFAULT_LOOK, up: int = DEFAULT_UP, half=HALF) -> Block:
    return Block(
        id=0, parent=-1, lower=tuple(-h for h in half), upper=tuple(half),
        type=type_id, material=0, look=look, up=up, color="ff808080",
    )


def measure() -> None:
    """Write data/block_shapes.json."""
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    # type 0 has no name in the game, but ships use it
    names = {0: "type 0", **{type_id: name for name, type_id in block_types.items()}}

    blocks = {str(type_id): single_block(type_id) for type_id in sorted(names)}
    volume_factors = _volume_factors(blocks)
    turned = {
        f"{shape}/{look}/{up}": single_block(block_types[name], look, up)
        for shape, name in SHAPE_TYPES.items()
        for look, up in ORIENTATIONS
    }
    hits, errors = scan({**turned, **blocks}, HALF)

    corners = _shape_corners(hits, errors)
    types, unfitted, assumed = {}, {}, []
    cast = rays(HALF)
    for key in blocks:
        if key in errors:
            types[key] = shape_from_name(names[int(key)])
            assumed.append(key)
            unfitted[key] = {
                "name": names[int(key)],
                # without the script path the game puts in front
                "error": errors[key].rsplit(": ", 1)[-1],
            }
            continue
        found, share = best_fit(hits[key], cast, corners.values(), HALF)
        shape = next(name for name, value in corners.items() if tuple(value) == found)
        types[key] = shape if share == 1 else "Box"
        if share < 1:
            unfitted[key] = {"name": names[int(key)], "closest": shape, "fit": round(share, 4)}

    _write(corners, types, volume_factors, unfitted, assumed)
    print(f"{len(types)} block types measured, {len(unfitted)} without a fitting measurement:")
    for key, entry in unfitted.items():
        print(f"  {key} {entry}")


def _volume_factors(blocks: dict[str, Block]) -> dict[str, float]:
    plans = [{"id": key, "xml": ship_to_xml(Ship([block]))} for key, block in blocks.items()]
    records = probes._probe(plans=plans)
    probes._check_errors(records)
    width, height, length = (2 * h for h in HALF)
    volume = width * height * length
    return {
        r["id"]: round(r["stats"]["volume"] / volume, 6) for r in records if r["kind"] == "plan"
    }


def _shape_corners(hits: dict, errors: dict) -> dict[str, list[int]]:
    """Corners of the hull shapes, checked against the rotation rule in all orientations."""
    cast, corner_sets = rays(HALF), all_corner_sets()
    corners = {}
    for shape in SHAPE_TYPES:
        key = f"{shape}/{DEFAULT_LOOK}/{DEFAULT_UP}"
        if key in errors:
            raise CalibrationError(f"{key}: {errors[key]}")
        corners[shape], share = best_fit(hits[key], cast, corner_sets, HALF)
        if share < 1:
            raise CalibrationError(f"Shape {shape} fits no set of corners ({share:.1%}).")

    signs = corner_points(range(8), (1, 1, 1))
    for shape, found in corners.items():
        for look, up in ORIENTATIONS:
            matrix = rotation_from_axes(AXES, look, up)
            expected = [
                tuple(h * sum(m * s for m, s in zip(row, signs[c])) for row, h in zip(matrix, HALF))
                for c in found
            ]
            key = f"{shape}/{look}/{up}"
            if key in errors or _share(hit_distances(expected, cast), hits[key]) < 1:
                raise CalibrationError(f"The rotation rule does not fit the measurement {key}.")
    return {shape: list(found) for shape, found in corners.items()}


def _write(corners, types, volume_factors, unfitted, assumed) -> None:
    data = {
        "notes": NOTES,
        "axes": AXES,
        "corners": corners,
        "types": types,
        "volume_factors": volume_factors,
        "unfitted": unfitted,
        "assumed": assumed,
    }
    probes._write_json(SHAPES_FILE, data)


def _face_planes(points: list[Vec3]) -> list[tuple[Vec3, float]]:
    """(normal, offset) with normal . p <= offset for all points; empty if the points are flat."""
    planes = []
    for a, b, c in itertools.combinations(points, 3):
        u, v = [q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)]
        normal = tuple(u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3] for i in range(3))
        offset = _dot(normal, a)
        sides = [_dot(normal, p) - offset for p in points]
        if all(s == 0 for s in sides):
            continue  # three points on a line, or all points in one plane
        if all(s <= 0 for s in sides):
            planes.append((normal, offset))
        elif all(s >= 0 for s in sides):
            planes.append((tuple(-n for n in normal), -offset))
    return planes


def _hit(planes, origin, direction) -> float:
    enter, leave = 0.0, float("inf")
    for normal, offset in planes:
        slope = _dot(normal, direction)
        room = offset - _dot(normal, origin)
        if slope == 0:
            if room < 0:
                return MISS
        elif slope < 0:
            enter = max(enter, room / slope)
        else:
            leave = min(leave, room / slope)
    return enter if enter <= leave else MISS


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _share(expected: list[float], hits: list[float]) -> float:
    return sum(abs(x - y) < TOLERANCE for x, y in zip(expected, hits)) / len(hits)


if __name__ == "__main__":
    measure()
