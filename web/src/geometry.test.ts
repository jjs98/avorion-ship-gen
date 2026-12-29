import { describe, expect, it } from "vitest";
import shapes from "../../data/block_shapes.json";
// shared with tests/test_build.py, written by tests/fixtures/make_block_vertices.py
import fixture from "../../tests/fixtures/block_vertices.json";
import {
  buildEdges, buildGeometry, choosePick, isCutAway, materialName, MIRROR_X, orientation, parseColor,
  countTypes, pickBlock, typeInfo,
  type Catalog, type ShipBlock,
} from "./geometry";

const SHAPES: [string, number][] = [
  ["Box", 1], ["Edge", 1 / 2], ["Corner", 1 / 6], ["InnerCorner", 5 / 6], ["OuterCorner", 1 / 3],
  ["TwistedCorner1", 1 / 6], ["TwistedCorner2", 1 / 6], ["FlatCorner", 1 / 3],
];
const catalog: Catalog = {
  axes: shapes.axes,
  corners: shapes.corners,
  types: Object.fromEntries(
    SHAPES.map(([shape], i) => [String(i + 1), { name: shape, shape, group: "huelle" }]),
  ),
  materials: [{ name: "Eisen", color: "#8c8c8c" }],
};
const typeOf = (shape: string) => SHAPES.findIndex(([name]) => name === shape) + 1;

const LOWER = [1, -2, 3];
const UPPER = [3, 1, 7];
const BOX_VOLUME = 2 * 3 * 4;

function block(values: Partial<ShipBlock> = {}): ShipBlock {
  return {
    id: 0, parent: -1, lower: LOWER, upper: UPPER, type: 1, material: 0, look: 1, up: 3,
    color: "ff808080", secondaryColor: null, ...values,
  };
}

const ORIENTATIONS = [0, 1, 2, 3, 4, 5].flatMap((look) =>
  [0, 1, 2, 3, 4, 5].filter((up) => up >> 1 !== look >> 1).map((up) => [look, up]),
);

type V = number[];
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]);
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V) =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function triangles(positions: Float32Array): V[][] {
  return Array.from({ length: positions.length / 9 }, (_, t) =>
    [0, 1, 2].map((v) => Array.from(positions.slice(t * 9 + v * 3, t * 9 + v * 3 + 3))));
}

// signed volume: positive only if every triangle winds counter-clockwise seen from outside
function volume(positions: Float32Array): number {
  return triangles(positions).reduce((sum, [a, b, c]) => sum + dot(a, cross(b, c)) / 6, 0);
}

function expectOutwardNormals(positions: Float32Array, normals: Float32Array): void {
  const all = triangles(positions);
  const centre = [0, 1, 2].map((i) => all.flat().reduce((s, p) => s + p[i], 0) / (all.length * 3));
  all.forEach(([a, b, c], t) => {
    const winding = cross(sub(b, a), sub(c, a));
    for (let v = 0; v < 3; v++) {
      const normal = Array.from(normals.slice(t * 9 + v * 3, t * 9 + v * 3 + 3));
      expect(Math.hypot(...normal)).toBeCloseTo(1);
      expect(dot(normal, winding)).toBeGreaterThan(0);
      expect(dot(normal, sub(a, centre))).toBeGreaterThan(0);
    }
  });
}

describe("buildGeometry", () => {
  it.each([["Box", 12], ["Edge", 8]])("%s has %i triangles", (shape, count) => {
    const g = buildGeometry([block({ type: typeOf(shape as string) })], catalog, "ship");
    expect(g.positions.length).toBe((count as number) * 9);
    expect(g.normals.length).toBe(g.positions.length);
    expect(g.colors.length).toBe(g.positions.length);
    expect(Array.from(g.blockOfTriangle)).toEqual(Array(count).fill(0));
  });

  it.each(SHAPES)("%s has outward normals and volume factor %f, mirrored or not", (shape, factor) => {
    for (const mirror of [false, true]) {
      const g = buildGeometry([block({ type: typeOf(shape) })], catalog, "ship", mirror);
      expectOutwardNormals(g.positions, g.normals);
      expect(volume(g.positions)).toBeCloseTo(factor * BOX_VOLUME, 4);
    }
  });

  it("Edge keeps half the volume inside the box in all 24 orientations", () => {
    expect(ORIENTATIONS).toHaveLength(24);
    const seen = new Set<string>();
    for (const [look, up] of ORIENTATIONS) {
      const g = buildGeometry([block({ type: typeOf("Edge"), look, up })], catalog, "ship");
      expectOutwardNormals(g.positions, g.normals);
      expect(volume(g.positions)).toBeCloseTo(BOX_VOLUME / 2, 4);
      const points = triangles(g.positions).flat();
      for (const p of points) {
        p.forEach((x, i) => {
          expect(x === LOWER[i] || x === UPPER[i]).toBe(true);
        });
      }
      seen.add([...new Set(points.map(String))].sort().join(";"));
    }
    expect(seen.size).toBe(12); // a slope has 12 distinct positions
  });

  it("places all shapes in all orientations like the Python reference", () => {
    expect(fixture.cases).toHaveLength(8 * 24);
    for (const { shape, look, up, vertices } of fixture.cases) {
      const g = buildGeometry(
        [block({ type: typeOf(shape), look, up, lower: fixture.lower, upper: fixture.upper })],
        catalog, "ship");
      const points = [...new Set(triangles(g.positions).flat().map(String))].sort();
      expect(points, `${shape} ${look}/${up}`).toEqual(vertices.map(String).sort());
    }
  });

  it("turns a corner into the expected position", () => {
    // blockshapes.block_vertices with look=4, up=1 on the box -1..1
    const g = buildGeometry(
      [block({ type: typeOf("Corner"), look: 4, up: 1, lower: [-1, -1, -1], upper: [1, 1, 1] })],
      catalog, "ship");
    const points = [...new Set(triangles(g.positions).flat().map(String))].sort();
    expect(points).toEqual(["-1,1,1", "-1,1,-1", "-1,-1,-1", "1,1,-1"].sort());
  });

  it("does not mirror by default and mirrors x on request", () => {
    expect(MIRROR_X).toBe(false);
    const xs = (mirror?: boolean) =>
      triangles(buildGeometry([block()], catalog, "ship", mirror).positions).flat().map((p) => p[0]);
    expect([Math.min(...xs()), Math.max(...xs())]).toEqual([1, 3]);
    expect([Math.min(...xs(true)), Math.max(...xs(true))]).toEqual([-3, -1]);
  });

  it.each([[1, 1], [0, 1], [7, 3], [-1, 3], [1.5, 3]])("treats look=%s up=%s as 1/3", (look, up) => {
    const type = typeOf("Corner");
    expect(orientation(look, up)).toEqual({ look: 1, up: 3, valid: false });
    expect(buildGeometry([block({ type, look, up })], catalog, "ship").positions)
      .toEqual(buildGeometry([block({ type })], catalog, "ship").positions);
  });

  it("shows an unknown type as a box", () => {
    const g = buildGeometry([block({ type: 999 })], catalog, "ship");
    expect(g.positions.length).toBe(12 * 9);
    expect(typeInfo(999, catalog)).toEqual({ name: "Unbekannt (Typ 999)", shape: "Box", group: "sonstiges" });
  });

  it("reads colours as aarrggbb, grey if malformed", () => {
    const g = buildGeometry([block({ color: "ff112233" })], catalog, "ship");
    const rgb = [0x11 / 255, 0x22 / 255, 0x33 / 255];
    Array.from(g.colors.slice(0, 3)).forEach((c, i) => expect(c).toBeCloseTo(rgb[i]));
    for (const bad of ["", "112233", "zz112233"]) expect(parseColor(bad)).toEqual([0.5, 0.5, 0.5]);
  });

  it("colours by group in group mode", () => {
    const colours = (mode: "ship" | "group", color: string) =>
      buildGeometry([block({ color })], catalog, mode).colors;
    expect(colours("group", "ff000000")).toEqual(colours("group", "ffffffff"));
  });

  it("maps triangles to the index of the block", () => {
    const g = buildGeometry([block(), block({ id: 7, type: typeOf("Edge") })], catalog, "ship");
    expect(Array.from(g.blockOfTriangle)).toEqual([...Array(12).fill(0), ...Array(8).fill(1)]);
  });

  it("survives flat and reversed boxes without NaN", () => {
    const g = buildGeometry(
      [block({ upper: [1, 1, 7] }), block({ lower: UPPER, upper: LOWER })], catalog, "ship");
    expect([...g.positions, ...g.normals].every(Number.isFinite)).toBe(true);
    expect(volume(g.positions)).toBeCloseTo(BOX_VOLUME, 4);
  });

  it("builds 2000 blocks in under 500 ms", () => {
    const blocks = Array.from({ length: 2000 }, (_, i) =>
      block({ id: i, type: (i % 8) + 1, look: ORIENTATIONS[i % 24][0], up: ORIENTATIONS[i % 24][1] }));
    const start = performance.now();
    buildGeometry(blocks, catalog, "ship");
    buildEdges(blocks, catalog);
    expect(performance.now() - start).toBeLessThan(500);
  });
});

describe("buildEdges", () => {
  it.each([["Box", 12], ["Edge", 9], ["Corner", 6]])("%s has %i edges, no face diagonals", (shape, count) => {
    const lines = buildEdges([block({ type: typeOf(shape as string) })], catalog);
    expect(lines.length).toBe((count as number) * 6);
  });
});

describe("materialName", () => {
  it("names unknown materials", () => {
    expect(materialName(0, catalog)).toBe("Eisen");
    expect(materialName(9, catalog)).toBe("Unbekannt (Material 9)");
    expect(materialName(-1, catalog)).toBe("Unbekannt (Material -1)");
  });
});

describe("choosePick", () => {
  const hit = (distance: number, inside = false, translucent = false) =>
    ({ distance, inside, translucent });

  it("takes the nearest hit", () => {
    const near = hit(1);
    expect(choosePick([hit(2), near])).toBe(near);
    expect(choosePick([])).toBeUndefined();
  });

  it("looks through translucent blocks to opaque ones", () => {
    const opaque = hit(5);
    const glass = hit(1, false, true);
    expect(choosePick([glass, opaque])).toBe(opaque);
    expect(choosePick([glass])).toBe(glass);
  });

  it("prefers the block seen from inside where faces coincide", () => {
    const cut = hit(2.0000001, true);
    expect(choosePick([hit(2), cut])).toBe(cut);
    expect(choosePick([hit(1), cut])?.distance).toBe(1);
  });
});

describe("isCutAway", () => {
  it("is true only if nothing of the block is left below the section plane", () => {
    // z from 3 to 7
    expect(isCutAway(block(), { axis: 2, position: 2.9 })).toBe(true);
    expect(isCutAway(block(), { axis: 2, position: 3 })).toBe(false);
    expect(isCutAway(block(), { axis: 2, position: 5 })).toBe(false);
    expect(isCutAway(block({ lower: UPPER, upper: LOWER }), { axis: 2, position: 5 })).toBe(false);
  });

  it("follows the mirrored x axis", () => {
    // x from 1 to 3, mirrored from -3 to -1
    expect(isCutAway(block(), { axis: 0, position: -2 }, false)).toBe(true);
    expect(isCutAway(block(), { axis: 0, position: -2 }, true)).toBe(false);
  });
});

describe("countTypes", () => {
  it("lists every block type on its own, by group and name", () => {
    const types = {
      "3": { name: "Triebwerk", shape: "Box", group: "antrieb" },
      "14": { name: "Gyroskop", shape: "Box", group: "antrieb" },
      "100": { name: "Hülle, Schräge", shape: "Edge", group: "huelle" },
      "1": { name: "Hülle", shape: "Box", group: "huelle" },
    };
    const blocks = [3, 14, 100, 1, 999, 3].map((type) => block({ type }));
    expect(countTypes(blocks, { ...catalog, types }).map((t) => [t.type, t.name, t.count])).toEqual([
      [1, "Hülle", 1], [100, "Hülle, Schräge", 1], [14, "Gyroskop", 1], [3, "Triebwerk", 2],
      [999, "Unbekannt (Typ 999)", 1],
    ]);
  });
});

describe("pickBlock", () => {
  const groups: Catalog = {
    ...catalog,
    types: {
      "1": { name: "Hülle", shape: "Box", group: "huelle" },
      "2": { name: "Triebwerk", shape: "Box", group: "antrieb" },
    },
  };
  const hull = block({ id: 1, type: 1 });
  const engine = block({ id: 2, type: 2 });
  const hit = (distance: number, of: ShipBlock, z = 0) =>
    ({ distance, inside: false, point: { x: 0, y: 0, z }, block: of });
  const hits = [hit(1, hull), hit(2, engine)];

  it("takes the nearest block, in the hull view even of a hidden type", () => {
    expect(pickBlock(hits, groups, "types", new Set())).toBe(hull);
    expect(pickBlock(hits, groups, "hull", new Set([1]))).toBe(hull);
  });

  it("ignores hidden types", () => {
    expect(pickBlock(hits, groups, "types", new Set([1]))).toBe(engine);
    expect(pickBlock(hits, groups, "types", new Set([1, 2]))).toBeUndefined();
  });

  it("looks through translucent groups in the interior view", () => {
    expect(pickBlock(hits, groups, "interior", new Set())).toBe(engine);
    expect(pickBlock([hit(1, hull)], groups, "interior", new Set())).toBe(hull);
  });

  it("ignores hits beyond the section plane", () => {
    const cut = { axis: 2, position: 5 } as const;
    expect(pickBlock([hit(1, hull, 6), hit(2, engine, 4)], groups, "section", new Set(), cut))
      .toBe(engine);
    expect(pickBlock([hit(1, hull, 6)], groups, "section", new Set(), cut)).toBeUndefined();
  });
});

describe("texture coordinates", () => {
  const data = (values: Partial<ShipBlock> = {}) => buildGeometry([block(values)], catalog, "ship");
  const at = (a: Float32Array, i: number, size: number) => Array.from(a.slice(i * size, i * size + size));

  it("follows the ship coordinates on each face side, one tile per 10 units", () => {
    const { positions, normals, uvs } = data();
    for (let i = 0; i < positions.length / 3; i++) {
      if (at(normals, i, 3)[2] !== 1) continue; // the face towards +z
      const [x, y] = at(positions, i, 3);
      expect(at(uvs, i, 2)[0]).toBeCloseTo(x / 10);
      expect(at(uvs, i, 2)[1]).toBeCloseTo(y / 10);
    }
  });

  it("does not stretch on slopes and keeps the tangent in the face", () => {
    const { positions, normals, uvs, tangents } = data({ type: typeOf("Edge") });
    for (let t = 0; t < positions.length / 9; t++) {
      const [a, b] = [t * 3, t * 3 + 1];
      const length = Math.hypot(...sub(at(positions, a, 3), at(positions, b, 3)));
      expect(Math.hypot(...sub(at(uvs, a, 2).concat(0), at(uvs, b, 2).concat(0)))).toBeCloseTo(length / 10);
      expect(dot(at(tangents, a, 3), at(normals, a, 3))).toBeCloseTo(0);
      expect(Math.hypot(...at(tangents, a, 3))).toBeCloseTo(1);
    }
  });

  it("spans 0..1 over every face", () => {
    const { faceUvs } = data();
    for (let face = 0; face < 6; face++) {
      const corners = Array.from({ length: 6 }, (_, i) => at(faceUvs, face * 6 + i, 2));
      for (const k of [0, 1]) {
        expect(Math.min(...corners.map((c) => c[k]))).toBeCloseTo(0);
        expect(Math.max(...corners.map((c) => c[k]))).toBeCloseTo(1);
      }
    }
  });

  it("carries the second colour with its alpha, none as alpha 0", () => {
    expect(at(data().secondary, 0, 4)).toEqual([0, 0, 0, 0]);
    const second = at(data({ secondaryColor: "ffff0000" }).secondary, 0, 4);
    expect(second).toEqual([1, 0, 0, 1]);
    expect(at(data({ secondaryColor: "00ffffff" }).secondary, 0, 4)[3]).toBe(0);
  });
});
