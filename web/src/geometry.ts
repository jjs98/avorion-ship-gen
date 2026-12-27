// Turns the blocks of a ship into triangle data. Pure functions, no WebGL.

export interface ShipBlock {
  id: number;
  parent: number;
  lower: number[];
  upper: number[];
  type: number;
  material: number;
  look: number;
  up: number;
  color: string;
  secondaryColor: string | null;
}

export interface BlockType {
  name: string;
  shape: string;
  group: string;
}

export interface Catalog {
  axes: number[][];
  corners: Record<string, number[]>;
  types: Record<string, BlockType>;
  materials: { name: string; color: string }[];
}

export type ColorMode = "ship" | "group";

export interface Geometry {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array; // sRGB, 0..1
  blockOfTriangle: Uint32Array; // index into the blocks given
}

// The handedness of the game's coordinates is unverified; this is the only place that converts them.
export const MIRROR_X = false;

export const GROUPS = [
  { id: "huelle", label: "Hülle", color: "#8f9bab" },
  { id: "panzerung", label: "Panzerung", color: "#5d6b80" },
  { id: "antrieb", label: "Antrieb", color: "#ef8a2f" },
  { id: "energie", label: "Energie", color: "#f2d23c" },
  { id: "schild", label: "Schild", color: "#38b6e8" },
  { id: "fracht", label: "Fracht", color: "#b07a4a" },
  { id: "crew", label: "Crew", color: "#58c46a" },
  { id: "hangar", label: "Hangar", color: "#9a78e0" },
  { id: "torpedo", label: "Torpedos", color: "#e2484d" },
  { id: "rechner", label: "Rechner", color: "#37d3b4" },
  { id: "licht", label: "Licht", color: "#fff3b0" },
  { id: "sonstiges", label: "Sonstiges", color: "#c46fa8" },
];

const DEFAULT_LOOK = 1;
const DEFAULT_UP = 3;
const GREY = [0.5, 0.5, 0.5];

export function typeInfo(type: number, catalog: Catalog): BlockType {
  return Object.hasOwn(catalog.types, type)
    ? catalog.types[type]
    : { name: `Unbekannt (Typ ${type})`, shape: "Box", group: "sonstiges" };
}

export function groupOf(id: string) {
  return GROUPS.find((g) => g.id === id) ?? GROUPS[GROUPS.length - 1];
}

export function materialName(material: number, catalog: Catalog): string {
  return catalog.materials[material]?.name ?? `Unbekannt (Material ${material})`;
}

/** Colour of a ship file ("aarrggbb") as sRGB; grey if malformed. */
export function parseColor(color: string): number[] {
  if (!/^[0-9a-f]{8}$/i.test(color)) return GREY;
  return [2, 4, 6].map((i) => parseInt(color.slice(i, i + 2), 16) / 255);
}

export function orientation(look: number, up: number): { look: number; up: number; valid: boolean } {
  const code = (c: number) => Number.isInteger(c) && c >= 0 && c < 6;
  return code(look) && code(up) && look >> 1 !== up >> 1
    ? { look, up, valid: true }
    : { look: DEFAULT_LOOK, up: DEFAULT_UP, valid: false };
}

interface Shape {
  faces: number[][]; // corner signs indices, counter-clockwise seen from outside
  edges: [number, number][];
}

const shapeCache = new WeakMap<number[], Shape>();

// corner number = 4x + 2y + z, 0 = lower and 1 = upper coordinate
const signs = (corner: number) => [4, 2, 1].map((bit) => (corner & bit ? 1 : -1));
const minus = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: number[], b: number[]) =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** Faces of the convex hull of a set of box corners. */
function hull(corners: number[]): Shape {
  const cached = shapeCache.get(corners);
  if (cached) return cached;
  const points = corners.map(signs);
  const faces = new Map<string, number[]>();
  const edges = new Map<string, [number, number]>();
  for (let i = 0; i < points.length; i++) {
    for (let j = i + 1; j < points.length; j++) {
      for (let k = j + 1; k < points.length; k++) {
        let normal = cross(minus(points[j], points[i]), minus(points[k], points[i]));
        const sides = points.map((p) => dot(normal, minus(p, points[i])));
        if (sides.every((s) => s >= 0)) normal = normal.map((n) => -n);
        else if (!sides.every((s) => s <= 0)) continue;
        const on = points.map((_, p) => p).filter((p) => sides[p] === 0);
        if (faces.has(on.join())) continue;
        // order the corners by their angle around the centre of the face
        const centre = [0, 1, 2].map((a) => on.reduce((sum, p) => sum + points[p][a], 0) / on.length);
        const first = minus(points[on[0]], centre);
        const side = cross(normal, first);
        const length = Math.hypot(...normal);
        const angle = (p: number) => {
          const d = minus(points[p], centre);
          return Math.atan2(dot(d, side) / length, dot(d, first));
        };
        const face = [...on].sort((a, b) => angle(a) - angle(b));
        faces.set(on.join(), face);
        face.forEach((a, n) => {
          const b = face[(n + 1) % face.length];
          edges.set(a < b ? `${a},${b}` : `${b},${a}`, [a, b]);
        });
      }
    }
  }
  const shape = { faces: [...faces.values()], edges: [...edges.values()] };
  shapeCache.set(corners, shape);
  return shape;
}

// columns (up x look, up, look) of an orientation
function frame(axes: number[][], look: number, up: number): number[][] {
  return [cross(axes[up], axes[look]), axes[up], axes[look]];
}

/** Rows of the matrix that turns a shape from the default into the orientation look/up. */
function rotation(catalog: Catalog, look: number, up: number): number[][] {
  const turned = frame(catalog.axes, look, up);
  const base = frame(catalog.axes, DEFAULT_LOOK, DEFAULT_UP);
  return [0, 1, 2].map((row) =>
    [0, 1, 2].map((column) => [0, 1, 2].reduce((sum, k) => sum + turned[k][row] * base[k][column], 0)));
}

/** The shape of a block and its corner points in scene coordinates. */
function place(block: ShipBlock, catalog: Catalog, mirrorX: boolean) {
  const name = typeInfo(block.type, catalog).shape;
  const corners = catalog.corners[name] ?? catalog.corners.Box;
  const { look, up } = orientation(block.look, block.up);
  const matrix = rotation(catalog, look, up);
  const points = corners.map((corner) => {
    const s = signs(corner);
    const point = matrix.map((row, axis) => {
      const low = Math.min(block.lower[axis], block.upper[axis]);
      const high = Math.max(block.lower[axis], block.upper[axis]);
      return dot(row, s) > 0 ? high : low;
    });
    if (mirrorX) point[0] = -point[0];
    return point;
  });
  return { ...hull(corners), points };
}

export function buildGeometry(
  blocks: ShipBlock[], catalog: Catalog, colorMode: ColorMode, mirrorX = MIRROR_X,
): Geometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const blockOfTriangle: number[] = [];
  blocks.forEach((block, index) => {
    const { faces, points } = place(block, catalog, mirrorX);
    const color = colorMode === "ship"
      ? parseColor(block.color)
      : parseColor("ff" + groupOf(typeInfo(block.type, catalog).group).color.slice(1));
    for (const face of faces) {
      for (let n = 1; n < face.length - 1; n++) {
        const a = points[face[0]];
        let b = points[face[n]];
        let c = points[face[n + 1]];
        // a mirrored triangle winds the other way round
        if (mirrorX) [b, c] = [c, b];
        const normal = cross(minus(b, a), minus(c, a));
        const length = Math.hypot(...normal) || 1;
        for (const vertex of [a, b, c]) {
          positions.push(...vertex);
          normals.push(normal[0] / length, normal[1] / length, normal[2] / length);
          colors.push(...color);
        }
        blockOfTriangle.push(index);
      }
    }
  });
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    colors: new Float32Array(colors),
    blockOfTriangle: new Uint32Array(blockOfTriangle),
  };
}

/** Outlines of the block faces as pairs of points, without the diagonals of the triangles. */
export function buildEdges(blocks: ShipBlock[], catalog: Catalog, mirrorX = MIRROR_X): Float32Array {
  const lines: number[] = [];
  for (const block of blocks) {
    const { edges, points } = place(block, catalog, mirrorX);
    for (const [a, b] of edges) lines.push(...points[a], ...points[b]);
  }
  return new Float32Array(lines);
}

export interface PickHit {
  distance: number;
  inside: boolean; // the face was hit from inside its block
  translucent: boolean;
}

/**
 * The hit a click means: opaque before translucent, then the nearest one. Where faces of two blocks
 * coincide, the one seen from inside wins, as it is the one drawn in the section view.
 */
export function choosePick<T extends PickHit>(hits: T[]): T | undefined {
  const opaque = hits.filter((h) => !h.translucent);
  const pool = opaque.length ? opaque : hits;
  const nearest = Math.min(...pool.map((h) => h.distance));
  const close = pool.filter((h) => h.distance - nearest <= 1e-6 * Math.max(1, nearest));
  return close.find((h) => h.inside) ?? close[0];
}

export type View = "hull" | "interior" | "types" | "section";

/** The section plane: everything above the position on the axis is cut off. */
export interface Cut {
  axis: 0 | 1 | 2;
  position: number;
}

const TRANSLUCENT_GROUPS = new Set(["huelle", "panzerung", "licht", "sonstiges"]);

/** Hidden block groups apply to every view but the hull view. */
export function isHidden(
  block: ShipBlock, catalog: Catalog, view: View, hidden: ReadonlySet<string>,
): boolean {
  return view !== "hull" && hidden.has(typeInfo(block.type, catalog).group);
}

export function isTranslucent(block: ShipBlock, catalog: Catalog, view: View): boolean {
  return view === "interior" && TRANSLUCENT_GROUPS.has(typeInfo(block.type, catalog).group);
}

/** Whether the section plane leaves nothing of the block. Every shape spans its box on each axis. */
export function isCutAway(block: ShipBlock, cut: Cut, mirrorX = MIRROR_X): boolean {
  const ends = [block.lower[cut.axis], block.upper[cut.axis]];
  return Math.min(...(mirrorX && cut.axis === 0 ? ends.map((e) => -e) : ends)) > cut.position;
}

export interface BlockHit {
  distance: number;
  inside: boolean;
  point: { x: number; y: number; z: number };
  block: ShipBlock;
}

/** The block a click means: cut off parts and hidden groups cannot be picked. */
export function pickBlock(
  hits: BlockHit[], catalog: Catalog, view: View, hidden: ReadonlySet<string>, cut?: Cut,
): ShipBlock | undefined {
  const visible = hits
    .filter((h) => !cut || [h.point.x, h.point.y, h.point.z][cut.axis] <= cut.position)
    .filter((h) => !isHidden(h.block, catalog, view, hidden))
    .map((h) => ({ ...h, translucent: isTranslucent(h.block, catalog, view) }));
  return choosePick(visible)?.block;
}
