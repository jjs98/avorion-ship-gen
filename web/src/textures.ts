// Which textures of the game a block gets, and loading them. The files stay on the local server.
import * as THREE from "three";
import type { ShipBlock } from "./geometry";

export type Look = string; // "hull", "armor", "light", ... as the server names them

export interface TextureInfo {
  available: boolean;
  names: string[]; // textures the server can give
  types: Record<string, Look>; // by block type
}

export interface Bucket {
  look: Look;
  material: number;
  blocks: ShipBlock[];
}

/** Blocks that share a material, so each group is one draw call. */
export function buckets(blocks: ShipBlock[], info: TextureInfo): Bucket[] {
  const groups = new Map<string, Bucket>();
  for (const block of blocks) {
    const look = Object.hasOwn(info.types, block.type) ? info.types[block.type] : "hull";
    // lights show their colour alone
    const material = look === "light" ? 0 : block.material;
    const key = `${look} ${material}`;
    let group = groups.get(key);
    if (!group) groups.set(key, (group = { look, material, blocks: [] }));
    group.blocks.push(block);
  }
  return [...groups.values()];
}

export interface Maps {
  plate?: string;
  normal?: string;
  mask?: string; // alpha: where the second colour goes
  overlay?: string;
  overlayNormal?: string;
  windows?: string;
}

/** Names of the textures of a look; those the game does not have are left out. */
export function mapsFor(look: Look, material: number, info: TextureInfo): Maps {
  if (look === "light") return {};
  const plate = `plates${material}`;
  let maps: Maps;
  if (look === "rock") maps = { plate: "rock", normal: "rock_n" };
  else if (look === "armor") maps = { plate: `${plate}_armor`, mask: `${plate}_armor_mask`, normal: `${plate}_n` };
  else if (look === "cargo") maps = { plate: `${plate}_cargo`, mask: `${plate}_cargo_mask`, normal: `${plate}_cargo_n` };
  else {
    maps = { plate, normal: `${plate}_n` };
    if (look === "windows") maps.windows = `${plate}_windows`;
    else if (look !== "hull" && look !== "engine") {
      maps.overlay = look;
      maps.overlayNormal = `${look}_n`;
    }
  }
  if (!info.names.includes(maps.plate!)) maps.plate = info.names.includes(plate) ? plate : undefined;
  return Object.fromEntries(
    Object.entries(maps).filter(([, name]) => name !== undefined && info.names.includes(name)));
}

interface Disposable {
  dispose(): void;
}

/** Textures by name, shared by all ships. */
export class TextureCache<T extends Disposable> {
  private ready = new Map<string, T>();
  private asked = new Set<string>(); // loading, loaded or failed
  private failed = new Set<string>();

  constructor(
    private load: (name: string, done: (ok: boolean) => void) => T,
    private onChange: () => void,
  ) {}

  get missing(): boolean {
    return this.failed.size > 0;
  }

  /** Forgets the failures, so that the next get asks again. */
  retry(): void {
    for (const name of this.failed) this.asked.delete(name);
    this.failed.clear();
  }

  /** The texture once it has arrived; the first call asks for it. */
  get(name: string): T | undefined {
    if (!this.asked.has(name)) {
      this.asked.add(name);
      // `texture` is read only after load returned, also if done was called at once
      let early: boolean | undefined;
      let texture: T | undefined;
      const finish = (ok: boolean) => {
        if (!texture) {
          early = ok;
          return;
        }
        if (ok) {
          this.ready.set(name, texture);
        } else {
          texture.dispose();
          this.failed.add(name);
        }
        this.onChange();
      };
      texture = this.load(name, finish);
      if (early !== undefined) finish(early);
    }
    return this.ready.get(name);
  }
}

// colours are stored as sRGB; masks and normals are plain numbers
const COLOR_MAP = /^(plates\d(_armor|_cargo|_windows)?|rock|academy|battery|computercore|dock|generator|gyro|inertiadampener|integritygenerator|shieldgenerator|thruster|torpedostorage|torpedotube|turretbase)$/;

export function loadTexture(name: string, anisotropy: number, done: (ok: boolean) => void): THREE.Texture {
  const texture = new THREE.TextureLoader().load(
    `/api/textures/${name}`, () => done(true), undefined, () => done(false));
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.anisotropy = anisotropy;
  if (COLOR_MAP.test(name)) texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}
