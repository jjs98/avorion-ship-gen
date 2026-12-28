import { describe, expect, it } from "vitest";
import type { ShipBlock } from "./geometry";
import { buckets, mapsFor, TextureCache, type TextureInfo } from "./textures";

const info: TextureInfo = {
  available: true,
  names: ["plates0", "plates0_n", "plates0_armor", "plates0_armor_mask", "plates3", "plates3_windows",
    "generator", "generator_n", "rock"],
  types: { "1": "hull", "2": "armor", "3": "generator", "4": "light", "5": "windows", "6": "rock" },
};

function block(type: number, material = 0): ShipBlock {
  return {
    id: type, parent: -1, lower: [0, 0, 0], upper: [1, 1, 1], type, material, look: 1, up: 3,
    color: "ff808080", secondaryColor: null,
  };
}

describe("buckets", () => {
  it("makes one group per look and material", () => {
    const groups = buckets([block(1), block(1), block(1, 3), block(2)], info);

    expect(groups.map((g) => [g.look, g.material, g.blocks.length]))
      .toEqual([["hull", 0, 2], ["hull", 3, 1], ["armor", 0, 1]]);
  });

  it("gives lights one group for all materials and unknown types the hull look", () => {
    const groups = buckets([block(4, 0), block(4, 5), block(99)], info);

    expect(groups.map((g) => [g.look, g.blocks.length])).toEqual([["light", 2], ["hull", 1]]);
  });
});

describe("mapsFor", () => {
  it("takes the textures of the material", () => {
    expect(mapsFor("armor", 0, info)).toEqual(
      { plate: "plates0_armor", mask: "plates0_armor_mask", normal: "plates0_n" });
    expect(mapsFor("generator", 0, info)).toEqual(
      { plate: "plates0", normal: "plates0_n", overlay: "generator", overlayNormal: "generator_n" });
    expect(mapsFor("windows", 3, info)).toEqual({ plate: "plates3", windows: "plates3_windows" });
    expect(mapsFor("rock", 3, info)).toEqual({ plate: "rock" });
  });

  it("falls back to the plating and leaves out what the game does not have", () => {
    expect(mapsFor("armor", 3, info)).toEqual({ plate: "plates3" });
    expect(mapsFor("hull", 6, info)).toEqual({});
    expect(mapsFor("light", 0, info)).toEqual({});
  });
});

describe("TextureCache", () => {
  const texture = () => ({ dispose: () => {} });

  it("asks once per name and tells when a texture arrived", () => {
    const asked: string[] = [];
    const done: ((ok: boolean) => void)[] = [];
    let changes = 0;
    const cache = new TextureCache((name, finish) => {
      asked.push(name);
      done.push(finish);
      return texture();
    }, () => changes++);

    expect(cache.get("plates0")).toBeUndefined();
    expect(cache.get("plates0")).toBeUndefined();
    done[0](true);

    expect(cache.get("plates0")).toBeDefined();
    expect(asked).toEqual(["plates0"]);
    expect(changes).toBe(1);
  });

  it("does not ask again for a texture that failed", () => {
    let asked = 0;
    const cache = new TextureCache((_name, finish) => {
      asked++;
      finish(false);
      return texture();
    }, () => {});

    cache.get("plates0");

    expect(cache.get("plates0")).toBeUndefined();
    expect(asked).toBe(1);
  });
});

describe("TextureCache after a failure", () => {
  it("tells that one is missing and asks again on retry", () => {
    let ok = false;
    let changes = 0;
    const cache = new TextureCache((_name, finish) => {
      finish(ok);
      return { dispose: () => {} };
    }, () => changes++);

    expect(cache.get("plates0")).toBeUndefined();
    expect(cache.missing).toBe(true);
    expect(changes).toBe(1);

    ok = true;
    cache.retry();

    expect(cache.missing).toBe(false);
    expect(cache.get("plates0")).toBeDefined();
  });
});
