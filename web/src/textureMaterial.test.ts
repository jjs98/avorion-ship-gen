import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MASK_SHADE, texturedMaterial } from "./textureMaterial";
import { loadTexture, TextureCache, type TextureInfo } from "./textures";

const info: TextureInfo = {
  available: true,
  names: ["plates0", "plates0_n", "plates0_armor", "plates0_armor_mask", "plates0_windows",
    "generator", "generator_n"],
  types: {},
};

/** The shader three.js would compile for a look, with all its textures there. */
function compile(look: string, glow = true) {
  const cache = new TextureCache((_name, done) => {
    done(true);
    return new THREE.Texture();
  }, () => {});
  info.names.forEach((name) => cache.get(name));
  const material = texturedMaterial(look, 0, info, cache, {}, glow);
  const { vertexShader, fragmentShader } = THREE.ShaderLib.lambert;
  const shader = { vertexShader, fragmentShader, uniforms: {} };
  material.onBeforeCompile(shader as never, undefined as never);
  return shader;
}

describe("texturedMaterial", () => {
  // a .replace whose target is gone from three.js would do nothing without a word
  it("gets every addition into the shader of three.js", () => {
    const generator = compile("generator");
    expect(generator.vertexShader).toContain("attribute vec2 tileUv;");
    expect(generator.vertexShader).toContain("vTileUv = tileUv;");
    expect(generator.fragmentShader).toContain("uniform sampler2D game_plate;");
    expect(generator.fragmentShader).toContain("diffuseColor.rgb *= plate;");
    expect(generator.fragmentShader).toContain("partBump");
    expect(compile("windows").fragmentShader).toContain("totalEmissiveRadiance += lit");
    expect(compile("engine").fragmentShader).toContain("totalEmissiveRadiance += ring");
  });

  it("has no glow on the inside faces of the cut view", () => {
    expect(compile("windows", false).fragmentShader).not.toContain("totalEmissiveRadiance += lit");
    expect(compile("engine", false).fragmentShader).not.toContain("totalEmissiveRadiance += ring");
  });

  it("shades masked parts to 0.55 as the game counts colours", () => {
    expect(MASK_SHADE).toBeCloseTo(new THREE.Color().setRGB(0.55, 0, 0, THREE.SRGBColorSpace).r, 2);
    expect(compile("armor").fragmentShader).toContain(`vColor.rgb * ${MASK_SHADE.toFixed(4)}`);
  });
});

describe("loadTexture", () => {
  afterEach(() => vi.restoreAllMocks());

  it("reads colour maps as sRGB, normals and masks as numbers", () => {
    vi.spyOn(THREE.TextureLoader.prototype, "load").mockImplementation(() => new THREE.Texture());
    const space = (name: string) => loadTexture(name, 1, () => {}).colorSpace;

    for (const name of ["plates0", "plates3_armor", "plates1_cargo", "plates6_windows", "rock", "generator"]) {
      expect(space(name), name).toBe(THREE.SRGBColorSpace);
    }
    for (const name of ["plates0_n", "plates3_armor_mask", "plates1_cargo_mask", "plates1_cargo_n", "rock_n",
      "generator_n"]) {
      expect(space(name), name).toBe(THREE.NoColorSpace);
    }
  });
});
