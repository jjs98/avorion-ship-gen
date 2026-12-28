// Lambert material with the game's textures: plating times block colour, second colour by mask,
// part pictures on top, normals, windows, glowing lights and engine nozzles.
import * as THREE from "three";
import { mapsFor, type Look, type Maps, type TextureCache, type TextureInfo } from "./textures";

// parts whose picture fills each face once instead of repeating along the ship
const PER_FACE = new Set(["academy", "dock", "thruster", "torpedotube", "torpedostorage"]);
const ENGINE_GLOW = "vec3(0.25, 0.6, 1.0)";
/** Masked parts without a second colour: 0.55 of the block colour in sRGB, here in linear light. */
export const MASK_SHADE = new THREE.Color().setRGB(0.55, 0, 0, THREE.SRGBColorSpace).r;

export function texturedMaterial(
  look: Look, material: number, info: TextureInfo, cache: TextureCache<THREE.Texture>,
  options: THREE.MeshLambertMaterialParameters,
  glows = true, // off for the inside faces of the cut view
): THREE.Material {
  if (look === "light") {
    // glows: unlit in its own colour
    return new THREE.MeshBasicMaterial(options);
  }
  const names = mapsFor(look, material, info);
  const uniforms: Record<string, THREE.IUniform<THREE.Texture>> = {};
  for (const [slot, name] of Object.entries(names)) {
    const texture = cache.get(name);
    if (texture) uniforms[`game_${slot}`] = { value: texture };
  }
  const used = (slot: keyof Maps) => `game_${slot}` in uniforms;
  const engine = look === "engine";
  const key = [...Object.keys(uniforms).sort(), PER_FACE.has(look), engine, glows].join();

  const result = new THREE.MeshLambertMaterial(options);
  result.customProgramCacheKey = () => key;
  result.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>
        attribute vec2 tileUv;
        attribute vec2 faceUv;
        attribute vec3 faceTangent;
        attribute vec4 secondary;
        varying vec2 vTileUv;
        varying vec2 vFaceUv;
        varying vec3 vFaceTangent;
        varying vec4 vSecondary;
        varying float vBack;`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>
        vTileUv = tileUv;
        vFaceUv = faceUv;
        vFaceTangent = normalMatrix * faceTangent;
        vSecondary = secondary;
        vBack = step(0.9, -normal.z);`);

    const declare = Object.keys(uniforms).map((name) => `uniform sampler2D ${name};`).join("\n");
    const at = PER_FACE.has(look) ? "vFaceUv" : "vTileUv";
    let color = "";
    if (used("plate")) color += `
      vec3 plate = texture2D(game_plate, vTileUv).rgb;
      diffuseColor.rgb *= plate;`;
    // without a second colour the masked parts are a darker shade of the block colour
    if (used("plate") && used("mask")) color += `
      vec3 second = mix(vColor.rgb * ${MASK_SHADE.toFixed(4)}, pow(vSecondary.rgb, vec3(2.2)), vSecondary.a);
      diffuseColor.rgb = mix(diffuseColor.rgb, plate * second, texture2D(game_mask, vTileUv).a);`;
    // a second colour tints the part picture
    if (used("overlay")) color += `
      vec4 part = texture2D(game_overlay, ${at});
      part = mix(part, vec4(pow(vSecondary.rgb, vec3(2.2)), 0.7 * part.a), vSecondary.a);
      diffuseColor.rgb = mix(diffuseColor.rgb, part.rgb, part.a);`;

    let normal = "";
    if (used("normal")) {
      normal = `vec3 bump = texture2D(game_normal, vTileUv).xyz;`;
      if (used("overlayNormal")) normal += `
        vec4 partBump = texture2D(game_overlayNormal, ${at});
        bump = mix(bump, partBump.xyz, partBump.a);`;
      normal += `
        bump = bump * 2.0 - 1.0;
        vec3 along = normalize(vFaceTangent);
        normal = normalize(along * bump.x + cross(normal, along) * bump.y + normal * bump.z);`;
    }

    let glow = "";
    if (glows && used("windows")) glow += `
      vec4 window = texture2D(game_windows, vTileUv / 8.0);
      vec3 lit = mix(vec3(1.0, 0.72, 0.36), pow(vSecondary.rgb, vec3(2.2)) * 2.5, vSecondary.a);
      diffuseColor.rgb *= 1.0 - window.a;
      totalEmissiveRadiance += lit * window.rgb * window.a;`;
    // the back of an engine: a glowing nozzle with a white core
    if (glows && engine) glow += `
      vec2 off = abs(vFaceUv - 0.5) * 2.0;
      float ring = vBack * (1.0 - smoothstep(0.68, 0.8, max(off.x, off.y)));
      float core = 1.0 - smoothstep(0.2, 0.55, max(off.x, off.y));
      vec3 flame = mix(${ENGINE_GLOW}, pow(vSecondary.rgb, vec3(2.2)), vSecondary.a);
      diffuseColor.rgb *= 1.0 - ring;
      totalEmissiveRadiance += ring * mix(flame, vec3(1.0), core * 0.7);`;

    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        ${declare}
        varying vec2 vTileUv;
        varying vec2 vFaceUv;
        varying vec3 vFaceTangent;
        varying vec4 vSecondary;
        varying float vBack;`)
      .replace("#include <color_fragment>", `#include <color_fragment>${color}`)
      .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>\n${normal}`)
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>${glow}`);
  };
  return result;
}
