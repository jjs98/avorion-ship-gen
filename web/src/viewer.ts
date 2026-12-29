import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  buildEdges, buildGeometry, isCutAway, isHidden, isTranslucent, MIRROR_X, pickBlock,
  type Catalog, type Cut, type ShipBlock, type View,
} from "./geometry";
import { buckets, loadTexture, TextureCache, type Look, type TextureInfo } from "./textures";
import { texturedMaterial } from "./textureMaterial";

export type { View };
export type Direction = "default" | "front" | "side" | "top";
export type Axis = 0 | 1 | 2;

/** Camera and the ship it looked at, to keep the view for a rebuilt ship. */
export interface Pose {
  position: THREE.Vector3;
  target: THREE.Vector3;
  centre: THREE.Vector3;
  radius: number;
}

export interface Display {
  view: View;
  edges: boolean;
  textures: boolean; // the game's textures, if the server has them
  hidden: ReadonlySet<number>; // block types; ignored in the hull view
  axis: Axis;
  cut: number; // 0..1, share of the ship kept along the axis
}

// Camera positions relative to the ship. +z is taken as the bow.
const DIRECTIONS: Record<Direction, [number, number, number]> = {
  default: [1, 0.7, 1],
  front: [0, 0, 1],
  side: [1, 0, 0],
  top: [0, 1, -0.0001], // slightly behind, so the bow points up
};

export class Viewer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(40, 1, 0.1, 1000);
  private controls: OrbitControls;
  private model = new THREE.Group();
  private selection = new THREE.Group();
  private plane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0);
  private bounds = new THREE.Box3();
  private meshes: THREE.Mesh[] = []; // pickable
  private blocks: ShipBlock[] = [];
  private shown: ShipBlock[] = [];
  private catalog?: Catalog;
  private display?: Display;
  private selected?: ShipBlock;
  private info?: TextureInfo;
  private cache: TextureCache<THREE.Texture>;
  private rebuild?: ReturnType<typeof setTimeout>;
  onMissing: (missing: boolean) => void = () => {}; // whether a texture could not be loaded

  constructor(
    private canvas: HTMLCanvasElement,
    private onSelect: (block: ShipBlock | undefined) => void,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.localClippingEnabled = true;
    const anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    this.cache = new TextureCache(
      (name, done) => loadTexture(name, anisotropy, done),
      () => {
        // textures arrive one by one: rebuild once for those that come together
        this.onMissing(this.cache.missing);
        clearTimeout(this.rebuild);
        this.rebuild = setTimeout(() => this.display && this.update(this.display), 100);
      },
    );

    // bright all round plus a light from the camera: dark ship colours must keep their shape
    const headlight = new THREE.DirectionalLight(0xffffff, 1.8);
    headlight.position.set(-0.4, 0.8, 1);
    headlight.target.position.set(0, 0, 0);
    this.camera.add(headlight, headlight.target);
    this.scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x50483c, 1.6), this.camera, this.model, this.selection);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener("change", () => this.render());

    new ResizeObserver(() => this.resize()).observe(canvas.parentElement!);
    this.resize();

    let down: [number, number] | undefined;
    canvas.addEventListener("pointerdown", (e) => {
      // a second finger (pinch) drops the pending click
      down = e.button === 0 && e.isPrimary ? [e.clientX, e.clientY] : undefined;
    });
    canvas.addEventListener("pointerup", (e) => {
      // a drag turns the ship and selects nothing
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      const r = canvas.getBoundingClientRect();
      onSelect(this.pick(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2));
    });
    canvas.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.altKey || e.metaKey) return; // browser shortcuts
      const turn: Record<string, [number, number]> = {
        ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.15], ArrowDown: [0, 0.15],
      };
      if (turn[e.key]) this.orbit(...turn[e.key], 1);
      else if (e.key === "+") this.orbit(0, 0, 0.85);
      else if (e.key === "-") this.orbit(0, 0, 1 / 0.85);
      else if (e.key === "Enter") onSelect(this.pick(0, 0));
      else if (e.key === "Escape") onSelect(undefined);
      else return;
      e.preventDefault();
    });
  }

  /** Shows the ship, framed; with a pose the camera stays as it was relative to the ship. */
  setShip(blocks: ShipBlock[], catalog: Catalog, display: Display, pose?: Pose): void {
    this.blocks = blocks;
    this.catalog = catalog;
    this.selected = undefined;
    const corners = buildEdges(blocks, catalog);
    this.bounds.makeEmpty();
    const point = new THREE.Vector3();
    for (let i = 0; i < corners.length; i += 3) this.bounds.expandByPoint(point.fromArray(corners, i));
    this.update(display);
    this.look("default"); // also sets the limits for the size of this ship
    if (pose && !this.bounds.isEmpty()) {
      const { centre, radius } = this.frame();
      const scale = radius / pose.radius;
      const place = (v: THREE.Vector3) => v.clone().sub(pose.centre).multiplyScalar(scale).add(centre);
      this.camera.position.copy(place(pose.position));
      this.controls.target.copy(place(pose.target));
      this.controls.update();
      this.render();
    }
  }

  /** Asks again for textures that failed. */
  retryTextures(): void {
    if (!this.cache.missing) return;
    this.cache.retry();
    this.onMissing(false);
    if (this.display) this.update(this.display);
  }

  /** What the game offers; textures are loaded as ships need them. */
  setTextures(info: TextureInfo): void {
    this.info = info;
    if (this.display) this.update(this.display);
  }

  pose(): Pose | undefined {
    if (this.bounds.isEmpty()) return undefined;
    return { position: this.camera.position.clone(), target: this.controls.target.clone(), ...this.frame() };
  }

  private frame(): { centre: THREE.Vector3; radius: number } {
    return {
      centre: this.bounds.getCenter(new THREE.Vector3()),
      radius: Math.max(this.bounds.getSize(new THREE.Vector3()).length() / 2, 0.5),
    };
  }

  /** Rebuilds the meshes for the view, the edges and the hidden block types. */
  update(display: Display): void {
    this.display = display;
    const catalog = this.catalog;
    clear(this.model);
    this.meshes = [];
    if (!catalog) return;
    this.setCut(display.axis, display.cut);

    const section = display.view === "section";
    const clippingPlanes = section ? [this.plane] : [];
    const groupColors = display.view !== "hull";
    this.shown = this.blocks.filter((b) => !isHidden(b, display.view, display.hidden));
    const translucent = (b: ShipBlock) => isTranslucent(b, catalog, display.view);

    const info = display.textures ? this.info : undefined;
    const opaque = this.shown.filter((b) => !translucent(b));
    // one draw call per look and material; without textures all blocks together
    const parts: { blocks: ShipBlock[]; see: boolean; look?: Look; material: number }[] = info
      ? buckets(opaque, info).map((bucket) => ({ ...bucket, see: false }))
      : [{ blocks: opaque, see: false, material: 0 }];
    parts.push({ blocks: this.shown.filter(translucent), see: true, material: 0 });

    for (const { blocks, see, look, material: blockMaterial } of parts) {
      if (!blocks.length) continue;
      const data = buildGeometry(blocks, catalog, groupColors ? "group" : "ship");
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
      geometry.setAttribute("normal", new THREE.BufferAttribute(data.normals, 3));
      geometry.setAttribute("color", new THREE.BufferAttribute(toLinear(data.colors), 3));
      if (look) {
        geometry.setAttribute("tileUv", new THREE.BufferAttribute(data.uvs, 2));
        geometry.setAttribute("faceUv", new THREE.BufferAttribute(data.faceUvs, 2));
        geometry.setAttribute("faceTangent", new THREE.BufferAttribute(data.tangents, 3));
        geometry.setAttribute("secondary", new THREE.BufferAttribute(data.secondary, 4));
      }
      const options: THREE.MeshLambertMaterialParameters = {
        vertexColors: true,
        clippingPlanes,
        // pushed back a little so that edge lines are not swallowed
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        transparent: see,
        opacity: see ? 0.15 : 1,
        depthWrite: !see,
      };
      const create = (glows = true): THREE.Material => look
        ? texturedMaterial(look, blockMaterial, info!, this.cache, options, glows)
        : new THREE.MeshLambertMaterial(options);
      const material = create();
      const userData = { blocks, blockOfTriangle: data.blockOfTriangle };
      const mesh = new THREE.Mesh(geometry, material);
      mesh.userData = userData;
      this.model.add(mesh);
      this.meshes.push(mesh);

      if (see) {
        // depth first, so only the nearest translucent face is blended: exactly 15 %
        const depth = create();
        depth.colorWrite = false;
        depth.depthWrite = true;
        const first = new THREE.Mesh(geometry, depth);
        first.renderOrder = -1;
        this.model.add(first);
      }
      if (section) {
        // Inside faces of cut blocks. They coincide with faces of the neighbours and are pulled
        // forward, so the cut shows the colour of the block that is cut.
        material.side = THREE.FrontSide;
        const inner = create(false); // clone() would lose the shader of a textured material
        inner.side = THREE.BackSide;
        inner.polygonOffsetFactor = -1;
        inner.polygonOffsetUnits = -1;
        const back = new THREE.Mesh(geometry, inner);
        back.userData = userData;
        this.model.add(back);
        this.meshes.push(back);
      }
    }

    if (display.edges) {
      const edges = lines(buildEdges(opaque, catalog), {
        color: 0xa9bdd6, transparent: true, opacity: 0.3, clippingPlanes,
      });
      edges.renderOrder = -2; // before the depth pass, so they show through translucent blocks
      this.model.add(edges);
    }
    if (this.selected && !this.shown.includes(this.selected)) this.onSelect(undefined);
    else this.select(this.selected);
  }

  /** Moves the section plane; cheap enough for the slider. */
  setCut(axis: Axis, share: number): void {
    const min = this.bounds.min.getComponent(axis);
    const max = this.bounds.max.getComponent(axis);
    // the margin keeps the outer faces at the ends of the slider
    const margin = (max - min) * 1e-4;
    this.plane.normal.set(0, 0, 0).setComponent(axis, -1);
    this.plane.constant = min - margin + (max - min + 2 * margin) * share;
    if (this.display) this.display = { ...this.display, axis, cut: share };
    const cut = this.sectionCut();
    if (cut && this.selected && isCutAway(this.selected, cut)) this.onSelect(undefined);
    this.render();
  }

  private sectionCut(): Cut | undefined {
    if (this.display?.view !== "section") return undefined;
    return { axis: this.display.axis, position: this.plane.constant };
  }

  select(block: ShipBlock | undefined): void {
    this.selected = block;
    clear(this.selection);
    if (block && this.catalog) {
      const clippingPlanes = this.display?.view === "section" ? [this.plane] : [];
      const data = buildGeometry([block], this.catalog, "ship", MIRROR_X);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
      const fill = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color: 0xffc53d, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, clippingPlanes,
      }));
      fill.renderOrder = -2;
      this.selection.add(fill);
      // drawn over everything, so a block inside the ship can be found
      const outline = lines(buildEdges([block], this.catalog), {
        color: 0xffe08a, depthTest: false, transparent: true, clippingPlanes,
      });
      outline.renderOrder = 10;
      this.selection.add(outline);
    }
    this.render();
  }

  clearShip(): void {
    this.blocks = [];
    this.shown = [];
    this.catalog = undefined;
    this.selected = undefined;
    this.meshes = [];
    this.bounds.makeEmpty();
    clear(this.model);
    clear(this.selection);
    this.render();
  }

  /** Points the camera at the whole ship from one side. */
  look(direction: Direction): void {
    if (this.bounds.isEmpty()) return;
    const { centre, radius } = this.frame();
    const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const narrow = Math.min(half, Math.atan(Math.tan(half) * this.camera.aspect));
    const distance = radius / Math.sin(narrow);
    this.camera.near = radius / 100;
    this.camera.far = radius * 100;
    this.camera.position.set(...DIRECTIONS[direction]).setLength(distance).add(centre);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(centre);
    this.controls.minDistance = radius / 10;
    this.controls.maxDistance = radius * 20;
    this.controls.update();
    this.render();
  }

  private orbit(yaw: number, pitch: number, zoom: number): void {
    const offset = this.camera.position.clone().sub(this.controls.target);
    const sphere = new THREE.Spherical().setFromVector3(offset);
    sphere.theta += yaw;
    sphere.phi += pitch;
    sphere.radius *= zoom;
    sphere.makeSafe();
    this.camera.position.setFromSpherical(sphere).add(this.controls.target);
    this.controls.update();
    this.render();
  }

  /** The block at a point of the canvas in normalised device coordinates. */
  private pick(x: number, y: number): ShipBlock | undefined {
    const raycaster = new THREE.Raycaster();
    this.camera.updateMatrixWorld();
    raycaster.setFromCamera(new THREE.Vector2(x, y), this.camera);
    if (!this.catalog || !this.display) return undefined;
    const hits = raycaster.intersectObjects(this.meshes, false).map((hit) => {
      const { blocks, blockOfTriangle } = hit.object.userData;
      return {
        distance: hit.distance,
        inside: hit.face!.normal.dot(raycaster.ray.direction) > 0,
        point: hit.point,
        block: blocks[blockOfTriangle[hit.faceIndex!]] as ShipBlock,
      };
    });
    // the raycaster knows nothing about clipping planes
    return pickBlock(hits, this.catalog, this.display.view, this.display.hidden, this.sectionCut());
  }

  private resize(): void {
    const { clientWidth, clientHeight } = this.canvas.parentElement!;
    if (!clientWidth || !clientHeight) return;
    this.renderer.setSize(clientWidth, clientHeight, false);
    this.camera.aspect = clientWidth / clientHeight;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  private pending = false;

  private render(): void {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      this.renderer.render(this.scene, this.camera);
    });
  }
}

// the renderer expects linear vertex colours
function toLinear(colors: Float32Array): Float32Array {
  const color = new THREE.Color();
  for (let i = 0; i < colors.length; i += 3) {
    color.setRGB(colors[i], colors[i + 1], colors[i + 2], THREE.SRGBColorSpace);
    color.toArray(colors, i);
  }
  return colors;
}

function lines(positions: Float32Array, style: THREE.LineBasicMaterialParameters): THREE.LineSegments {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial(style));
}

function clear(group: THREE.Group): void {
  for (const child of group.children as THREE.Mesh[]) {
    child.geometry.dispose();
    (child.material as THREE.Material).dispose();
  }
  group.clear();
}
