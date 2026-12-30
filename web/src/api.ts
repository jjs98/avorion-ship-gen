import type { Catalog, ShipBlock } from "./geometry";
import type { TextureInfo } from "./textures";

export interface ShipList {
  folder: string;
  folder_exists: boolean;
  ships: { name: string }[];
}

export interface Ship {
  name: string;
  size: number[];
  blocks: ShipBlock[];
  turrets?: ShipBlock[]; // the designs on the turret bases; missing from older servers
  values?: InteriorValues | null; // missing from older servers
}

export interface JobStatus {
  state: "running" | "done" | "failed" | "cancelled";
  step: string;
  message: string | null;
  remaining?: number; // seconds, while the shapes are made; missing from older servers
}

export interface GpuMemory {
  free: number | null; // MB, null if unknown
  enough: number;
}

/** What an image shows; "auto": the server finds out. */
export type Side = "auto" | "front" | "back" | "left" | "right" | "top" | "bottom";

export interface BuildSettings {
  sides?: Side[]; // of the images, in their order; missing: all "auto"
  detail: number;
  symmetry: "auto" | "on" | "off";
  length: number;
  flip_front: boolean;
  flip_up: boolean;
  glow: boolean;
  turn: boolean;
  align: "auto" | "off";
  layers: "auto" | "vertical" | "sideways" | "lengthwise";
  shape: number; // number of the image whose 3D shape is built, 0: the best one
  lay: "auto" | "flat" | "upright"; // pose of the shape
  paint: "off" | "normal" | "fine"; // colour details from extra blocks
  interior?: InteriorSettings; // only if the server offers it
  targets?: TargetSettings; // only the set ones
}

export interface TargetSettings {
  max_credits?: number;
  max_material?: number; // all resources together
  max_iron?: number;
  max_titanium?: number;
  max_naonite?: number;
  max_trinium?: number;
  max_xanion?: number;
  max_ogonite?: number;
  max_avorion?: number;
  min_slots?: number;
  min_fighters?: number;
  min_torpedoes?: number;
  min_speed?: number;
  min_agility?: string;
}

export interface Check {
  name: string; // credits, material, a resource, slots, fighters, torpedoes, speed or agility
  wanted: number | string;
  reached: number;
  met: boolean;
  reason: string | null;
}

export interface InteriorSettings {
  enabled: boolean;
  ship_class: string;
  material: number;
  armor: string | null; // null: as the class has it
  amounts: Record<string, "less" | "normal" | "more">;
  select: Record<string, boolean>; // parts switched by the user
  extras: string[];
  turret?: string | null; // null: as the class has it; missing from older servers
  giant?: boolean | null; // small turrets only; null: as the pictures have it; missing from older servers
  mounts?: boolean; // more turret bases for point defence and lasers; missing from older servers
}

export interface InteriorComponent {
  id: string;
  name: string;
  group: "always" | "optional" | "extra";
  help: string;
  built: number[]; // per wanted material the one that is used
}

export interface InteriorChoices {
  materials: string[];
  armor: { id: string; label: string }[];
  armor_built: number[];
  turrets?: { id: string; label: string }[];
  classes: { id: string; label: string; armor: string; turret?: string; preset: string[][] }[];
  components: InteriorComponent[];
  defaults: InteriorSettings;
  agility?: { id: string; label: string }[]; // missing from servers without targets
}

export interface InteriorValues {
  mass: number; max_velocity: number; acceleration: number; brake: number;
  yaw: number; pitch: number; roll: number; energy_yield: number; energy_use: number;
  stored_energy: number; shield: number; cargo: number; hangar: number; torpedoes: number;
  sockets: number; crew_needed: number; crew_places: number; academy_places: number;
  cloning_places: number; money: number; resources: number; estimated: string[];
  by_material?: number[]; // resources by material number
}

export interface GeneratedShip extends Ship {
  iou: number;
  notes: string[];
  symmetric: boolean;
  shape?: number; // image whose 3D shape was built
  best?: number; // the shape that fits all images best
  shapes?: number[]; // images that have a shape
  images?: number; // of the job
  one_sided?: number; // parts of a symmetric ship that are on one side only
  interior_notes?: string[]; // those of the notes that are about the interior
  interior?: InteriorSettings | null; // built with; missing from older servers
  checks?: Check[];
  length?: { chosen: number; built: number } | null; // with targets
}

export interface PictureStatus {
  state: "running" | "done" | "failed" | "cancelled";
  step: string;
  message: string | null;
  prompt: string;
  images: number[]; // numbers of the pictures that are there
}

const NO_SERVER = "Server nicht erreichbar. Läuft „mise run app“ noch?";

export class ApiError extends Error {
  /** status is the HTTP status, 0 if there was no answer. */
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function requestJson<T>(url: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError(NO_SERVER, 0);
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body) return body as T;
  throw new ApiError(
    typeof body?.detail === "string" ? body.detail : `Fehler ${response.status} vom Server.`,
    response.status,
  );
}

const postJson = <T>(url: string, body: unknown) => requestJson<T>(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getImpossible = (interior: InteriorSettings, targets: TargetSettings) =>
  postJson<Record<string, string>>("/api/interior/impossible", { interior, targets });
export const getGpu = () => requestJson<GpuMemory>("/api/gpu");
export const getShips = () => requestJson<ShipList>("/api/ships");
export const getTextures = () => requestJson<TextureInfo>("/api/textures");
export const getCatalog = () => requestJson<Catalog>("/api/catalog");
export const getInteriorOptions = () => requestJson<InteriorChoices>("/api/interior/options");
export const getShip = (name: string, signal: AbortSignal) =>
  requestJson<Ship>(`/api/ships/${encodeURIComponent(name)}`, { signal });

const pictures = (id: string) => `/api/pictures/${encodeURIComponent(id)}`;

export const pictureApi = {
  // a server from before the pictures answers with 404
  available: () => requestJson<{ available: boolean; reason: string | null }>("/api/pictures/available"),
  create: (prompt: string, shipClass?: string) =>
    postJson<{ id: string }>("/api/pictures", { prompt, ship_class: shipClass }),
  status: (id: string) => requestJson<PictureStatus>(pictures(id)),
  cancel: (id: string) => requestJson<PictureStatus>(pictures(id), { method: "DELETE" }),
  url: (id: string, n: number) => `${pictures(id)}/${n}`,
  image: async (id: string, n: number): Promise<Blob> => {
    let response: Response;
    try {
      response = await fetch(`${pictures(id)}/${n}`);
    } catch {
      throw new ApiError(NO_SERVER, 0);
    }
    if (!response.ok) throw new ApiError("Das Bild kann nicht geladen werden.", response.status);
    return response.blob();
  },
};
export type PictureApi = typeof pictureApi;

// defaults of newer settings are not sent, so that a server from before them still answers
const settingsBody = ({ lay, paint, targets, ...settings }: BuildSettings) => ({
  ...settings, ...(lay !== "auto" && { lay }), ...(paint !== "normal" && { paint }),
  ...(targets && Object.keys(targets).length && { targets }),
});

const job = (id: string) => `/api/jobs/${encodeURIComponent(id)}`;

export const jobApi = {
  // one image as it is (the content type of the request is that of the file), several as a form
  create: (images: File[], settings: BuildSettings) => {
    let body: File | FormData = images[0];
    if (images.length > 1) {
      body = new FormData();
      for (const image of images) body.append("images", image);
    }
    const first = encodeURIComponent(JSON.stringify(settingsBody(settings)));
    return requestJson<{ id: string }>(`/api/jobs?einstellungen=${first}`, { method: "POST", body });
  },
  /** The views of a picture that shows the ship several times; empty for a single picture. */
  split: async (image: File): Promise<File[]> => {
    const { images } = await requestJson<{ images: string[] }>("/api/split", { method: "POST", body: image });
    const name = image.name.replace(/\.[^.]*$/, "");
    return images.map((data, i) => new File(
      [Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], `${name} (Ansicht ${i + 1}).png`,
      { type: "image/png", lastModified: image.lastModified }));
  },
  status: (id: string) => requestJson<JobStatus>(job(id)),
  cancel: (id: string) => requestJson<JobStatus>(job(id), { method: "DELETE" }),
  build: (id: string, settings: BuildSettings) =>
    postJson<GeneratedShip>(`${job(id)}/build`, settingsBody(settings)),
  ship: (id: string) => requestJson<GeneratedShip>(`${job(id)}/ship`),
  export: (id: string, name: string) => postJson<{ name: string }>(`${job(id)}/export`, { name }),
};
