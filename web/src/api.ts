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
}

export interface JobStatus {
  state: "running" | "done" | "failed" | "cancelled";
  step: string;
  message: string | null;
}

export interface BuildSettings {
  detail: number;
  symmetry: "auto" | "on" | "off";
  length: number;
  flip_front: boolean;
  flip_up: boolean;
  glow: boolean;
  turn: boolean;
  align: "auto" | "off";
  style: "plates" | "cells";
  layers: "auto" | "vertical" | "sideways" | "lengthwise";
  shape: number; // number of the image whose 3D shape is built, 0: the best one
  lay: "auto" | "flat" | "upright"; // pose of the shape
  paint: "off" | "normal" | "fine"; // colour details from extra blocks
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

export const getShips = () => requestJson<ShipList>("/api/ships");
export const getTextures = () => requestJson<TextureInfo>("/api/textures");
export const getCatalog = () => requestJson<Catalog>("/api/catalog");
export const getShip = (name: string, signal: AbortSignal) =>
  requestJson<Ship>(`/api/ships/${encodeURIComponent(name)}`, { signal });

const job = (id: string) => `/api/jobs/${encodeURIComponent(id)}`;

export const jobApi = {
  // one image as it is (the content type of the request is that of the file), several as a form
  create: (images: File[]) => {
    let body: File | FormData = images[0];
    if (images.length > 1) {
      body = new FormData();
      for (const image of images) body.append("images", image);
    }
    return requestJson<{ id: string }>("/api/jobs", { method: "POST", body });
  },
  status: (id: string) => requestJson<JobStatus>(job(id)),
  cancel: (id: string) => requestJson<JobStatus>(job(id), { method: "DELETE" }),
  // defaults of newer settings are not sent, so that a server from before them still answers
  build: (id: string, { lay, paint, ...settings }: BuildSettings) =>
    postJson<GeneratedShip>(`${job(id)}/build`, {
      ...settings, ...(lay !== "auto" && { lay }), ...(paint !== "normal" && { paint }),
    }),
  ship: (id: string) => requestJson<GeneratedShip>(`${job(id)}/ship`),
  export: (id: string, name: string) => postJson<{ name: string }>(`${job(id)}/export`, { name }),
};
