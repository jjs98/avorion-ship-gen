import type { Catalog, ShipBlock } from "./geometry";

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

const NO_SERVER = "Server nicht erreichbar. Läuft „mise run app“ noch?";

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error(NO_SERVER);
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body) return body as T;
  throw new Error(typeof body?.detail === "string" ? body.detail : `Fehler ${response.status} vom Server.`);
}

export const getShips = () => getJson<ShipList>("/api/ships");
export const getCatalog = () => getJson<Catalog>("/api/catalog");
export const getShip = (name: string, signal: AbortSignal) =>
  getJson<Ship>(`/api/ships/${encodeURIComponent(name)}`, signal);
