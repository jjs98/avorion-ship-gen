// State of "create a ship from an image". No DOM here; main.ts draws it.
import {
  ApiError, type BuildSettings, type GeneratedShip, type GpuMemory, type InteriorSettings, type jobApi, type JobStatus, type Side,
} from "./api";

export type GeneratorApi = typeof jobApi;

/** Where the job survives a reload; null means nothing. */
export interface Store {
  load(): string | null;
  save(value: string | null): void;
}

export interface GeneratorState {
  phase: "idle" | "uploading" | "running" | "ready" | "failed" | "cancelled";
  files: File[]; // picked, not necessarily those of the job
  sides: ReadonlyMap<File, Side>; // what the user says the images show
  fileError?: string; // why the last pick did not take all
  splitting: boolean; // looking for several views in the picked images
  sheet?: { image: File; views: File[] }; // the last image that was split
  fileName?: string; // of the job
  images: number; // of the job
  step: string;
  startedAt: number;
  remaining?: number; // seconds, as the server measures them
  cancelling: boolean;
  notice?: string; // passing trouble
  connectionLost: boolean;
  error?: string; // upload, job or connection
  settings: BuildSettings;
  ship?: GeneratedShip;
  shipJob?: string; // job of the ship; a new value means a new ship
  building: boolean;
  buildError?: string;
  unsure: boolean; // the shown ship may not be the one the server would export
  gone: boolean; // the server does not know the job of the ship any more
  exportName: string;
  exporting: boolean;
  exported?: string;
  exportError?: string;
}

export const DEFAULT_SETTINGS: BuildSettings = {
  detail: 1200, symmetry: "auto", length: 30, flip_front: false, flip_up: false, glow: true, turn: false,
  layers: "auto", align: "auto", shape: 0, lay: "auto", paint: "normal",
};
export const MAX_IMAGES = 6;
export const MAX_FAILURES = 5;
const POLL = 1000;
const RETRY = 2000;
const DEBOUNCE = 400;
const MAX_UPLOAD = 20 * 1024 * 1024;
const MAX_TOTAL = 60 * 1024 * 1024;
const TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];
// the step of the server after the AI steps; a job that failed there can be built again
const BUILD_STEP = "Blöcke und Farben bauen";
const GONE = "Der Server kennt den Auftrag nicht mehr. Bitte das Bild erneut erzeugen.";
const isGone = (error: unknown) => error instanceof ApiError && error.status === 404;

export function checkFile(file: { type: string; size: number; name: string }): string | undefined {
  if (!TYPES.includes(file.type)) return "Bitte ein Bild als PNG, JPG, WEBP oder BMP wählen.";
  if (!file.size) return "Die Datei ist leer.";
  if (file.size > MAX_UPLOAD) return "Das Bild ist größer als 20 MB.";
  return undefined;
}

/** How long the AI needs, roughly: `remaining` seconds, or as usual if they are not known yet. */
export function duration(images: number, remaining?: number): string {
  if (remaining !== undefined) {
    const minutes = Math.round(remaining / 60);
    return minutes < 2 ? "Noch etwa eine Minute." : `Noch etwa ${minutes} Minuten.`;
  }
  if (images < 2) return "Dauert etwa eine Minute, wenn die Grafikkarte frei ist.";
  const seconds = 60 + 35 * (images - 1);
  const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  return `Dauert etwa ${time} Minuten, wenn die Grafikkarte frei ist.`;
}

/** A warning if other programs leave too little memory of the GPU. */
export function shortage(gpu?: GpuMemory): string {
  if (gpu?.free == null || gpu.free >= gpu.enough) return "";
  const gigabytes = (mb: number) => (mb / 1000).toLocaleString("de-DE", { maximumFractionDigits: 1 });
  return `Nur ${gigabytes(gpu.free)} GB Grafikspeicher frei, nötig sind etwa ${gigabytes(gpu.enough)} GB. `
    + "Das Erzeugen kann ein Vielfaches länger dauern. Andere Programme schließen, die die "
    + "Grafikkarte nutzen, zum Beispiel Spiele.";
}

/** A ship name from the image file name that the server accepts. */
export function exportName(fileName: string): string {
  const name = fileName
    .replace(/\.[^.]*$/, "")
    .replace(/ \(Ansicht \d+\)$/, "")
    .replace(/[<>:"/\\|?*\p{Cc}]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 80)
    .replace(/[. ]+$/, "");
  return name || "Schiff";
}

const busy = (s: GeneratorState) => s.phase === "uploading" || s.phase === "running";
export const canStart = (s: GeneratorState) => s.files.length > 0 && !busy(s) && !s.splitting;
export const canCancel = (s: GeneratorState) => busy(s) && !s.cancelling;
export const canBuild = (s: GeneratorState) =>
  !s.gone && (s.phase === "ready" || (s.phase === "failed" && s.step === BUILD_STEP));
/** Settings can be made: for the ship that is there, else for the next one. */
export const canSet = (s: GeneratorState) => !busy(s);
export const canExport = (s: GeneratorState) =>
  !!s.ship && !s.gone && !s.building && !s.unsure && !s.exporting && !busy(s)
  && !!s.exportName.trim();

const initial = (): GeneratorState => ({
  phase: "idle", files: [], sides: new Map(), splitting: false, images: 1, step: "", startedAt: 0, cancelling: false, connectionLost: false,
  settings: { ...DEFAULT_SETTINGS }, building: false, unsure: false, gone: false, exportName: "", exporting: false,
});

/** The sides as the server takes them; undefined if the user named none. */
function sidesOf({ files, sides }: GeneratorState): Side[] | undefined {
  const named = files.map((file) => sides.get(file) ?? "auto");
  return files.length > 1 && named.some((side) => side !== "auto") ? named : undefined;
}

/** What the user wants of any ship; the rest puts one ship right and does not fit the next. */
const wishes = ({ detail, length, glow, paint, interior, targets }: BuildSettings) =>
  ({ detail, length, glow, paint, ...(interior && { interior }), ...(targets && { targets }) });

export class Generator {
  state = initial();
  onChange: () => void = () => {};
  onExported: () => void = () => {};

  private job?: string;
  private jobFiles?: File[]; // unknown after a reload
  private generation = 0; // of the job; answers for an earlier one are dropped
  private newest = 0; // number of the newest settings
  private failures = 0;
  private adds = 0; // pending looks for several views
  private choice = 0; // a new one drops what is still being looked at
  private restoring = false;
  private cancelRequested = false;
  private interiorDefaults?: InteriorSettings;
  private pollTimer?: ReturnType<typeof setTimeout>;
  private buildTimer?: ReturnType<typeof setTimeout>;

  constructor(private api: GeneratorApi, private store: Store) {}

  /** The server has an interior; its defaults are what the first ship of a job gets. */
  offerInterior(defaults: InteriorSettings): void {
    this.interiorDefaults = defaults;
    // during a reload the ship still to come says what the switch shows
    if (this.state.settings.interior || this.restoring) return;
    this.set({ settings: { ...this.state.settings, interior: this.interiorOf(this.state.ship) } });
  }

  // the settings that fit a ship; undefined as long as nothing is known about an interior
  private interiorOf(ship?: GeneratedShip): InteriorSettings | undefined {
    const known = this.state.settings.interior ?? this.interiorDefaults;
    if (ship?.interior) return ship.interior;
    return ship?.interior === null && known ? { ...known, enabled: false } : known;
  }

  private defaults(): BuildSettings {
    return { ...DEFAULT_SETTINGS, ...(this.interiorDefaults && { interior: this.interiorDefaults }) };
  }

  /** Adds images of the same ship; those that cannot be sent are left out with a reason. */
  pick(picked: File[]): void {
    const files = [...this.state.files];
    let total = files.reduce((sum, file) => sum + file.size, 0);
    let fileError: string | undefined;
    const same = (a: File, b: File) =>
      a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
    for (const file of picked) {
      if (files.some((other) => same(other, file))) {
        fileError = `${file.name} ist schon gewählt.`;
        continue;
      }
      const problem = checkFile(file);
      if (problem) {
        fileError = `${file.name}: ${problem}`;
      } else if (files.length === MAX_IMAGES) {
        fileError = `Höchstens ${MAX_IMAGES} Bilder.`;
      } else if (total + file.size > MAX_TOTAL) {
        fileError = "Die Bilder sind zusammen größer als 60 MB.";
      } else {
        files.push(file);
        total += file.size;
      }
    }
    this.set({ files, fileError });
  }

  /** Like pick, but an image with several views of the ship comes in as these views. */
  async add(picked: File[]): Promise<void> {
    const choice = this.choice;
    this.adds++;
    this.set({ splitting: true });
    const found = await Promise.all(picked.map(async (image) => {
      if (checkFile(image)) return [];
      // without an answer the image stays as it is: the upload reports what is wrong
      return this.api.split(image).catch(() => []);
    }));
    this.adds--;
    if (choice !== this.choice) return this.set({ splitting: this.adds > 0 });
    const last = found.map((views) => views.length > 1).lastIndexOf(true);
    this.set({
      splitting: this.adds > 0,
      ...(last >= 0 && { sheet: { image: picked[last], views: found[last] } }),
    });
    this.pick(picked.flatMap((image, i) => (found[i].length > 1 ? found[i] : [image])));
  }

  /** The views were none: takes the image as a whole after all. */
  unsplit(): void {
    const { sheet, files } = this.state;
    if (!sheet) return;
    this.set({ files: files.filter((file) => !sheet.views.includes(file)), sheet: undefined });
    this.pick([sheet.image]);
  }

  /** A generated picture: it is a ship of its own, so it replaces the chosen images. */
  take(file: File): void {
    this.choice++;
    this.set({ files: [file], sheet: undefined, fileError: undefined });
  }

  /** What an image shows. If the ship was made from these images, it is built again. */
  setSide(file: File, side: Side): void {
    this.set({ sides: new Map(this.state.sides).set(file, side) });
    const { files } = this.state;
    if (files.length > 1 && files.length === this.jobFiles?.length
      && files.every((other, i) => other === this.jobFiles![i])) {
      this.change({ sides: sidesOf(this.state) });
    }
  }

  remove(index: number): void {
    this.set({ files: this.state.files.filter((_, i) => i !== index), fileError: undefined });
  }

  clear(): void {
    this.choice++;
    this.set({ files: [], sheet: undefined, fileError: undefined });
  }

  async start(): Promise<void> {
    const { files, phase } = this.state;
    if (!canStart(this.state)) return;
    const before = { phase, step: this.state.step };
    const sides = sidesOf(this.state);
    const settings = { ...DEFAULT_SETTINGS, ...wishes(this.state.settings), ...(sides && { sides }) };
    this.cancelRequested = false;
    this.set({
      phase: "uploading", step: "Bild hochladen", startedAt: Date.now(), remaining: undefined, error: undefined,
    });
    let id: string;
    try {
      ({ id } = await this.api.create(files, settings));
    } catch (error) {
      // a failed first build may have been made good during the upload
      const made = before.phase === "failed" && this.state.shipJob === this.job;
      this.set({
        ...before, ...(made && { phase: "ready" as const }),
        cancelling: false, error: (error as Error).message,
      });
      return;
    }
    this.dispose();
    this.job = id;
    this.jobFiles = files;
    this.failures = 0;
    this.restoring = false;
    this.state = {
      ...initial(), settings, phase: "running",
      files: this.state.files, sides: this.state.sides, fileError: this.state.fileError, sheet: this.state.sheet,
      fileName: files.length > 1 ? `${files[0].name} und ${files.length - 1} weitere` : files[0].name,
      images: files.length, exportName: exportName(files[0].name), step: "Bild prüfen",
      startedAt: this.state.startedAt,
    };
    this.save();
    this.onChange();
    if (this.cancelRequested) {
      await this.cancel();
      if (this.state.phase !== "running") return;
    }
    void this.poll(this.generation);
  }

  async cancel(): Promise<void> {
    if (!busy(this.state)) return;
    this.set({ cancelling: true, error: undefined });
    if (this.state.phase === "uploading") {
      this.cancelRequested = true; // there is no id yet
      return;
    }
    const generation = this.generation;
    try {
      const status = await this.api.cancel(this.job!);
      if (generation !== this.generation || this.state.phase !== "running") return;
      // a job that finished first is picked up by the next poll
      if (status.state === "cancelled" || status.state === "failed") this.finish(status);
      else this.set({ cancelling: false });
    } catch (error) {
      if (generation !== this.generation || this.state.phase !== "running") return;
      this.set({ cancelling: false, error: `Abbrechen fehlgeschlagen: ${(error as Error).message}` });
    }
  }

  /** After the polling gave up. */
  reconnect(): void {
    if (!this.state.connectionLost) return;
    this.failures = 0;
    this.set({ connectionLost: false, error: undefined, notice: undefined });
    void this.poll(this.generation);
  }

  /** New settings; the ship, if there is one, is built after a short pause. An empty patch builds again. */
  change(patch: Partial<BuildSettings>): void {
    if (!canBuild(this.state)) {
      if (canSet(this.state)) this.set({ settings: { ...this.state.settings, ...patch } });
      return;
    }
    const newest = ++this.newest;
    this.set({
      settings: { ...this.state.settings, ...patch },
      building: true, buildError: undefined, exported: undefined, exportError: undefined,
    });
    this.save();
    clearTimeout(this.buildTimer);
    this.buildTimer = setTimeout(() => void this.build(newest), DEBOUNCE);
  }

  rename(name: string): void {
    this.set({ exportName: name, exported: undefined, exportError: undefined });
    this.save();
  }

  async export(): Promise<void> {
    if (!canExport(this.state)) return;
    const generation = this.generation;
    this.set({ exporting: true, exported: undefined, exportError: undefined });
    try {
      const { name } = await this.api.export(this.job!, this.state.exportName.trim());
      if (generation === this.generation) this.set({ exporting: false, exported: name });
      this.onExported();
    } catch (error) {
      if (generation !== this.generation) return;
      if (isGone(error)) return this.lose();
      this.set({ exporting: false, exportError: (error as Error).message });
    }
  }

  /** Picks up the job of this tab after a reload, if the server still knows it. */
  restore(): void {
    let saved;
    try {
      saved = JSON.parse(this.store.load() ?? "null");
    } catch {
      return;
    }
    if (typeof saved?.job !== "string") return;
    this.job = saved.job;
    this.restoring = true;
    this.unbuilt = !saved.built;
    this.set({
      phase: "running",
      fileName: String(saved.fileName),
      images: Number(saved.images) || 1,
      exportName: String(saved.exportName),
      startedAt: Number(saved.startedAt),
      settings: { ...DEFAULT_SETTINGS, ...saved.settings },
    });
    void this.poll(this.generation);
  }

  /** Stops timers and forgets pending answers. */
  dispose(): void {
    this.generation++;
    this.newest++;
    clearTimeout(this.pollTimer);
    clearTimeout(this.buildTimer);
    this.unbuilt = false;
  }

  private unbuilt = false; // restored settings the server may not have built
  private jobError?: string; // why the job failed, to tell it from other errors

  // a job whose first build failed is done once there is a ship
  private recovered(): Partial<GeneratorState> {
    if (this.state.phase !== "failed") return {}; // during an upload the phase belongs to that
    const { error } = this.state;
    return { phase: "ready", error: error === this.jobError ? undefined : error };
  }

  private async poll(generation: number): Promise<void> {
    const current = () => generation === this.generation && this.state.phase === "running";
    try {
      const status = await this.api.status(this.job!);
      if (!current()) return;
      // the ship is part of being done; if it cannot be loaded, the next round tries again
      const ship = status.state === "done" ? await this.api.ship(this.job!) : undefined;
      if (!current()) return;
      this.failures = 0;
      this.restoring = false;
      if (status.state === "running") {
        this.set({ step: status.step, remaining: status.remaining, notice: undefined });
        this.pollTimer = setTimeout(() => void this.poll(generation), POLL);
      } else {
        this.finish(status, ship);
      }
    } catch (error) {
      if (!current()) return;
      if (isGone(error)) return this.forget();
      if (++this.failures >= MAX_FAILURES) {
        this.set({
          connectionLost: true, notice: undefined, error: `Keine Verbindung: ${(error as Error).message}`,
        });
        return;
      }
      this.set({ notice: "Verbindung unterbrochen, neuer Versuch …" });
      this.pollTimer = setTimeout(() => void this.poll(generation), RETRY);
    }
  }

  private finish(status: JobStatus, ship?: GeneratedShip): void {
    clearTimeout(this.pollTimer);
    this.jobError = status.state === "failed"
      ? status.message ?? "Das Erzeugen ist fehlgeschlagen." : undefined;
    this.set({
      phase: status.state === "done" ? "ready" : status.state === "failed" ? "failed" : "cancelled",
      step: status.step,
      error: this.jobError,
      cancelling: false, connectionLost: false, notice: undefined,
      ...(ship && { ship, shipJob: this.job }),
    });
    const unbuilt = this.unbuilt;
    this.unbuilt = false;
    // settings that wait to be built stay, else the switch shows the ship
    if (!(unbuilt && this.state.settings.interior)) {
      this.set({ settings: { ...this.state.settings, interior: this.interiorOf(ship) } });
    }
    if (unbuilt) this.change({});
  }

  // the server does not know the job; after a reload that is not worth a message
  private forget(): void {
    const silent = this.restoring;
    this.restoring = false; // else the choices of the server would come to nothing
    const { files, sides, fileError, sheet, splitting } = this.state;
    this.dispose();
    this.job = undefined;
    this.state = {
      ...initial(), settings: this.defaults(), files, sides, fileError, sheet, splitting,
      error: silent ? undefined : GONE,
    };
    this.store.save(null);
    this.onChange();
  }

  // the job of the shown ship is gone: the ship stays, but only a new job can change it
  private lose(): void {
    clearTimeout(this.buildTimer);
    this.newest++;
    this.store.save(null);
    this.set({
      gone: true, error: GONE, building: false, exporting: false,
      buildError: undefined, exportError: undefined,
    });
  }

  private async build(newest: number): Promise<void> {
    const job = this.job!;
    try {
      const ship = await this.api.build(job, this.state.settings);
      if (newest !== this.newest) return;
      this.set({ ship, shipJob: job, building: false, unsure: false, ...this.recovered() });
      this.save();
    } catch (error) {
      if (newest !== this.newest) return;
      if (isGone(error)) return this.lose();
      // the server may hold the result of a dropped request: show what an export would write
      let ship: GeneratedShip | undefined;
      let unsure = false;
      try {
        ship = await this.api.ship(job);
      } catch (failure) {
        // 409: the server has no ship at all
        unsure = !(failure instanceof ApiError && failure.status === 409);
      }
      if (newest !== this.newest) return;
      this.set({
        ...(ship && { ship, shipJob: job, ...this.recovered() }),
        building: false, unsure, buildError: (error as Error).message,
      });
    }
  }

  private save(): void {
    const { fileName, images, exportName, startedAt, settings, building } = this.state;
    this.store.save(JSON.stringify({
      job: this.job, fileName, images, exportName, startedAt, settings,
      built: !building && !this.unbuilt,
    }));
  }

  private set(patch: Partial<GeneratorState>): void {
    this.state = { ...this.state, ...patch };
    this.onChange();
  }
}
