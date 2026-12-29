// State of "four pictures from a description". No DOM here; picturesPanel.ts draws it.
import { ApiError, type PictureApi, type PictureStatus } from "./api";
import { exportName, MAX_FAILURES, type Store } from "./generate";

export const PICTURES = 4;
const POLL = 1000;
const RETRY = 2000;

export interface PicturesState {
  offered: boolean; // the server has pictures at all
  reason?: string; // why they are not set up
  prompt: string;
  phase: "idle" | "starting" | "running" | "done" | "failed" | "cancelled";
  step: string;
  startedAt: number;
  run?: string;
  images: number[]; // those of the run that are there
  chosen?: { n: number; file: File };
  taking?: number; // picture that is being loaded
  cancelling: boolean;
  notice?: string;
  connectionLost: boolean;
  error?: string;
}

export const picturesBusy = (s: PicturesState) => s.phase === "starting" || s.phase === "running";
export const canDescribe = (s: PicturesState) =>
  s.offered && !s.reason && !!s.prompt.trim() && !picturesBusy(s);

/** A file name from the description; the ship is named after it. */
export const pictureName = (prompt: string) => `${exportName(`${prompt}.png`)}.png`;

const initial = (): PicturesState => ({
  offered: false, prompt: "", phase: "idle", step: "", startedAt: 0, images: [], cancelling: false,
  connectionLost: false,
});

export class Pictures {
  state = initial();
  onChange: () => void = () => {};

  private generation = 0; // of the run; answers for an earlier one are dropped
  private picks = 0; // the last click wins
  private failures = 0;
  private restoring = false;
  private cancelRequested = false;
  private made = ""; // the description of the run
  private timer?: ReturnType<typeof setTimeout>;

  constructor(private api: PictureApi, private store: Store, private take: (file: File) => void) {}

  /** Asks whether there are pictures; a server from before them leaves offered false. */
  async check(): Promise<void> {
    try {
      const { available, reason } = await this.api.available();
      this.set({ offered: true, reason: available ? undefined : reason ?? "Nicht eingerichtet." });
    } catch {
      // asked again another time
    }
  }

  describe(prompt: string): void {
    this.set({ prompt });
    this.save();
  }

  /** blocked: a ship is being made; shipClass: what the pictures should look like. */
  async start(blocked = false, shipClass?: string): Promise<void> {
    if (blocked || !canDescribe(this.state)) return;
    const { phase, prompt, startedAt } = this.state;
    this.cancelRequested = false;
    this.set({ phase: "starting", step: "Auftrag senden", startedAt: Date.now(), error: undefined });
    let id: string;
    try {
      ({ id } = await this.api.create(prompt, shipClass));
    } catch (error) {
      this.set({ phase, startedAt, cancelling: false, error: (error as Error).message });
      if (error instanceof ApiError && error.status === 503) await this.check();
      return;
    }
    this.dispose();
    this.picks++;
    this.failures = 0;
    this.restoring = false;
    this.made = prompt;
    this.set({
      phase: "running", run: id, images: [], chosen: undefined, taking: undefined,
      step: "Bildmodell starten", connectionLost: false, notice: undefined,
    });
    this.save();
    if (this.cancelRequested) {
      await this.cancel();
      if (this.state.phase !== "running") return;
    }
    await this.poll(this.generation);
  }

  async cancel(): Promise<void> {
    if (!picturesBusy(this.state)) return;
    this.set({ cancelling: true, error: undefined });
    if (this.state.phase === "starting") {
      this.cancelRequested = true; // there is no id yet
      return;
    }
    this.cancelRequested = false;
    const generation = this.generation;
    try {
      const status = await this.api.cancel(this.state.run!);
      if (generation !== this.generation || this.state.phase !== "running") return;
      // a run that finished first is picked up by the next poll
      if (status.state === "running") this.set({ cancelling: false });
      else this.finish(status);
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

  async pick(n: number): Promise<void> {
    const { run, images } = this.state;
    if (!run || !images.includes(n)) return;
    const pick = ++this.picks;
    this.set({ taking: n, error: undefined });
    try {
      const blob = await this.api.image(run, n);
      if (pick !== this.picks) return;
      const file = new File([blob], pictureName(this.made), { type: "image/png" });
      this.take(file);
      this.set({ taking: undefined, chosen: { n, file } });
    } catch (error) {
      if (pick === this.picks) this.set({ taking: undefined, error: (error as Error).message });
    }
  }

  /** The user chose other images: a picture still being loaded must not replace them. */
  dropPick(): void {
    if (this.state.taking === undefined) return;
    this.picks++;
    this.set({ taking: undefined });
  }

  /** Picks up the run of this tab after a reload, if the server still knows it. */
  restore(): void {
    let saved;
    try {
      saved = JSON.parse(this.store.load() ?? "null");
    } catch {
      return;
    }
    if (!saved) return;
    this.set({ prompt: String(saved.prompt ?? "") });
    if (typeof saved.run !== "string") return;
    this.restoring = true;
    this.set({ phase: "running", run: saved.run, startedAt: Number(saved.startedAt) });
    void this.poll(this.generation);
  }

  /** Stops the timer and forgets pending answers. */
  dispose(): void {
    this.generation++;
    clearTimeout(this.timer);
  }

  private async poll(generation: number): Promise<void> {
    const current = () => generation === this.generation && this.state.phase === "running";
    try {
      const status = await this.api.status(this.state.run!);
      if (!current()) return;
      this.failures = 0;
      this.restoring = false;
      this.made = status.prompt;
      if (status.state === "running") {
        this.set({ step: status.step, images: status.images, notice: undefined });
        this.timer = setTimeout(() => void this.poll(generation), POLL);
      } else {
        this.finish(status);
      }
    } catch (error) {
      if (!current()) return;
      if (error instanceof ApiError && error.status === 404) return this.forget(error.message);
      if (++this.failures >= MAX_FAILURES) {
        this.set({
          connectionLost: true, notice: undefined, error: `Keine Verbindung: ${(error as Error).message}`,
        });
        return;
      }
      this.set({ notice: "Verbindung unterbrochen, neuer Versuch …" });
      this.timer = setTimeout(() => void this.poll(generation), RETRY);
    }
  }

  private finish(status: PictureStatus): void {
    clearTimeout(this.timer);
    this.set({
      phase: status.state === "running" ? "running" : status.state,
      step: status.step, images: status.images,
      error: status.state === "failed" ? status.message ?? "Die Bilder sind fehlgeschlagen." : undefined,
      cancelling: false, connectionLost: false, notice: undefined,
    });
  }

  // the server does not know the run; after a reload that is not worth a message
  private forget(message: string): void {
    const error = this.restoring ? undefined : message;
    this.dispose();
    this.set({
      phase: "idle", run: undefined, images: [], chosen: undefined, taking: undefined,
      cancelling: false, notice: undefined, error,
    });
    this.save();
  }

  private save(): void {
    const { prompt, run, startedAt } = this.state;
    this.store.save(JSON.stringify({ prompt, run, startedAt }));
  }

  private set(patch: Partial<PicturesState>): void {
    this.state = { ...this.state, ...patch };
    this.onChange();
  }
}
