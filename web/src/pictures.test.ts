import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, type PictureApi, type PictureStatus } from "./api";
import { canDescribe, pictureName, Pictures, picturesBusy } from "./pictures";
import { MAX_FAILURES, type Store } from "./generate";

const status = (
  state: PictureStatus["state"], images: number[] = [1, 2, 3, 4], step = "Fertig", message: string | null = null,
) => ({ state, images, step, message, prompt: "Ein Frachter" });

function fakeApi() {
  return {
    available: vi.fn<PictureApi["available"]>(async () => ({ available: true, reason: null })),
    create: vi.fn<PictureApi["create"]>(async () => ({ id: "run1" })),
    status: vi.fn<PictureApi["status"]>(async () => status("done")),
    cancel: vi.fn<PictureApi["cancel"]>(async () => status("cancelled", [1])),
    image: vi.fn<PictureApi["image"]>(async () => new Blob(["png"], { type: "image/png" })),
    url: (run: string, n: number) => `/api/pictures/${run}/${n}`,
  };
}

function memory(): Store & { value: string | null } {
  return { value: null, load() { return this.value; }, save(value) { this.value = value; } };
}

let api: ReturnType<typeof fakeApi>;
let store: ReturnType<typeof memory>;
let taken: File[];
let pictures: Pictures;
const state = () => pictures.state;
const wait = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
const make = () => new Pictures(api, store, (file) => taken.push(file));

async function offered(text = "Ein Frachter"): Promise<void> {
  await pictures.check();
  pictures.describe(text);
}

async function made(): Promise<void> {
  await offered();
  await pictures.start();
  await wait();
}

beforeEach(() => {
  vi.useFakeTimers();
  api = fakeApi();
  store = memory();
  taken = [];
  pictures = make();
});
afterEach(() => vi.useRealTimers());

describe("offer", () => {
  it("stays away with a server without pictures, and asks again later", async () => {
    api.available.mockRejectedValueOnce(new ApiError("Fehler 404 vom Server.", 404));
    await pictures.check();
    expect(state().offered).toBe(false);
    pictures.describe("x");
    expect(canDescribe(state())).toBe(false);
    await pictures.check();
    expect(state().offered).toBe(true);
    expect(canDescribe(state())).toBe(true);
  });

  it("says why it is not set up", async () => {
    api.available.mockResolvedValue({ available: false, reason: "Es fehlt etwas." });
    await offered();
    expect(state()).toMatchObject({ offered: true, reason: "Es fehlt etwas." });
    expect(canDescribe(state())).toBe(false);
    await pictures.start();
    expect(api.create).not.toHaveBeenCalled();
  });

  it("needs a description", async () => {
    await offered(" \n ");
    expect(canDescribe(state())).toBe(false);
  });
});

describe("run", () => {
  it("shows the pictures one by one", async () => {
    api.status.mockResolvedValueOnce(status("running", [], "Bildmodell laden"))
      .mockResolvedValueOnce(status("running", [1], "Bild 2 von 4 erzeugen"));
    await made();
    expect(state()).toMatchObject({ phase: "running", step: "Bildmodell laden", images: [] });
    expect(picturesBusy(state())).toBe(true);
    expect(canDescribe(state())).toBe(false);
    await wait(1000);
    expect(state().images).toEqual([1]);
    await wait(1000);
    expect(state()).toMatchObject({ phase: "done", images: [1, 2, 3, 4] });
    expect(api.create).toHaveBeenCalledWith("Ein Frachter", undefined);
  });

  it("is not started while a ship is made", async () => {
    await offered();
    await pictures.start(true);
    expect(api.create).not.toHaveBeenCalled();
  });

  it("keeps the earlier pictures if the next run is refused", async () => {
    await made();
    api.create.mockRejectedValueOnce(new ApiError("Die KI ist gerade belegt.", 409));
    await pictures.start();
    expect(state()).toMatchObject({
      phase: "done", images: [1, 2, 3, 4], error: "Die KI ist gerade belegt.",
    });
  });

  it("says why it failed", async () => {
    api.status.mockResolvedValue(status("failed", [1], "Bild 2", "Der Grafikspeicher reicht nicht."));
    await made();
    expect(state()).toMatchObject({ phase: "failed", error: "Der Grafikspeicher reicht nicht.", images: [1] });
    expect(canDescribe(state())).toBe(true);
  });

  it("is cancelled", async () => {
    api.status.mockResolvedValue(status("running", [1]));
    await made();
    await pictures.cancel();
    expect(api.cancel).toHaveBeenCalledWith("run1");
    expect(state()).toMatchObject({ phase: "cancelled", cancelling: false, images: [1] });
    await wait(5000);
    expect(api.status).toHaveBeenCalledTimes(1);
  });

  it("is cancelled while it is still being started", async () => {
    let answer!: (value: { id: string }) => void;
    api.create.mockReturnValueOnce(new Promise((ok) => { answer = ok; }));
    await offered();
    const started = pictures.start();
    await pictures.cancel();
    expect(api.cancel).not.toHaveBeenCalled();
    answer({ id: "run1" });
    await started;
    expect(api.cancel).toHaveBeenCalledWith("run1");
    expect(state().phase).toBe("cancelled");
  });

  it("gives up after some failed polls and goes on on request", async () => {
    api.status.mockRejectedValue(new ApiError("Server nicht erreichbar.", 0));
    await made();
    await wait(2000 * MAX_FAILURES);
    expect(state().connectionLost).toBe(true);
    api.status.mockResolvedValue(status("done"));
    pictures.reconnect();
    await wait();
    expect(state()).toMatchObject({ phase: "done", connectionLost: false, error: undefined });
  });

  it("is forgotten if the server does not know it", async () => {
    api.status.mockRejectedValue(new ApiError("Diese Bilder gibt es nicht (mehr).", 404));
    await made();
    expect(state()).toMatchObject({ phase: "idle", images: [] });
    expect(state().error).toContain("nicht (mehr)");
  });
});

describe("reload", () => {
  it("finds the run and the description again", async () => {
    api.status.mockResolvedValue(status("running", [1], "Bild 2 von 4 erzeugen"));
    await made();
    pictures.dispose();
    pictures = make();
    pictures.restore();
    expect(state()).toMatchObject({ phase: "running", prompt: "Ein Frachter" });
    await wait();
    expect(state()).toMatchObject({ run: "run1", images: [1] });
  });

  it("says nothing about a run that is gone", async () => {
    store.value = JSON.stringify({ run: "old", prompt: "Ein Jäger", startedAt: 1 });
    api.status.mockRejectedValue(new ApiError("weg", 404));
    pictures.restore();
    await wait();
    expect(state()).toMatchObject({ phase: "idle", prompt: "Ein Jäger", error: undefined, run: undefined });
  });

  it("starts clean with broken storage", () => {
    store.value = "{";
    pictures.restore();
    expect(state().phase).toBe("idle");
  });
});

describe("choice", () => {
  it("takes a picture as a file named after the description", async () => {
    await made();
    await pictures.pick(2);
    expect(api.image).toHaveBeenCalledWith("run1", 2);
    expect(taken.map((f) => [f.name, f.type])).toEqual([["Ein Frachter.png", "image/png"]]);
    expect(state().chosen).toEqual({ n: 2, file: taken[0] });
  });

  it("lets the last click win", async () => {
    await made();
    let answer!: (blob: Blob) => void;
    api.image.mockReturnValueOnce(new Promise((ok) => { answer = ok; }));
    const slow = pictures.pick(1);
    await pictures.pick(3);
    answer(new Blob(["x"]));
    await slow;
    expect(taken).toHaveLength(1);
    expect(state().chosen?.n).toBe(3);
  });

  it("does not replace images chosen while a picture was loading", async () => {
    await made();
    let answer!: (blob: Blob) => void;
    api.image.mockReturnValueOnce(new Promise((ok) => { answer = ok; }));
    const slow = pictures.pick(1);
    pictures.dropPick();
    expect(state().taking).toBeUndefined();
    answer(new Blob(["x"]));
    await slow;
    expect(taken).toHaveLength(0);
    expect(state().chosen).toBeUndefined();
  });

  it("says when a picture cannot be loaded", async () => {
    await made();
    api.image.mockRejectedValueOnce(new ApiError("Dieses Bild gibt es nicht.", 404));
    await pictures.pick(1);
    expect(state()).toMatchObject({ error: "Dieses Bild gibt es nicht.", taking: undefined });
    expect(taken).toEqual([]);
  });

  it("makes names the server accepts", () => {
    expect(pictureName("Frachter. Mit \"Flügeln\"\nund 2/3 Rot.")).toBe("Frachter. Mit Flügeln und 2 3 Rot.png");
    expect(pictureName("x".repeat(500))).toBe(`${"x".repeat(80)}.png`);
    expect(pictureName("???")).toBe("Schiff.png");
  });
});
