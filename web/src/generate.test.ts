import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, jobApi, type GeneratedShip, type JobStatus } from "./api";
import {
  canBuild, canCancel, canExport, canStart, checkFile, DEFAULT_SETTINGS, duration, exportName,
  Generator, MAX_FAILURES, MAX_IMAGES, shortage, type GeneratorApi, type Store,
} from "./generate";

const image = (name = "Frachter.png", type = "image/png", size = 10) =>
  new File([new Uint8Array(size)], name, { type });

const ship = (name: string): GeneratedShip =>
  ({ name, size: [1, 2, 3], blocks: [], iou: 0.9, notes: [], symmetric: true });

const status = (state: JobStatus["state"], step = "Fertig", message: string | null = null) =>
  ({ state, step, message });

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((ok, no) => { resolve = ok; reject = no; });
  return { promise, resolve, reject };
}

function fakeApi() {
  return {
    create: vi.fn<GeneratorApi["create"]>(async () => ({ id: "job1" })),
    split: vi.fn<GeneratorApi["split"]>(async () => []),
    status: vi.fn<GeneratorApi["status"]>(async () => status("done")),
    cancel: vi.fn<GeneratorApi["cancel"]>(async () => status("cancelled", "Abgebrochen")),
    build: vi.fn<GeneratorApi["build"]>(async () => ship("rebuilt")),
    ship: vi.fn<GeneratorApi["ship"]>(async () => ship("first")),
    export: vi.fn<GeneratorApi["export"]>(async (_id, name) => ({ name: `${name} (2)` })),
  };
}

function memory(): Store & { value: string | null } {
  return {
    value: null,
    load() { return this.value; },
    save(value) { this.value = value; },
  };
}

let api: ReturnType<typeof fakeApi>;
let store: ReturnType<typeof memory>;
let generator: Generator;
const state = () => generator.state;
const wait = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

async function ready(): Promise<void> {
  generator.pick([image()]);
  await generator.start();
  await wait();
}

beforeEach(() => {
  vi.useFakeTimers();
  api = fakeApi();
  store = memory();
  generator = new Generator(api, store);
});
afterEach(() => vi.useRealTimers());

describe("file", () => {
  it("accepts the four image types up to 20 MB", () => {
    for (const type of ["image/png", "image/jpeg", "image/webp", "image/bmp"]) {
      expect(checkFile(image("a", type))).toBeUndefined();
    }
    expect(checkFile({ name: "a.png", type: "image/png", size: 20 * 1024 * 1024 })).toBeUndefined();
  });

  it("refuses wrong type, too large and empty before sending", async () => {
    expect(checkFile(image("a.gif", "image/gif"))).toMatch(/PNG, JPG, WEBP oder BMP/);
    expect(checkFile({ name: "a.png", type: "image/png", size: 20 * 1024 * 1024 + 1 })).toMatch(/20 MB/);
    expect(checkFile(image("a.png", "image/png", 0))).toMatch(/leer/);
    generator.pick([image("a.gif", "image/gif")]);
    expect(state().fileError).toBeTruthy();
    expect(canStart(state())).toBe(false);
    await generator.start();
    expect(api.create).not.toHaveBeenCalled();
  });

  it("makes a ship name from the file name", () => {
    expect(exportName("Mein Frachter.final.png")).toBe("Mein Frachter.final");
    expect(exportName('a<b>:"c?*|.jpg')).toBe("a b c");
    expect(exportName("..png")).toBe("Schiff");
    expect(exportName("x".repeat(200) + ".png")).toHaveLength(80);
  });
});

describe("job", () => {
  it("polls once a second, one request at a time, and stops when finished", async () => {
    const first = deferred<JobStatus>();
    api.status.mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce(status("running", "3D-Form erzeugen"));
    generator.pick([image()]);
    expect(canStart(state())).toBe(true);
    await generator.start();
    expect(state().phase).toBe("running");
    expect(canStart(state())).toBe(false);
    expect(canCancel(state())).toBe(true);
    await wait(5000);
    expect(api.status).toHaveBeenCalledTimes(1);
    first.resolve(status("running", "Bild freistellen"));
    await wait();
    expect(state().step).toBe("Bild freistellen");
    await wait(1000);
    expect(state().step).toBe("3D-Form erzeugen");
    await wait(1000);
    expect(state().phase).toBe("ready");
    expect(state().ship?.name).toBe("first");
    expect(state().exportName).toBe("Frachter");
    await wait(10_000);
    expect(api.status).toHaveBeenCalledTimes(3);
  });

  it("keeps the earlier state when the upload is refused", async () => {
    await ready();
    api.create.mockRejectedValueOnce(new ApiError("Die KI ist gerade belegt.", 409));
    await generator.start();
    expect(state().phase).toBe("ready");
    expect(state().error).toBe("Die KI ist gerade belegt.");
    expect(state().ship?.name).toBe("first");
    expect(canStart(state())).toBe(true);
  });

  it("shows why a job failed and offers no settings", async () => {
    api.status.mockResolvedValue(status("failed", "Bild freistellen", "Kein Motiv erkannt."));
    await ready();
    expect(state().phase).toBe("failed");
    expect(state().error).toBe("Kein Motiv erkannt.");
    expect(canBuild(state())).toBe(false);
    expect(canExport(state())).toBe(false);
    expect(canStart(state())).toBe(true);
  });

  it("can build again when only the first build failed", async () => {
    api.status.mockResolvedValue(status("failed", "Blöcke und Farben bauen", "Kein Schiff."));
    await ready();
    expect(canBuild(state())).toBe(true);
    generator.change({ detail: 1000 });
    await wait(400);
    expect(state().phase).toBe("ready");
    expect(state().error).toBeUndefined();
    expect(canExport(state())).toBe(true);
  });

  it("keeps trying after a lost connection, then gives up until asked", async () => {
    api.status.mockRejectedValueOnce(new ApiError("Server nicht erreichbar.", 0))
      .mockResolvedValueOnce(status("running", "Bild freistellen"));
    await ready();
    expect(state().notice).toMatch(/Verbindung/);
    await wait(2000);
    expect(state().notice).toBeUndefined();

    api.status.mockRejectedValue(new ApiError("Server nicht erreichbar.", 0));
    await wait(60_000);
    expect(api.status).toHaveBeenCalledTimes(2 + MAX_FAILURES);
    expect(state().connectionLost).toBe(true);
    expect(state().error).toBeTruthy();

    api.status.mockResolvedValue(status("done"));
    generator.reconnect();
    await wait();
    expect(state().connectionLost).toBe(false);
    expect(state().phase).toBe("ready");
  });

  it("starts clean when the server does not know the job any more", async () => {
    api.status.mockRejectedValue(new ApiError("Diesen Auftrag gibt es nicht (mehr).", 404));
    await ready();
    expect(state().phase).toBe("idle");
    expect(state().error).toMatch(/erneut erzeugen/);
    expect(store.value).toBeNull();
  });

  it("cancels, and a late poll answer changes nothing", async () => {
    const late = deferred<JobStatus>();
    api.status.mockReturnValueOnce(late.promise);
    await ready();
    const cancelled = deferred<JobStatus>();
    api.cancel.mockReturnValueOnce(cancelled.promise);
    const done = generator.cancel();
    expect(state().cancelling).toBe(true);
    expect(canCancel(state())).toBe(false);
    expect(canStart(state())).toBe(false);
    cancelled.resolve(status("cancelled", "Abgebrochen"));
    await done;
    late.resolve(status("done"));
    await wait(5000);
    expect(state().phase).toBe("cancelled");
    expect(state().cancelling).toBe(false);
    expect(api.ship).not.toHaveBeenCalled();
    expect(canStart(state())).toBe(true);
  });

  it("cancels a job whose id is still on the way", async () => {
    const created = deferred<{ id: string }>();
    api.create.mockReturnValueOnce(created.promise);
    generator.pick([image()]);
    const started = generator.start();
    await generator.cancel();
    expect(api.cancel).not.toHaveBeenCalled();
    created.resolve({ id: "job1" });
    await started;
    await wait();
    expect(api.cancel).toHaveBeenCalledWith("job1");
    expect(state().phase).toBe("cancelled");
  });

  it("stays running when cancelling fails", async () => {
    api.status.mockResolvedValue(status("running", "3D-Form erzeugen"));
    await ready();
    api.cancel.mockRejectedValueOnce(new ApiError("Server nicht erreichbar.", 0));
    await generator.cancel();
    expect(state().phase).toBe("running");
    expect(state().error).toMatch(/Abbrechen/);
    expect(canCancel(state())).toBe(true);
  });
});

describe("settings", () => {
  it("build once after a pause, with all options", async () => {
    await ready();
    generator.change({ detail: 900 });
    await wait(300);
    generator.change({ glow: false });
    expect(state().building).toBe(true);
    expect(canExport(state())).toBe(false);
    await wait(399);
    expect(api.build).not.toHaveBeenCalled();
    await wait(1);
    expect(api.build).toHaveBeenCalledTimes(1);
    expect(api.build).toHaveBeenCalledWith("job1", { ...DEFAULT_SETTINGS, detail: 900, glow: false });
    expect(state().building).toBe(false);
    expect(state().ship?.name).toBe("rebuilt");
  });

  it("drop older answers and errors, and keep the old ship meanwhile", async () => {
    await ready();
    const old = deferred<GeneratedShip>();
    const newer = deferred<GeneratedShip>();
    api.build.mockReturnValueOnce(old.promise).mockReturnValueOnce(newer.promise);
    generator.change({ detail: 900 });
    await wait(400);
    generator.change({ detail: 1000 });
    old.resolve(ship("old"));
    await wait();
    expect(state().ship?.name).toBe("first");
    expect(state().building).toBe(true);
    await wait(400);
    newer.resolve(ship("newer"));
    await wait();
    expect(state().ship?.name).toBe("newer");

    const superseded = deferred<GeneratedShip>();
    api.build.mockReturnValueOnce(superseded.promise);
    generator.change({ detail: 1100 });
    await wait(400);
    generator.change({ detail: 1200 });
    superseded.reject(new ApiError("Eine neuere Anfrage hat diese ersetzt.", 409));
    await wait();
    expect(state().buildError).toBeUndefined();
    await wait(400);
    expect(state().ship?.name).toBe("rebuilt");
  });

  it("show the ship of the server after a failed build", async () => {
    await ready();
    api.build.mockRejectedValueOnce(new ApiError("Kein Schiff möglich.", 422));
    api.ship.mockResolvedValueOnce(ship("server"));
    generator.change({ detail: 300 });
    await wait(400);
    expect(state().buildError).toBe("Kein Schiff möglich.");
    expect(state().ship?.name).toBe("server");
    expect(canExport(state())).toBe(true);
  });

  it("block the export while the server ship is unknown", async () => {
    await ready();
    api.build.mockRejectedValueOnce(new ApiError("Server nicht erreichbar.", 0));
    api.ship.mockRejectedValueOnce(new ApiError("Server nicht erreichbar.", 0));
    generator.change({ detail: 300 });
    await wait(400);
    expect(canExport(state())).toBe(false);
    generator.change({});
    await wait(400);
    expect(canExport(state())).toBe(true);
  });
});

describe("export", () => {
  it("reports the final name and blocks a second click", async () => {
    await ready();
    const answer = deferred<{ name: string }>();
    api.export.mockReturnValueOnce(answer.promise);
    const saved = vi.fn();
    generator.onExported = saved;
    const done = generator.export();
    expect(canExport(state())).toBe(false);
    answer.resolve({ name: "Frachter (2)" });
    await done;
    expect(state().exported).toBe("Frachter (2)");
    expect(saved).toHaveBeenCalledTimes(1);
    generator.change({ detail: 900 });
    expect(state().exported).toBeUndefined();
  });

  it("needs a name and shows the refusal of the server", async () => {
    await ready();
    generator.rename("  ");
    expect(canExport(state())).toBe(false);
    generator.rename("CON");
    api.export.mockRejectedValueOnce(new ApiError("„CON“ ist reserviert.", 422));
    await generator.export();
    expect(api.export).toHaveBeenCalledWith("job1", "CON");
    expect(state().exportError).toBe("„CON“ ist reserviert.");
    expect(canExport(state())).toBe(true);
  });
});

describe("reload", () => {
  async function reload(): Promise<void> {
    generator.dispose();
    generator = new Generator(api, store);
    generator.restore();
    await wait();
  }

  it("restores a running job", async () => {
    api.status.mockResolvedValue(status("running", "3D-Form erzeugen"));
    await ready();
    const started = state().startedAt;
    await wait(3000);
    await reload();
    expect(state().phase).toBe("running");
    expect(state().step).toBe("3D-Form erzeugen");
    expect(state().startedAt).toBe(started);
    expect(state().fileName).toBe("Frachter.png");
  });

  it("restores a finished job with its settings and name", async () => {
    await ready();
    generator.change({ detail: 1500 });
    await wait(400);
    generator.rename("Kahn");
    api.build.mockClear();
    await reload();
    expect(state().phase).toBe("ready");
    expect(state().settings.detail).toBe(1500);
    expect(state().exportName).toBe("Kahn");
    await wait(1000);
    expect(api.build).not.toHaveBeenCalled();
  });

  it("builds again when settings had not arrived yet", async () => {
    await ready();
    generator.change({ detail: 1500 });
    await reload();
    await wait(400);
    expect(api.build).toHaveBeenCalledWith("job1", { ...DEFAULT_SETTINGS, detail: 1500 });
  });

  it("starts clean, silently, when the job is unknown or the entry is broken", async () => {
    await ready();
    api.status.mockRejectedValue(new ApiError("weg", 404));
    await reload();
    expect(state().phase).toBe("idle");
    expect(state().error).toBeUndefined();
    expect(store.value).toBeNull();

    store.value = "{kaputt";
    await reload();
    expect(state().phase).toBe("idle");
  });
});

describe("a second job while the first is busy", () => {
  const second = async () => {
    api.create.mockResolvedValueOnce({ id: "job2" });
    api.ship.mockResolvedValueOnce(ship("second"));
    generator.clear(); // picking adds to the images, another ship starts anew
    generator.pick([image("Zwei.png")]);
    await generator.start();
    await wait();
  };

  it("drops the pending build of the first", async () => {
    await ready();
    const old = deferred<GeneratedShip>();
    api.build.mockReturnValueOnce(old.promise);
    generator.change({ detail: 900 });
    await wait(400);
    await second();
    old.resolve(ship("old"));
    await wait();
    expect(state().ship?.name).toBe("second");
    expect(state().shipJob).toBe("job2");
    expect(state().building).toBe(false);
    expect(state().settings).toEqual({ ...DEFAULT_SETTINGS, detail: 900 });
  });

  it("keeps the pending export of the first apart, but still reports it saved", async () => {
    await ready();
    const answer = deferred<{ name: string }>();
    api.export.mockReturnValueOnce(answer.promise);
    const saved = vi.fn();
    generator.onExported = saved;
    const done = generator.export();
    await second();
    answer.resolve({ name: "Frachter" });
    await done;
    expect(saved).toHaveBeenCalledTimes(1);
    expect(state().exported).toBeUndefined();
    expect(state().exporting).toBe(false);
    expect(state().exportName).toBe("Zwei");
    expect(canExport(state())).toBe(true);
  });

  it("does not rebuild it because restored settings of an earlier job were unbuilt", async () => {
    store.value = JSON.stringify({ job: "gone", built: false });
    api.status.mockRejectedValueOnce(new ApiError("weg", 404));
    generator.restore();
    await wait();
    await ready();
    await wait(1000);
    expect(api.build).not.toHaveBeenCalled();
    expect(JSON.parse(store.value!).built).toBe(true);
  });

  it("ends as ready when it is refused while a failed first build is rebuilt", async () => {
    api.status.mockResolvedValue(status("failed", "Blöcke und Farben bauen", "Kein Schiff."));
    await ready();
    const upload = deferred<{ id: string }>();
    api.create.mockReturnValueOnce(upload.promise);
    generator.change({ detail: 1000 });
    const started = generator.start();
    await wait(400);
    upload.reject(new ApiError("Die KI ist gerade belegt.", 409));
    await started;
    expect(state().phase).toBe("ready");
    expect(state().error).toBe("Die KI ist gerade belegt.");
    expect(canExport(state())).toBe(true);
  });

  it("keeps the refusal when the rebuild answers after it", async () => {
    api.status.mockResolvedValue(status("failed", "Blöcke und Farben bauen", "Kein Schiff."));
    await ready();
    api.create.mockRejectedValueOnce(new ApiError("Die KI ist gerade belegt.", 409));
    generator.change({ detail: 1000 });
    await generator.start();
    await wait(400);
    expect(state().phase).toBe("ready");
    expect(state().error).toBe("Die KI ist gerade belegt.");
  });
});

describe("a server that was restarted", () => {
  const gone = () => new ApiError("weg", 404);

  async function expectOfferToCreateAgain(): Promise<void> {
    expect(state().error).toMatch(/Bitte das Bild erneut erzeugen\.$/);
    expect(state().buildError).toBeUndefined(); // so there is no "Erneut bauen"
    expect(state().building).toBe(false);
    expect(state().exporting).toBe(false);
    expect(state().ship?.name).toBe("first");
    expect(canBuild(state())).toBe(false);
    expect(canExport(state())).toBe(false);
    expect(canStart(state())).toBe(true);
    await generator.start();
    await wait();
    expect(canBuild(state())).toBe(true);
  }

  it("is noticed by a build", async () => {
    await ready();
    api.build.mockRejectedValue(gone());
    generator.change({ length: 40 });
    await wait(400);
    await expectOfferToCreateAgain();
  });

  it("is noticed by an export", async () => {
    await ready();
    api.export.mockRejectedValue(gone());
    await generator.export();
    await expectOfferToCreateAgain();
  });
});

describe("turning", () => {
  it("is off at first and sent with a build", async () => {
    expect(DEFAULT_SETTINGS.turn).toBe(false);
    await ready();
    generator.change({ turn: true });
    await wait(400);
    expect(api.build).toHaveBeenLastCalledWith("job1", { ...DEFAULT_SETTINGS, turn: true });
  });
});

describe("alignment", () => {
  it("is automatic at first and sent with a build", async () => {
    expect(DEFAULT_SETTINGS.align).toBe("auto");
    await ready();
    generator.change({ align: "off" });
    await wait(400);
    expect(api.build).toHaveBeenLastCalledWith("job1", { ...DEFAULT_SETTINGS, align: "off" });
  });

  it("is filled in for a session saved without it", () => {
    store.save(JSON.stringify({ job: "job1", settings: { detail: 900 }, built: true }));
    generator.restore();
    expect(state().settings).toEqual({ ...DEFAULT_SETTINGS, detail: 900 });
  });
});

describe("several images", () => {
  const names = () => state().files.map((f) => f.name);

  it("collects up to six images and removes them one by one", async () => {
    generator.pick([image("1.png"), image("2.png")]);
    generator.pick([image("3.png")]);
    expect(names()).toEqual(["1.png", "2.png", "3.png"]);
    generator.remove(1);
    expect(names()).toEqual(["1.png", "3.png"]);
    generator.pick([4, 5, 6, 7, 8].map((n) => image(`${n}.png`)));
    expect(state().files).toHaveLength(MAX_IMAGES);
    expect(state().fileError).toBe("Höchstens 6 Bilder.");
    generator.remove(0);
    expect(state().fileError).toBeUndefined();
    generator.clear();
    expect(names()).toEqual([]);
    expect(canStart(state())).toBe(false);
  });

  it("keeps the good images and names the bad one", () => {
    generator.pick([image("1.png"), image("a.gif", "image/gif")]);
    expect(names()).toEqual(["1.png"]);
    expect(state().fileError).toBe("a.gif: Bitte ein Bild als PNG, JPG, WEBP oder BMP wählen.");
    expect(canStart(state())).toBe(true);
  });

  it("takes the same file only once", () => {
    const one = new File(["a"], "1.png", { type: "image/png", lastModified: 5 });
    generator.pick([one]);
    generator.pick([new File(["a"], "1.png", { type: "image/png", lastModified: 5 }), image("2.png")]);
    expect(names()).toEqual(["1.png", "2.png"]);
    expect(state().fileError).toBe("1.png ist schon gewählt.");
  });

  it("sends the pose only when it is chosen, so that an older server still answers", async () => {
    const send = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", send);
    await jobApi.build("j", DEFAULT_SETTINGS);
    await jobApi.build("j", { ...DEFAULT_SETTINGS, lay: "flat" });
    expect(JSON.parse(send.mock.calls[0][1].body as string)).not.toHaveProperty("lay");
    expect(JSON.parse(send.mock.calls[1][1].body as string).lay).toBe("flat");
    vi.unstubAllGlobals();
  });

  it("sends the colour details only when they are not normal", async () => {
    const send = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", send);
    await jobApi.build("j", DEFAULT_SETTINGS);
    await jobApi.build("j", { ...DEFAULT_SETTINGS, paint: "fine" });
    expect(JSON.parse(send.mock.calls[0][1].body as string)).not.toHaveProperty("paint");
    expect(JSON.parse(send.mock.calls[1][1].body as string).paint).toBe("fine");
    vi.unstubAllGlobals();
  });

  it("refuses more than 60 MB in all", () => {
    const big = (name: string) => image(name, "image/png", 20 * 1024 * 1024);
    generator.pick([big("1.png"), big("2.png"), big("3.png"), image("4.png")]);
    expect(names()).toEqual(["1.png", "2.png", "3.png"]);
    expect(state().fileError).toMatch(/zusammen größer als 60 MB/);
  });

  it("sends them all, names the ship after the first and survives a reload", async () => {
    generator.pick([image("Falke.png"), image("Unten.png"), image("Seite.png")]);
    await generator.start();
    expect(api.create.mock.calls[0][0].map((f) => f.name)).toEqual(["Falke.png", "Unten.png", "Seite.png"]);
    expect(state().fileName).toBe("Falke.png und 2 weitere");
    expect(state().exportName).toBe("Falke");
    expect(state().images).toBe(3);
    const again = new Generator(api, store);
    again.restore();
    expect(again.state.images).toBe(3);
    again.dispose();
  });

  it("says how long it takes", () => {
    expect(duration(1)).toBe("Dauert etwa eine Minute, wenn die Grafikkarte frei ist.");
    expect(duration(2)).toBe("Dauert etwa 1:35 Minuten, wenn die Grafikkarte frei ist.");
    expect(duration(5)).toBe("Dauert etwa 3:20 Minuten, wenn die Grafikkarte frei ist.");
    expect(duration(5, 1485)).toBe("Noch etwa 25 Minuten.");
    expect(duration(5, 50)).toBe("Noch etwa eine Minute.");
  });

  it("takes wishes before there is a ship and keeps them for the next, but not its pose", async () => {
    const targets = { max_credits: 50000 };
    generator.pick([image()]);
    generator.change({ targets, length: 80 });
    await wait(500);
    expect(api.build).not.toHaveBeenCalled();
    await generator.start();
    expect(api.create.mock.calls[0][1]).toEqual({ ...DEFAULT_SETTINGS, targets, length: 80 });
    await wait();
    generator.change({ flip_front: true, shape: 1, detail: 700 });
    await wait(500);
    await generator.start();
    expect(api.create.mock.calls[1][1]).toEqual({ ...DEFAULT_SETTINGS, targets, length: 80, detail: 700 });
    generator.change({ length: 200 }); // not while a job is running
    expect(state().settings.length).toBe(80);
  });

  it("sends the sides of the images and builds again when one is changed", async () => {
    const [a, b] = [image("a.png"), image("b.png")];
    generator.pick([a, b]);
    generator.setSide(a, "front");
    await generator.start();
    await wait();
    expect(api.create).toHaveBeenCalledWith([a, b], { ...DEFAULT_SETTINGS, sides: ["front", "auto"] });
    expect(state().phase).toBe("ready");
    generator.setSide(b, "top");
    await wait(500);
    expect(api.build).toHaveBeenCalledWith("job1", { ...DEFAULT_SETTINGS, sides: ["front", "top"] });
    generator.setSide(a, "auto");
    generator.setSide(b, "auto");
    await wait(500);
    expect(state().settings.sides).toBeUndefined();
    expect(api.build).toHaveBeenCalledTimes(2);
    // other images than those of the ship are only for the next one
    generator.remove(0);
    generator.setSide(b, "back");
    await wait(500);
    expect(api.build).toHaveBeenCalledTimes(2);
    expect(api.create).toHaveBeenCalledTimes(1);
  });

  it("warns if the GPU is short of memory", () => {
    expect(shortage({ free: 1187, enough: 7000 })).toMatch(/^Nur 1,2 GB Grafikspeicher frei, nötig sind etwa 7 GB\./);
    expect(shortage({ free: 9000, enough: 7000 })).toBe("");
    expect(shortage({ free: null, enough: 7000 })).toBe("");
    expect(shortage()).toBe("");
  });

  it("takes the remaining time from the server and forgets it for the next job", async () => {
    api.status.mockResolvedValueOnce({ ...status("running", "3D-Form 1 von 2 erzeugen"), remaining: 400 });
    api.status.mockResolvedValueOnce(status("running", "Blöcke und Farben bauen"));
    generator.pick([image()]);
    await generator.start();
    await wait();
    expect(state().remaining).toBe(400);
    await wait(1000);
    expect(state().remaining).toBeUndefined();
  });

  it("asks for the shape of one image", async () => {
    await ready();
    generator.change({ shape: 3 });
    await wait(400);
    expect(api.build).toHaveBeenCalledWith("job1", { ...DEFAULT_SETTINGS, shape: 3 });
  });
});

describe("a generated picture", () => {
  it("replaces the chosen images and names the ship", async () => {
    generator.pick([image("a.png"), image("b.png")]);
    generator.take(image("Ein Frachter.png"));
    expect(state().files.map((f) => f.name)).toEqual(["Ein Frachter.png"]);
    await generator.start();
    expect(api.create).toHaveBeenCalledWith(state().files, DEFAULT_SETTINGS);
    expect(state().exportName).toBe("Ein Frachter");
  });
});
describe("an image with several views", () => {
  const views = () => [1, 2].map((n) => image(`Schiff (Ansicht ${n}).png`));

  it("comes in as its views and can be taken whole after all", async () => {
    const parts = views();
    api.split.mockResolvedValueOnce(parts);
    const adding = generator.add([image("Schiff.png")]);
    expect(state().splitting).toBe(true);
    expect(canStart(state())).toBe(false);
    await adding;
    expect(state().files).toEqual(parts);
    expect(canStart(state())).toBe(true);
    generator.unsplit();
    expect(state().files.map((file) => file.name)).toEqual(["Schiff.png"]);
    expect(state().sheet).toBeUndefined();
  });

  it("keeps the image if nothing is found or the server cannot tell", async () => {
    api.split.mockResolvedValueOnce([]).mockRejectedValueOnce(new Error("404"));
    await generator.add([image("a.png"), image("b.png")]);
    expect(state().files.map((file) => file.name)).toEqual(["a.png", "b.png"]);
    expect(state().sheet).toBeUndefined();
  });

  it("is dropped if everything is removed in the meantime", async () => {
    const adding = generator.add([image("Schiff.png")]);
    generator.clear();
    await adding;
    expect(state().files).toEqual([]);
    expect(state().splitting).toBe(false);
  });

  it("names the ship after the whole image", () => {
    expect(exportName("Schiff (Ansicht 1).png")).toBe("Schiff");
  });
});
