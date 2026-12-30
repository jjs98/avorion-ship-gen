import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, jobApi, type InteriorChoices, type InteriorValues } from "./api";
import { DEFAULT_SETTINGS, Generator, type GeneratorApi, type Store } from "./generate";
import {
  armorLabel, buildingText, choicesLoader, costRows, groupNotes, isOn, materialHint, setAmount, setOn, valueRows,
} from "./interior";

const choices: InteriorChoices = {
  materials: ["Eisen", "Titan", "Naonit", "Trinium", "Xanion", "Ogonit", "Avorion"],
  armor: [{ id: "none", label: "Keine" }, { id: "high", label: "Viel" }],
  armor_built: [0, 1, 1, 3, 3, 5, 5],
  classes: [{
    id: "warship", label: "Kampfschiff", armor: "high",
    preset: [[], [], ["ShieldGenerator"], [], [], [], []],
  }],
  components: [],
  defaults: {
    enabled: true, ship_class: "warship", material: 1, armor: null, amounts: {}, select: {}, extras: [],
  },
};
const defaults = choices.defaults;
const shield = { id: "ShieldGenerator", name: "Schildgenerator", group: "optional" as const,
  help: "Legt einen Schild um das Schiff.", built: [2, 2, 2, 3, 4, 4, 6] };
const academy = { ...shield, id: "Academy", group: "extra" as const };

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("parts", () => {
  it("follows class and material until the user decides", () => {
    expect(isOn(shield, defaults, choices)).toBe(false);
    expect(isOn(shield, { ...defaults, material: 2 }, choices)).toBe(true);
    const off = { ...defaults, material: 2, ...setOn(shield, { ...defaults, material: 2 }, false) };
    expect(isOn(shield, off, choices)).toBe(false);
  });

  it("keeps the extras in a list", () => {
    const on = { ...defaults, ...setOn(academy, defaults, true) };
    expect(on.extras).toEqual(["Academy"]);
    expect(isOn(academy, on, choices)).toBe(true);
    expect({ ...on, ...setOn(academy, on, false) }.extras).toEqual([]);
  });

  it("keeps only amounts that differ from normal", () => {
    const more = { ...defaults, ...setAmount("Engine", defaults, "more") };
    expect(more.amounts).toEqual({ Engine: "more" });
    expect(setAmount("Engine", more, "normal").amounts).toEqual({});
  });

  it("says which material is used instead", () => {
    expect(materialHint(shield.built, 1, choices.materials)).toBe(
      "braucht Naonit (muss freigeschaltet sein)");
    expect(materialHint(choices.armor_built, 2, choices.materials)).toBe("wird in Titan gebaut");
    expect(materialHint(shield.built, 3, choices.materials)).toBe("");
  });

  it("names the armour of the class", () => {
    expect(armorLabel(choices, "warship")).toBe("Nach Klasse (Viel)");
  });
});

describe("values", () => {
  const values: InteriorValues = {
    mass: 52345.6, max_velocity: 362.4, acceleration: 41.25, brake: 60, yaw: 0.35, pitch: 0.45,
    roll: 0.671, energy_yield: 1.93e9, energy_use: 4.6e8, stored_energy: 2e10, shield: 0, cargo: 90.4,
    hangar: 0, torpedoes: 3, sockets: 4, crew_needed: 3, crew_places: 9, academy_places: 0,
    cloning_places: 0, money: 27992.4, resources: 13419, estimated: [],
  };
  const rows = (patch: Partial<InteriorValues> = {}) =>
    new Map(valueRows({ ...values, ...patch }));

  it("writes them with units in German", () => {
    const found = rows();
    expect(found.get("Tempo")).toBe("362 m/s");
    expect(["Gieren", "Nicken", "Rollen"].map((name) => found.get(name)))
      .toEqual(["0,35 rad/s", "0,45 rad/s", "0,67 rad/s"]);
    expect(found.get("Slots")).toBe("4");
    expect(found.get("Strom erzeugt")).toBe("1,93 GW");
    expect(found.get("Strom verbraucht")).toBe("460 MW");
    expect(found.get("Crew nötig / Plätze")).toBe("3 / 9");
  });

  it("lists the costs by resource, with a sum if there are several", () => {
    const costs = (by_material?: number[]) => costRows({ ...values, by_material });
    expect(costs([0, 13419, 0, 0, 0, 0, 0])).toEqual([["Credits", "27.992"], ["Titan", "13.419"]]);
    expect(costs([400, 13019, 0, 0, 0, 0, 0])).toEqual([
      ["Credits", "27.992"], ["Eisen", "400"], ["Titan", "13.019"], ["Material gesamt", "13.419"]]);
    expect(costs()).toEqual([["Credits", "27.992"], ["Material gesamt", "13.419"]]);
  });

  it("shows places of academy and clones only if there are any", () => {
    expect(rows().has("Akademieplätze")).toBe(false);
    expect(rows({ academy_places: 5 }).get("Akademieplätze")).toBe("5");
  });

  it("marks what the model only estimates", () => {
    const found = rows({ estimated: ["Tempo und Drehen: nur bis 155 Blocklängen gemessen"] });
    expect(found.get("Tempo")).toBe("362 m/s (geschätzt)");
    expect(found.get("Slots")).toBe("4");
  });
});

describe("settings", () => {
  const ship = { name: "s", size: [1, 2, 3], blocks: [], iou: 1, notes: [], symmetric: true };
  function setup() {
    vi.useFakeTimers();
    const api: GeneratorApi = {
      create: vi.fn(async () => ({ id: "j" })),
      status: vi.fn(async () => ({ state: "done" as const, step: "Fertig", message: null })),
      cancel: vi.fn(), ship: vi.fn(async () => ship), build: vi.fn(async () => ship), export: vi.fn(),
    } as unknown as GeneratorApi;
    let saved: string | null = null;
    const store: Store = { load: () => saved, save: (value) => { saved = value; } };
    return { api, generator: new Generator(api, store) };
  }
  const start = async (generator: Generator) => {
    generator.pick([new File([new Uint8Array(1)], "a.png", { type: "image/png" })]);
    await generator.start();
    await vi.advanceTimersByTimeAsync(0);
  };

  it("has no interior as long as the server offers none", async () => {
    const { generator } = setup();
    await start(generator);
    expect(generator.state.settings.interior).toBeUndefined();
  });

  it("starts with the defaults of the server, sends changes and keeps them for the next job", async () => {
    const { api, generator } = setup();
    generator.offerInterior(defaults);
    await start(generator);
    expect(generator.state.settings.interior).toEqual(defaults);
    expect(api.build).not.toHaveBeenCalled(); // the first ship already has it
    generator.change({ interior: { ...defaults, ship_class: "miner" } });
    await vi.advanceTimersByTimeAsync(400);
    expect(vi.mocked(api.build).mock.calls[0][1].interior?.ship_class).toBe("miner");
    await start(generator);
    expect(vi.mocked(api.create).mock.calls[1][1].interior?.ship_class).toBe("miner");
  });

  it("gets the defaults when the choices arrive after the ship", async () => {
    const { generator } = setup();
    await start(generator);
    generator.offerInterior(defaults);
    expect(generator.state.settings.interior).toEqual(defaults);
  });

  it("asks for an interior with the upload and sends none without one", async () => {
    const send = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", send);
    await jobApi.create([new File([new Uint8Array(1)], "a.png", { type: "image/png" })],
      { ...DEFAULT_SETTINGS, interior: defaults });
    const sent = new URL(send.mock.calls[0][0], "http://localhost").searchParams.get("einstellungen");
    expect(JSON.parse(sent!).interior).toEqual(defaults);
    await jobApi.build("j", DEFAULT_SETTINGS);
    expect(JSON.parse(send.mock.calls[1][1].body as string)).not.toHaveProperty("interior");
    await jobApi.build("j", { ...DEFAULT_SETTINGS, interior: defaults });
    expect(JSON.parse(send.mock.calls[2][1].body as string).interior).toEqual(defaults);
  });
});

describe("after a reload", () => {
  const ship = (interior: InteriorChoices["defaults"] | null) =>
    ({ name: "s", size: [1, 2, 3], blocks: [], iou: 1, notes: [], symmetric: true, interior });
  const saved = (settings: object, built = true) => JSON.stringify(
    { job: "j", fileName: "a.png", images: 1, exportName: "a", startedAt: 0, settings, built });

  async function restore(value: string, loaded: ReturnType<typeof ship>, offerFirst: boolean) {
    vi.useFakeTimers();
    const api = {
      status: vi.fn(async () => ({ state: "done" as const, step: "Fertig", message: null })),
      ship: vi.fn(async () => loaded), build: vi.fn(async () => loaded),
    } as unknown as GeneratorApi;
    const generator = new Generator(api, { load: () => value, save: () => {} });
    generator.restore();
    if (offerFirst) generator.offerInterior(defaults);
    await vi.advanceTimersByTimeAsync(0);
    if (!offerFirst) generator.offerInterior(defaults);
    await vi.advanceTimersByTimeAsync(400);
    return { api, generator };
  }

  it.each([true, false])("offers the interior if the server forgot the job (%s)", async (first) => {
    vi.useFakeTimers();
    const api = { status: vi.fn(async () => { throw new ApiError("weg", 404); }) } as unknown as GeneratorApi;
    const generator = new Generator(api, { load: () => saved({}), save: () => {} });
    generator.restore();
    if (first) generator.offerInterior(defaults);
    await vi.advanceTimersByTimeAsync(0);
    if (!first) generator.offerInterior(defaults);
    expect(generator.state.settings.interior).toEqual(defaults);
  });

  it.each([true, false])("shows the switch of a ship without an interior as off (%s)", async (first) => {
    const { generator } = await restore(saved({}), ship(null), first);
    expect(generator.state.settings.interior?.enabled).toBe(false);
  });

  it.each([true, false])("shows the interior the ship was built with (%s)", async (first) => {
    const miner = { ...defaults, ship_class: "miner" };
    const { generator } = await restore(saved({}), ship(miner), first);
    expect(generator.state.settings.interior).toEqual(miner);
  });

  it("builds pending settings, not those of the old ship", async () => {
    const miner = { ...defaults, ship_class: "miner" };
    const { api } = await restore(saved({ interior: miner }, false), ship(defaults), true);
    expect(vi.mocked(api.build).mock.calls[0][1].interior).toEqual(miner);
  });

  it("keeps the interior in a change before the choices are there", async () => {
    vi.useFakeTimers();
    const loaded = ship(defaults);
    const api = {
      status: vi.fn(async () => ({ state: "done" as const, step: "Fertig", message: null })),
      ship: vi.fn(async () => loaded), build: vi.fn(async () => loaded),
    } as unknown as GeneratorApi;
    const generator = new Generator(api, { load: () => saved({}), save: () => {} });
    generator.restore();
    await vi.advanceTimersByTimeAsync(0);
    generator.change({ length: 40 });
    await vi.advanceTimersByTimeAsync(400);
    expect(vi.mocked(api.build).mock.calls[0][1].interior).toEqual(defaults);
  });
});

describe("choices", () => {
  it("are asked again after a failure, and only until they are there", async () => {
    const fetch = vi.fn<() => Promise<InteriorChoices>>()
      .mockRejectedValueOnce(new Error("weg")).mockResolvedValue(choices);
    const offered = vi.fn();
    const load = choicesLoader(fetch, offered);
    await load();
    expect(offered).not.toHaveBeenCalled();
    await Promise.all([load(), load()]);
    await load();
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(offered).toHaveBeenCalledExactlyOnceWith(choices);
  });
});

describe("waiting", () => {
  const off = { ...defaults, enabled: false };
  const built = (interior: typeof defaults | null | undefined) =>
    ({ name: "s", size: [], blocks: [], iou: 1, notes: [], symmetric: true, interior });

  it("says which hull is being built after the switch", () => {
    expect(buildingText(built(null), defaults)).toBe("Die Hülle wird für das Innenleben neu gebaut …");
    expect(buildingText(built(off), defaults)).toBe("Die Hülle wird für das Innenleben neu gebaut …");
    expect(buildingText(built(defaults), off)).toBe("Die Hülle ohne Innenleben wird gebaut …");
    expect(buildingText(built(defaults), defaults)).toBe("Wird neu gebaut …");
    expect(buildingText(built(undefined), undefined)).toBe("Wird neu gebaut …");
  });
});

describe("notes", () => {
  it("puts what was left out or replaced first and folds the general remarks", () => {
    const found = groupNotes([
      "Wegen der Blockzahl ist das Innenleben gröber aufgeteilt.",
      "Schildgenerator: in Titan nicht baubar, weggelassen.",
      "Computerkern: in Titan nicht baubar, weggelassen.",
      "Trägheitsdämpfer: in Titan nicht baubar, verwendet wird Eisen.",
      "Hyperraumkern: in Titan nicht baubar, weggelassen.",
      "Der Energieverbrauch beim Boosten ist unbekannt.",
      "Nicht genug Quartiere für die nötige Crew.",
      "Geschätzt – Leuchtblöcke sind wie Hülle gerechnet.",
    ]);
    expect(found.main).toEqual([
      "In Titan nicht baubar und weggelassen: Schildgenerator, Computerkern, Hyperraumkern",
      "Trägheitsdämpfer: in Titan nicht baubar, verwendet wird Eisen.",
      "Nicht genug Quartiere für die nötige Crew.",
    ]);
    expect(found.more).toEqual([
      "Wegen der Blockzahl ist das Innenleben gröber aufgeteilt.",
      "Der Energieverbrauch beim Boosten ist unbekannt.",
      "Geschätzt – Leuchtblöcke sind wie Hülle gerechnet.",
    ]);
  });
});
