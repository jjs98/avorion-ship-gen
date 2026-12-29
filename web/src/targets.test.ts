import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { jobApi, type InteriorChoices, type TargetSettings } from "./api";
import { DEFAULT_SETTINGS } from "./generate";
import { checkRows, impossibleLoader, lengthText, parseTarget, setTarget } from "./targets";
import { TargetsPanel } from "./targetsPanel";
import html from "../index.html?raw";

class Node_ {
  children: (Node_ | string)[] = [];
  attributes: Record<string, string> = {};
  listeners: Record<string, () => void> = {};
  id = "";
  hidden = false;
  disabled = false;
  value = "";
  validity = { badInput: false };
  private text = "";
  constructor(readonly tag = "div") {}
  get textContent(): string {
    return this.text + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(value: string) {
    this.children = [];
    this.text = value;
  }
  append(...nodes: (Node_ | string)[]) { this.children.push(...nodes); }
  replaceChildren(...nodes: (Node_ | string)[]) { this.children = nodes; this.text = ""; }
  setAttribute(name: string, value: string) { this.attributes[name] = value; }
  addEventListener(type: string, listener: () => void) { this.listeners[type] = listener; }
}

let page: Map<string, Node_>;
const at = (id: string) => {
  if (!page.has(id)) page.set(id, new Node_());
  return page.get(id)!;
};

beforeEach(() => {
  page = new Map();
  vi.stubGlobal("document", {
    getElementById: at, createElement: (tag: string) => new Node_(tag), activeElement: null,
  });
  vi.stubGlobal("Option", class extends Node_ {
    constructor(label: string, value: string) {
      super("option");
      this.textContent = label;
      this.value = value;
    }
  });
});
afterEach(() => vi.unstubAllGlobals());

const agility = [{ id: "low", label: "träge" }, { id: "high", label: "wendig" }];
const choices = { agility } as unknown as InteriorChoices;

describe("values", () => {
  it("reads a number, nothing or nonsense", () => {
    expect(parseTarget("", false)).toBeUndefined();
    expect(parseTarget("450", false)).toBe(450);
    expect(parseTarget("2.5", false)).toBe(2.5);
    expect(parseTarget("2.5", true)).toBeNull();
    expect(parseTarget("-1", false)).toBeNull();
    expect(parseTarget("x", false)).toBeNull();
  });

  it("reads German numbers, dot groups of three digits are thousands", () => {
    expect(parseTarget("40.000", false)).toBe(40000);
    expect(parseTarget("1.234.567", true)).toBe(1234567);
    expect(parseTarget("1.000,5", false)).toBe(1000.5);
    expect(parseTarget("40,5", false)).toBe(40.5);
    expect(parseTarget("2.5", false)).toBe(2.5);
    expect(parseTarget("1.00.000", false)).toBeNull();
  });

  // a number field hands over "1.234567" for a typed "1.234.567"
  it("types into text fields, which hand over what was typed", () => {
    const fields = [...html.matchAll(/<input [^>]*id="target-[^>]*>/g)].map((m) => m[0]);
    expect(fields).toHaveLength(13);
    for (const field of fields) expect(field).toMatch(/type="text" .*inputmode="(decimal|numeric)"/);
  });

  it("keeps only the set targets", () => {
    expect(setTarget(undefined, "min_slots", 4)).toEqual({ min_slots: 4 });
    expect(setTarget({ min_slots: 4, min_speed: 1 }, "min_slots", undefined)).toEqual({ min_speed: 1 });
    expect(setTarget({ min_speed: 1 }, "min_speed", undefined)).toBeUndefined();
  });

  it("sends targets only when there are some", async () => {
    const send = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", send);
    await jobApi.build("j", DEFAULT_SETTINGS);
    await jobApi.build("j", { ...DEFAULT_SETTINGS, targets: {} });
    await jobApi.build("j", { ...DEFAULT_SETTINGS, targets: { min_speed: 450 } });
    const bodies = send.mock.calls.map((c) => JSON.parse(c[1].body as string));
    expect(bodies[0]).not.toHaveProperty("targets");
    expect(bodies[1]).not.toHaveProperty("targets");
    expect(bodies[2].targets).toEqual({ min_speed: 450 });
  });
});

describe("results", () => {
  it("says for each target whether it is met, without relying on colour", () => {
    const rows = checkRows([
      { name: "speed", wanted: 450, reached: 453.4, met: true, reason: null },
      { name: "slots", wanted: 10, reached: 5, met: false, reason: "Mehr geht nicht." },
      { name: "agility", wanted: "high", reached: 0.412, met: false, reason: "Zu träge." },
    ]);
    expect(rows).toEqual([
      { met: true, mark: "✓", text: "Erfüllt – Tempo mindestens (m/s): gewünscht 450, erreicht 453" },
      { met: false, mark: "✗", text: "Verfehlt – Slots mindestens: gewünscht 10, erreicht 5. Mehr geht nicht." },
      { met: false, mark: "✗", text: "Verfehlt – Wendigkeit mindestens: gewünscht wendig, erreicht 0,41 rad/s. Zu träge." },
    ]);
  });

  it("treats a resource as a limit", () => {
    expect(checkRows([{ name: "titanium", wanted: 9000, reached: 8900.2, met: true, reason: null }])[0].text)
      .toBe("Erfüllt – Höchstmenge Titan: gewünscht 9.000, erreicht 8.901");
  });

  it("never lets a miss look met", () => {
    const text = (name: string, wanted: number, reached: number, met = false) =>
      checkRows([{ name, wanted, reached, met, reason: null } as never])[0].text.split(": ")[1];
    expect(text("speed", 600, 599.67)).toBe("gewünscht 600, erreicht 599");
    expect(text("credits", 40000, 40000.2)).toBe("gewünscht 40.000, erreicht 40.001");
    expect(text("speed", 599.9, 599.67)).toBe("gewünscht 599,9, erreicht 599");
    expect(text("torpedoes", 50.5, 50.4999)).toBe("gewünscht 50,5, erreicht 50");
    expect(text("material", 25000.4, 25000.2, true)).toBe("gewünscht 25.000,4, erreicht 25.000,2");
    expect(text("speed", 450, 453.6, true)).toBe("gewünscht 450, erreicht 453");
  });

  it("names the old and the new length only if it changed", () => {
    expect(lengthText({ chosen: 30, built: 41.37 })).toBe("Länge durch die Zielvorgaben: gewählt 30, gebaut 41,4.");
    expect(lengthText({ chosen: 30, built: 30.001 })).toBe("Die Länge bleibt 30.");
    expect(lengthText(null)).toBe("");
  });
});

describe("impossible wishes", () => {
  it("are asked once per input and never shown late", async () => {
    let finish: (found: Record<string, string>) => void = () => {};
    const fetch = vi.fn()
      .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }))
      .mockResolvedValue({ min_slots: "neu" });
    const shown = vi.fn();
    const load = impossibleLoader(fetch, shown);
    const interior = { enabled: true, material: 1 } as never;
    load(interior, { min_slots: 9 });
    load(interior, { min_slots: 9 });
    load(interior, { min_slots: 10 });
    await Promise.resolve();
    finish({ min_slots: "alt" });
    await new Promise((resolve) => setTimeout(resolve));
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(shown.mock.calls.at(-1)).toEqual([{ min_slots: "neu" }]);
    expect(shown).not.toHaveBeenCalledWith({ min_slots: "alt" });
    load(interior, undefined);
    expect(shown).toHaveBeenLastCalledWith({});
  });
});

describe("impossible wishes without an answer", () => {
  it("clears the old hints", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce({ min_slots: "alt" })
      .mockRejectedValue(new Error("500"));
    const shown = vi.fn();
    const load = impossibleLoader(fetch, shown);
    const interior = { enabled: true, material: 1 } as never;
    load(interior, { min_slots: 9 });
    await new Promise((resolve) => setTimeout(resolve));
    load(interior, { min_slots: 10 });
    await new Promise((resolve) => setTimeout(resolve));
    expect(shown).toHaveBeenLastCalledWith({});
    load(interior, { min_slots: 10 });
    expect(fetch).toHaveBeenCalledTimes(3); // asked again
  });
});

describe("panel", () => {
  function shown(targets: TargetSettings | undefined, enabled = true, usable = true) {
    const changed = vi.fn<(targets: TargetSettings | undefined) => void>();
    const panel = new TargetsPanel(changed);
    panel.offer(choices);
    panel.draw(targets, enabled, usable);
    return { panel, changed };
  }

  it("is away with a server that knows no targets", () => {
    const panel = new TargetsPanel(() => {});
    panel.draw(undefined, true, true);
    expect(at("targets-box").hidden).toBe(true);
    panel.offer({} as InteriorChoices);
    panel.draw(undefined, true, true);
    expect(at("targets-box").hidden).toBe(true);
  });

  it("shows what is set, empty means egal", () => {
    shown({ min_speed: 450, min_agility: "low" });
    expect(at("targets-box").hidden).toBe(false);
    expect(at("target-min_speed").value).toBe("450");
    expect(at("target-min_slots").value).toBe("");
    expect(at("target-min_agility").value).toBe("low");
    expect(at("target-min_agility").textContent).toBe("egalträgewendig");
    expect(at("targets-count").textContent).toBe("2 gesetzt");
  });

  it("is greyed out without an interior and says why", () => {
    shown({ min_speed: 450 }, false);
    expect(at("targets").disabled).toBe(true);
    expect(at("targets-off").hidden).toBe(false);
    expect(at("length-note").textContent).toBe("");
  });

  it("warns at the length field as soon as a target is set", () => {
    const { panel } = shown(undefined);
    expect(at("length-note").textContent).toBe("");
    panel.draw({ min_speed: 1 }, true, true);
    expect(at("length-note").textContent).toBe("Höchstkosten und Zielvorgaben können die Länge ändern.");
  });

  it("changes a target, rejects nonsense and clears them all", () => {
    const { changed } = shown({ min_speed: 450 });
    at("target-min_slots").value = "6";
    at("target-min_slots").listeners.input();
    expect(changed).toHaveBeenLastCalledWith({ min_speed: 450, min_slots: 6 });
    changed.mockClear();
    at("target-min_slots").value = "-2";
    at("target-min_slots").listeners.input();
    expect(changed).not.toHaveBeenCalled();
    expect(at("error-min_slots").textContent).toBe("Bitte eine ganze Zahl ab 0 angeben, oder leer lassen.");
    at("targets-clear").listeners.click();
    expect(changed).toHaveBeenLastCalledWith(undefined);
  });

  it("keeps costs and other targets apart", () => {
    const { changed } = shown({ min_speed: 450, max_titanium: 9000, max_credits: 5 });
    expect(at("costs-count").textContent).toBe("2 gesetzt");
    expect(at("targets-count").textContent).toBe("1 gesetzt");
    at("costs-clear").listeners.click();
    expect(changed).toHaveBeenLastCalledWith({ min_speed: 450 });
    at("targets-clear").listeners.click();
    expect(changed).toHaveBeenLastCalledWith({ max_titanium: 9000, max_credits: 5 });
  });

  it("shows a fraction with a comma and reads it back", () => {
    const { changed } = shown({ min_torpedoes: 1.125 });
    expect(at("target-min_torpedoes").value).toBe("1,125");
    at("target-min_torpedoes").listeners.input();
    expect(changed).toHaveBeenLastCalledWith({ min_torpedoes: 1.125 });
  });

  it("writes an impossible wish at its field", () => {
    const { panel } = shown({ min_slots: 40 });
    panel.showImpossible({ min_slots: "Höchstens 5." });
    expect(at("impossible-min_slots").textContent).toBe("Höchstens 5.");
    panel.showImpossible({});
    expect(at("impossible-min_slots").textContent).toBe("");
  });
});
