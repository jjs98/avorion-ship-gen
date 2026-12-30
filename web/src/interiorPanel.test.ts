// The panel against a minimal stand-in for the page: no DOM library in this project.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { InteriorChoices, InteriorSettings } from "./api";
import { InteriorPanel } from "./interiorPanel";

class Node_ {
  children: (Node_ | string)[] = [];
  attributes: Record<string, string> = {};
  listeners: Record<string, () => void> = {};
  id = "";
  hidden = false;
  disabled = false;
  checked = false;
  value = "";
  private text = "";
  constructor(readonly tag = "div") {}
  get textContent(): string {
    return this.text + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(value: string) {
    this.children = [];
    this.text = value;
  }
  get options() { return this.children as Node_[]; }
  append(...nodes: (Node_ | string)[]) { this.children.push(...nodes); }
  replaceChildren(...nodes: (Node_ | string)[]) { this.children = nodes; this.text = ""; }
  setAttribute(name: string, value: string) { this.attributes[name] = value; }
  addEventListener(type: string, listener: () => void) { this.listeners[type] = listener; }
  find(test: (node: Node_) => boolean): Node_ | undefined {
    if (test(this)) return this;
    for (const child of this.children) {
      const found = typeof child === "string" ? undefined : child.find(test);
      if (found) return found;
    }
  }
}

let page: Map<string, Node_>;
const at = (id: string) => {
  if (!page.has(id)) page.set(id, new Node_());
  return page.get(id)!;
};

beforeEach(() => {
  page = new Map();
  vi.stubGlobal("document", { getElementById: at, createElement: (tag: string) => new Node_(tag) });
  vi.stubGlobal("Option", class extends Node_ {
    constructor(label: string, value: string) {
      super("option");
      this.textContent = label;
      this.value = value;
    }
  });
});
afterEach(() => vi.unstubAllGlobals());

const defaults: InteriorSettings = {
  enabled: true, ship_class: "warship", material: 1, armor: null, amounts: {}, select: {}, extras: [],
};
const part = (id: string, group: "always" | "optional" | "extra", built = [0, 1, 2, 3, 4, 5, 6]) =>
  ({ id, name: id, group, help: `Hilfe ${id}.`, built });
const choices: InteriorChoices = {
  materials: ["Eisen", "Titan", "Naonit", "Trinium", "Xanion", "Ogonit", "Avorion"],
  armor: [{ id: "none", label: "Keine" }, { id: "high", label: "Viel" }],
  armor_built: [0, 1, 1, 3, 3, 5, 5],
  classes: [{ id: "warship", label: "Kampfschiff", armor: "high", preset: [[], [], [], [], [], [], []] }],
  components: [
    part("Engine", "always"), part("InertiaDampener", "always", [0, 0, 0, 0, 0, 0, 6]),
    part("ShieldGenerator", "optional", [2, 2, 2, 3, 4, 4, 6]), part("Academy", "extra"),
  ],
  defaults,
};

const control = (list: string, id: string, tag: string) =>
  at(list).find((n) => n.tag === "li" && !!n.find((c) => c.id === `hint-${id}`))!
    .find((n) => n.tag === tag)!;
const hint = (list: string, id: string) => at(list).find((n) => n.id === `hint-${id}`)!.textContent;

function shown(settings: InteriorSettings, usable = true) {
  const changed = vi.fn<(settings: InteriorSettings) => void>();
  const panel = new InteriorPanel(changed);
  panel.offer(choices);
  panel.draw(settings, usable);
  return { panel, changed };
}

describe("panel", () => {
  it("writes the help of every part and names it on its control", () => {
    shown(defaults);
    for (const [list, id, tag] of [
      ["parts-always", "Engine", "select"], ["parts-optional", "ShieldGenerator", "input"],
      ["parts-extra", "Academy", "input"],
    ]) {
      const help = at(list).find((n) => n.id === `help-${id}`)!;
      expect(help.textContent).toBe(`Hilfe ${id}.`);
      expect(control(list, id, tag).attributes["aria-describedby"]).toContain(`help-${id}`);
    }
  });

  it("says which material is used", () => {
    shown(defaults);
    expect(hint("parts-always", "InertiaDampener")).toBe("wird in Eisen gebaut");
    expect(hint("parts-always", "Engine")).toBe("");
    // needed only if it is chosen, but a higher material is worth knowing before
    expect(hint("parts-optional", "ShieldGenerator")).toBe("braucht Naonit (muss freigeschaltet sein)");
  });

  it("takes how big the ship is meant to be", () => {
    const { panel, changed } = shown({ ...defaults, giant: true });
    expect(at("giant").value).toBe("yes");
    for (const [value, giant] of [["", null], ["no", false], ["yes", true]] as const) {
      at("giant").value = value;
      at("giant").listeners.change();
      expect(changed).toHaveBeenLastCalledWith({ ...defaults, giant });
    }
    panel.draw({ ...defaults, giant: null }, true);
    expect(at("giant").value).toBe("");
  });

  it("goes back to the class on the button", () => {
    const changed = shown({
      ...defaults, armor: "none", amounts: { Engine: "more" }, select: { ShieldGenerator: true },
      extras: ["Academy"], material: 4,
    }).changed;
    at("class-defaults").listeners.click();
    expect(changed).toHaveBeenCalledWith({ ...defaults, material: 4 });
  });

  it("shows the amount only for what goes in", () => {
    const { panel } = shown(defaults);
    expect(control("parts-extra", "Academy", "select").hidden).toBe(true);
    panel.draw({ ...defaults, extras: ["Academy"] }, true);
    expect(control("parts-extra", "Academy", "select").hidden).toBe(false);
  });

  it.each([
    [true, true, false, false], [false, true, false, true], [true, false, true, true],
  ])("disables: enabled %s, usable %s", (enabled, usable, noSwitch, noFields) => {
    shown({ ...defaults, enabled }, usable);
    expect(at("interior-on").disabled).toBe(noSwitch);
    expect(at("interior-settings").disabled).toBe(noFields);
    expect(at("interior-state").textContent).toBe(enabled ? "an" : "aus");
  });

  it("stays away without an interior, and the old remark stays", () => {
    const panel = new InteriorPanel(() => {});
    panel.draw(undefined, true);
    expect(at("interior-box").hidden).toBe(true);
    expect(at("hull-only").hidden).toBe(false);
    panel.draw(defaults, true); // the choices are still on their way
    expect(at("interior-box").hidden).toBe(true);
    expect(at("hull-only").hidden).toBe(true);
  });

  it("folds the general remarks away", () => {
    const panel = new InteriorPanel(() => {});
    const ship = { name: "s", size: [], blocks: [], iou: 1, notes: [], symmetric: true };
    panel.showValues({ ...ship, interior_notes: ["Akademie: kein Platz im Schiff."] });
    expect(at("values-box").hidden).toBe(false);
    expect(at("interior-notes").textContent).toBe("Akademie: kein Platz im Schiff.");
    expect(at("more-notes").hidden).toBe(true);
    panel.showValues({ ...ship, interior_notes: ["Der Energieverbrauch beim Boosten ist unbekannt."] });
    expect(at("more-notes").hidden).toBe(false);
    expect(at("more-notes-list").textContent).toContain("Boosten");
  });
});
