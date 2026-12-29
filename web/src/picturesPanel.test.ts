// The panel against a minimal stand-in for the page: no DOM library in this project.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PicturesState } from "./pictures";
import { PicturesPanel } from "./picturesPanel";

class Node_ {
  children: (Node_ | string)[] = [];
  attributes: Record<string, string> = {};
  listeners: Record<string, () => void> = {};
  hidden = false;
  disabled = false;
  value = "";
  src = "";
  alt?: string;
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
  vi.stubGlobal("document", { getElementById: at, createElement: (tag: string) => new Node_(tag) });
});
afterEach(() => vi.unstubAllGlobals());

const idle: PicturesState = {
  offered: true, prompt: "", phase: "idle", step: "", startedAt: 0, images: [], cancelling: false,
  connectionLost: false,
};
const url = (run: string, n: number) => `/${run}/${n}`;
const handlers = () => ({
  describe: vi.fn(), choose: vi.fn(), make: vi.fn(), cancel: vi.fn(), reconnect: vi.fn(), pick: vi.fn(),
});
const buttons = () => (at("candidates").children as Node_[]).map((li) => li.children[0] as Node_);

function panel() {
  const on = handlers();
  const made = new PicturesPanel(on, url);
  return { on, draw: (patch: Partial<PicturesState>, files: File[] = [], busy = false, shipClass?: string) =>
    made.draw({ ...idle, ...patch }, files, busy, shipClass) };
}

describe("pictures panel", () => {
  it("shows and changes the class of the ship", () => {
    const { on, draw } = panel();
    draw({});
    expect(at("picture-class-row").hidden).toBe(true);
    draw({}, [], false, "miner");
    expect([at("picture-class-row").hidden, at("picture-class").value]).toEqual([false, "miner"]);
    at("picture-class").value = "fighter";
    at("picture-class").listeners.change();
    expect(on.choose).toHaveBeenCalledWith("fighter");
    draw({ phase: "running" }, [], false, "fighter");
    expect(at("picture-class").disabled).toBe(true);
  });

  it("is away without the API", () => {
    panel().draw({ offered: false });
    expect(at("pictures").hidden).toBe(true);
  });

  it("shows only the reason if it is not set up", () => {
    panel().draw({ reason: "Es fehlt <b>etwas</b>." });
    expect(at("pictures").hidden).toBe(false);
    expect(at("pictures-form").hidden).toBe(true);
    expect(at("pictures-reason").textContent).toContain("Es fehlt <b>etwas</b>.");
  });

  it("locks the button for an empty text and while a ship is made", () => {
    const { draw } = panel();
    draw({});
    expect(at("make-pictures").disabled).toBe(true);
    draw({ prompt: "Frachter" });
    expect(at("make-pictures").disabled).toBe(false);
    draw({ prompt: "Frachter" }, [], true);
    expect(at("make-pictures").disabled).toBe(true);
  });

  it("shows progress only while pictures are made", () => {
    const { draw } = panel();
    draw({ phase: "running", step: "Bild 2 von 4 erzeugen", run: "a", images: [1] });
    expect(at("pictures-progress").hidden).toBe(false);
    expect(at("pictures-step").textContent).toBe("Bild 2 von 4 erzeugen …");
    draw({ phase: "done" });
    expect(at("pictures-progress").hidden).toBe(true);
    expect(at("pictures-step").textContent).toBe("");
  });

  it("adds a button per picture and keeps those that are there", () => {
    const { draw, on } = panel();
    draw({ phase: "running", run: "a", images: [1] });
    const first = buttons()[0];
    draw({ phase: "done", run: "a", images: [1, 2] });
    expect(buttons()).toHaveLength(2);
    expect(buttons()[0]).toBe(first);
    expect(buttons()[1].textContent).toBe("Bild 2 von 4 übernehmen");
    expect((buttons()[1].children[0] as Node_).src).toBe("/a/2");
    buttons()[1].listeners.click();
    expect(on.pick).toHaveBeenCalledWith(2);
    draw({ phase: "running", run: "b", images: [] });
    expect(buttons()).toHaveLength(0);
  });

  it("marks the chosen one as long as it is picked", () => {
    const { draw } = panel();
    const file = new File(["x"], "a.png");
    const state: Partial<PicturesState> = { phase: "done", run: "a", images: [1, 2], chosen: { n: 2, file } };
    draw(state, [file]);
    expect(buttons().map((b) => b.attributes["aria-pressed"])).toEqual(["false", "true"]);
    expect(at("pictures-hint").textContent).toContain("Bild 2 übernommen");
    draw(state, []);
    expect(buttons().map((b) => b.attributes["aria-pressed"])).toEqual(["false", "false"]);
    expect(at("pictures-hint").textContent).toContain("anklicken");
  });
});
