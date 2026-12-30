// Draws the section "Innenleben" and the table of values.
import type { GeneratedShip, InteriorChoices, InteriorComponent, InteriorSettings, Ship } from "./api";
import {
  AMOUNTS, armorLabel, groupNotes, isOn, materialHint, setAmount, setOn, costRows, turretLabel, valueRows,
  type Amount,
} from "./interior";
import { checkRows, lengthText } from "./targets";

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function make<K extends keyof HTMLElementTagNameMap>(
  tag: K, properties: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

// writes only on a change, so that live regions do not repeat themselves
function write(node: HTMLElement, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}

/** The controls of one component and how to bring them up to date. */
function row(
  part: InteriorComponent, choices: InteriorChoices, current: () => InteriorSettings,
  change: (patch: Partial<InteriorSettings>) => void,
): { item: HTMLLIElement; show: (settings: InteriorSettings) => void } {
  const help = make("p", { id: `help-${part.id}`, className: "note", textContent: part.help });
  const hint = make("p", { id: `hint-${part.id}`, className: "warn" });
  const amount = make("select", {}, ...AMOUNTS.map(([value, label]) => new Option(label, value)));
  amount.setAttribute("aria-label", `Menge ${part.name}`);
  amount.setAttribute("aria-describedby", `${help.id} ${hint.id}`);
  amount.addEventListener("change", () => change(setAmount(part.id, current(), amount.value as Amount)));
  const box = make("input", { type: "checkbox" });
  box.setAttribute("aria-describedby", `${help.id} ${hint.id}`);
  box.addEventListener("change", () => change(setOn(part, current(), box.checked)));
  const fixed = part.group === "always";
  const head = fixed
    ? make("span", { textContent: part.name })
    : make("label", {}, box, ` ${part.name}`);
  const item = make("li", {}, head, amount, help, hint);
  return {
    item,
    show(settings) {
      const on = isOn(part, settings, choices);
      box.checked = on;
      amount.hidden = !on;
      amount.value = settings.amounts[part.id] ?? "normal";
      // for an unchecked part only what it would need more
      const text = materialHint(part.built, settings.material, choices.materials);
      write(hint, on || part.built[settings.material] > settings.material ? text : "");
    },
  };
}

export class InteriorPanel {
  private settings?: InteriorSettings;
  private rows: ReturnType<typeof row>[] = [];
  private choices?: InteriorChoices;
  private shown?: Ship;

  constructor(private change: (settings: InteriorSettings) => void) {
    const on = (id: string, apply: (control: HTMLSelectElement & HTMLInputElement) => Partial<InteriorSettings>) => {
      const control = element<HTMLSelectElement & HTMLInputElement>(id);
      control.addEventListener("change", () => this.patch(apply(control)));
    };
    on("interior-on", (c) => ({ enabled: c.checked }));
    on("ship-class", (c) => ({ ship_class: c.value }));
    on("material", (c) => ({ material: Number(c.value) }));
    on("armor", (c) => ({ armor: c.value || null }));
    on("turret", (c) => ({ turret: c.value || null }));
    on("giant", (c) => ({ giant: c.value ? c.value === "yes" : null }));
    on("mounts", (c) => ({ mounts: c.checked }));
    element("class-defaults").addEventListener("click", () =>
      this.patch({ armor: null, amounts: {}, select: {}, extras: [], ...(this.choices?.turrets && { turret: null }) }));
  }

  private patch(patch: Partial<InteriorSettings>): void {
    if (this.settings) this.change({ ...this.settings, ...patch });
  }

  /** Fills the lists once the server has said what there is. */
  offer(choices: InteriorChoices): void {
    if (this.choices) return;
    this.choices = choices;
    element("ship-class").replaceChildren(...choices.classes.map((c) => new Option(c.label, c.id)));
    element("material").replaceChildren(...choices.materials.map((name, n) => new Option(name, String(n))));
    element("armor").replaceChildren(
      new Option("", ""), ...choices.armor.map((a) => new Option(a.label, a.id)));
    element("turret").replaceChildren(
      new Option("", ""), ...(choices.turrets ?? []).map((t) => new Option(t.label, t.id)));
    for (const group of ["always", "optional", "extra"]) {
      const made = choices.components.filter((c) => c.group === group)
        .map((part) => row(part, choices, () => this.settings!, (patch) => this.patch(patch)));
      element(`parts-${group}`).replaceChildren(...made.map((r) => r.item));
      this.rows.push(...made);
    }
  }

  draw(settings: InteriorSettings | undefined, usable: boolean): void {
    this.settings = settings;
    const choices = this.choices;
    element("interior-box").hidden = element("class-field").hidden = !choices || !settings;
    element("hull-only").hidden = !!choices || !!settings;
    if (!choices || !settings) return;
    element<HTMLInputElement>("interior-on").checked = settings.enabled;
    element<HTMLInputElement>("interior-on").disabled = !usable;
    write(element("interior-state"), settings.enabled ? "an" : "aus");
    element<HTMLFieldSetElement>("interior-settings").disabled = !usable || !settings.enabled;
    element<HTMLSelectElement>("ship-class").value = settings.ship_class;
    element<HTMLSelectElement>("ship-class").disabled = !usable || !settings.enabled;
    element<HTMLSelectElement>("material").value = String(settings.material);
    const armor = element<HTMLSelectElement>("armor");
    write(armor.options[0], armorLabel(choices, settings.ship_class));
    armor.value = settings.armor ?? "";
    const turret = element<HTMLSelectElement>("turret");
    turret.disabled = !choices.turrets;
    write(turret.options[0], turretLabel(choices, settings.ship_class));
    turret.value = settings.turret ?? "";
    const giant = element<HTMLSelectElement>("giant");
    giant.disabled = choices.defaults.giant === undefined;
    giant.value = settings.giant == null ? "" : settings.giant ? "yes" : "no";
    const mounts = element<HTMLInputElement>("mounts");
    mounts.disabled = choices.defaults.mounts === undefined;
    mounts.checked = settings.mounts ?? choices.defaults.mounts ?? false;
    const level = settings.armor ?? choices.classes.find((c) => c.id === settings.ship_class)?.armor;
    const hint = level === "none" ? "" : materialHint(choices.armor_built, settings.material, choices.materials);
    write(element("armor-hint"), hint && `Panzerung ${hint}`);
    for (const r of this.rows) r.show(settings);
  }

  /** The values and hints of the shown ship, on the right. */
  showValues(ship: (Ship & Partial<GeneratedShip>) | undefined): void {
    const notes = ship?.interior_notes ?? [];
    const checks = checkRows(ship?.checks ?? []);
    element("values-box").hidden = !ship?.values && !notes.length && !checks.length;
    if (ship === this.shown) return;
    this.shown = ship;
    element("checks").replaceChildren(...checks.map(({ met, mark, text }) => {
      const sign = make("span", { textContent: mark, className: "mark" });
      sign.setAttribute("aria-hidden", "true"); // the text says the same
      return make("li", { className: met ? "met" : "missed" }, sign, text);
    }));
    write(element("length-result"), checks.length ? lengthText(ship?.length) : "");
    const table = (id: string, rows: [string, string][]) => element(id).replaceChildren(...rows.flatMap(
      ([term, value]) => [make("dt", { textContent: term }), make("dd", { textContent: value })]));
    table("values", ship?.values ? valueRows(ship.values) : []);
    table("cost-values", ship?.values ? costRows(ship.values) : []);
    element("costs-title").hidden = !ship?.values;
    const estimates = (ship?.values?.estimated ?? []).map((text) => `Geschätzt – ${text}`);
    const { main, more } = groupNotes([...notes, ...estimates]);
    const list = (id: string, texts: string[]) =>
      element(id).replaceChildren(...texts.map((note) => make("li", { textContent: note })));
    list("interior-notes", main);
    list("more-notes-list", more);
    element("more-notes").hidden = !more.length;
  }
}
