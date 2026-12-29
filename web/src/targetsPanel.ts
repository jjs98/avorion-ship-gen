// Draws the sections "Höchstkosten" and "Zielvorgaben"; their fields are in index.html.
import type { InteriorChoices, TargetSettings } from "./api";
import { isLimit, parseTarget, setTarget, TARGET_LABELS, WHOLE, type TargetName } from "./targets";

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const names = Object.keys(TARGET_LABELS) as TargetName[];
const field = (name: TargetName) => element<HTMLInputElement>(`target-${name}`);

// writes only on a change, so that live regions do not repeat themselves
function write(id: string, text: string): void {
  if (element(id).textContent !== text) element(id).textContent = text;
}

export class TargetsPanel {
  private targets?: TargetSettings;
  private offered = false;

  constructor(private change: (targets: TargetSettings | undefined) => void) {
    for (const name of names) {
      field(name).addEventListener("input", () => this.read(name));
    }
    for (const [id, limits] of [["costs-clear", true], ["targets-clear", false]] as const) {
      element(id).addEventListener("click", () => {
        let left = this.targets;
        for (const name of names.filter((n) => isLimit(n) === limits)) {
          field(name).value = "";
          write(`error-${name}`, "");
          left = setTarget(left, name, undefined);
        }
        this.change(left);
      });
    }
  }

  private read(name: TargetName): void {
    const input = field(name);
    const value = name === "min_agility"
      ? input.value || undefined
      : parseTarget(input.value, WHOLE.has(name));
    write(`error-${name}`, value === null
      ? `Bitte eine ${WHOLE.has(name) ? "ganze Zahl" : "Zahl"} ab 0 angeben, oder leer lassen.` : "");
    if (value !== null) this.change(setTarget(this.targets, name, value));
  }

  /** A server from before the targets names no steps of agility: the section stays away. */
  offer(choices: InteriorChoices): void {
    if (this.offered || !choices.agility) return;
    this.offered = true;
    field("min_agility").replaceChildren(
      new Option("egal", ""), ...choices.agility.map((a) => new Option(a.label, a.id)));
  }

  draw(targets: TargetSettings | undefined, enabled: boolean, usable: boolean): void {
    this.targets = targets;
    element("targets-box").hidden = element("costs-box").hidden = !this.offered;
    const set = this.offered ? Object.keys(targets ?? {}).length : 0;
    write("length-note", set && enabled ? "Höchstkosten und Zielvorgaben können die Länge ändern." : "");
    if (!this.offered) return;
    for (const [id, limits] of [["costs", true], ["targets", false]] as const) {
      const own = Object.keys(targets ?? {}).filter((name) => isLimit(name) === limits).length;
      write(`${id}-count`, own ? `${own} gesetzt` : "");
      element<HTMLFieldSetElement>(id).disabled = !usable || !enabled;
      element(`${id}-off`).hidden = enabled;
    }
    for (const name of names) {
      const input = field(name);
      // not while typing
      if (document.activeElement === input) continue;
      // a decimal comma, so that "1,125" is not read back as thousands
      const value = String(targets?.[name] ?? "").replace(".", ",");
      if (input.value !== value) input.value = value;
    }
  }

  /** What cannot be met, each at its field. */
  showImpossible(found: Record<string, string>): void {
    for (const name of names) write(`impossible-${name}`, found[name] ?? "");
  }
}
