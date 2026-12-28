// Draws the section "Zielvorgaben"; its fields are in index.html.
import type { InteriorChoices, TargetSettings } from "./api";
import { parseTarget, setTarget, TARGET_LABELS, WHOLE, type TargetName } from "./targets";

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
    element("targets-clear").addEventListener("click", () => {
      for (const name of names) {
        field(name).value = "";
        write(`error-${name}`, "");
      }
      this.change(undefined);
    });
  }

  private read(name: TargetName): void {
    const input = field(name);
    const value = name === "min_agility"
      ? input.value || undefined
      // the browser hands over nothing for what it cannot read
      : input.validity.badInput ? null : parseTarget(input.value, WHOLE.has(name));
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
    element("targets-box").hidden = !this.offered;
    const set = this.offered ? Object.keys(targets ?? {}).length : 0;
    write("length-note", set && enabled ? "Die Zielvorgaben können die Länge ändern." : "");
    if (!this.offered) return;
    write("targets-count", set ? `${set} gesetzt` : "");
    element<HTMLFieldSetElement>("targets").disabled = !usable || !enabled;
    element("targets-off").hidden = enabled;
    for (const name of names) {
      const input = field(name);
      // not while typing
      if (document.activeElement === input) continue;
      const value = String(targets?.[name] ?? "");
      if (input.value !== value) input.value = value;
    }
  }

  /** What cannot be met, each at its field. */
  showImpossible(found: Record<string, string>): void {
    for (const name of names) write(`impossible-${name}`, found[name] ?? "");
  }
}
