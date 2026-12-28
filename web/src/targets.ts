// The target values and their results. No DOM here; targetsPanel.ts draws them.
import type { Check, InteriorSettings, TargetSettings } from "./api";

export type TargetName = keyof TargetSettings;

export const TARGET_LABELS: Record<TargetName, string> = {
  max_credits: "Höchstkosten (Credits)",
  max_material: "Höchstmenge Material",
  min_slots: "Slots mindestens",
  min_fighters: "Kleine Jäger mindestens",
  min_torpedoes: "Torpedo-Lagerplatz mindestens",
  min_speed: "Tempo mindestens (m/s)",
  min_agility: "Wendigkeit mindestens",
};
export const WHOLE: ReadonlySet<TargetName> = new Set(["min_slots", "min_fighters"]);

/** A number field: undefined if empty (egal), null if it cannot be a target. */
export function parseTarget(text: string, whole: boolean): number | undefined | null {
  if (!text.trim()) return undefined;
  const value = Number(text);
  return value >= 0 && value < Infinity && (!whole || Number.isInteger(value)) ? value : null;
}

/** The targets with one set or cleared; undefined if none is left. */
export function setTarget(
  targets: TargetSettings | undefined, name: TargetName, value: number | string | undefined,
): TargetSettings | undefined {
  const next: Record<string, number | string | undefined> = { ...targets, [name]: value };
  if (value === undefined) delete next[name];
  return Object.keys(next).length ? (next as TargetSettings) : undefined;
}

const format = (digits: number) => new Intl.NumberFormat("de-DE", { maximumFractionDigits: digits });
const AGILITY: Record<string, string> = { low: "träge", medium: "mittel", high: "wendig" };

export function checkRows(checks: Check[]): { met: boolean; mark: string; text: string }[] {
  return checks.map(({ name, wanted, reached, met, reason }) => {
    const target = (name === "credits" || name === "material" ? `max_${name}` : `min_${name}`) as TargetName;
    const agility = name === "agility";
    const number = (value: number) => format(agility || value < 10 ? 2 : 0).format(value);
    const text = `${met ? "Erfüllt" : "Verfehlt"} – ${TARGET_LABELS[target]}: gewünscht `
      + `${typeof wanted === "string" ? AGILITY[wanted] : number(wanted)}, erreicht `
      + `${number(reached)}${agility ? " rad/s" : ""}${reason ? `. ${reason}` : ""}`;
    return { met, mark: met ? "✓" : "✗", text };
  });
}

export function lengthText(length: { chosen: number; built: number } | null | undefined): string {
  if (!length) return "";
  const number = format(1);
  return number.format(length.chosen) === number.format(length.built)
    ? `Die Länge bleibt ${number.format(length.chosen)}.`
    : `Länge durch die Zielvorgaben: gewählt ${number.format(length.chosen)}, `
      + `gebaut ${number.format(length.built)}.`;
}

/** Asks what cannot be met, once per input; an answer for an earlier input is dropped. */
export function impossibleLoader(
  fetch: (interior: InteriorSettings, targets: TargetSettings) => Promise<Record<string, string>>,
  show: (found: Record<string, string>) => void,
): (interior: InteriorSettings | undefined, targets: TargetSettings | undefined) => void {
  let asked = "";
  return (interior, targets) => {
    const key = interior && targets ? JSON.stringify([interior, targets]) : "";
    if (key === asked) return;
    asked = key;
    if (!key) return show({});
    fetch(interior!, targets!).then(
      (found) => { if (key === asked) show(found); },
      // only a hint: the build says it anyway
      () => { if (key === asked) asked = ""; },
    );
  };
}
