// The target values and their results. No DOM here; targetsPanel.ts draws them.
import type { Check, InteriorSettings, TargetSettings } from "./api";

export type TargetName = keyof TargetSettings;

export const TARGET_LABELS: Record<TargetName, string> = {
  max_credits: "Höchstkosten (Credits)",
  max_material: "Höchstmenge Material (gesamt)",
  max_iron: "Höchstmenge Eisen",
  max_titanium: "Höchstmenge Titan",
  max_naonite: "Höchstmenge Naonit",
  max_trinium: "Höchstmenge Trinium",
  max_xanion: "Höchstmenge Xanion",
  max_ogonite: "Höchstmenge Ogonit",
  max_avorion: "Höchstmenge Avorion",
  min_slots: "Slots mindestens",
  min_fighters: "Kleine Jäger mindestens",
  min_torpedoes: "Torpedo-Lagerplatz mindestens",
  min_speed: "Tempo mindestens (m/s)",
  min_agility: "Wendigkeit mindestens",
};
/** What the ship may cost; the others are "Zielvorgaben". */
export const isLimit = (name: string) => name.startsWith("max_");
export const WHOLE: ReadonlySet<TargetName> = new Set(["min_slots", "min_fighters"]);

/** A number field: undefined if empty (egal), null if it cannot be a target. */
export function parseTarget(text: string, whole: boolean): number | undefined | null {
  let number = text.trim();
  if (!number) return undefined;
  // German: dot groups of three digits are thousands, as in the command line
  if (/^\d{1,3}(\.\d{3})+(,\d*)?$/.test(number)) number = number.replaceAll(".", "");
  const value = Number(number.replace(",", "."));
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

/** Against the user: a minimum is rounded down, a limit up; never may a miss look met. */
function compared(wanted: number, reached: number, met: boolean, minimum: boolean): string[] {
  for (let digits = wanted < 10 ? 2 : 0; ; digits++) {
    const step = 10 ** digits;
    // 15 digits: without the noise of the binary fraction
    const scaled = Number((reached * step).toPrecision(15));
    const shown = (minimum ? Math.floor(scaled) : Math.ceil(scaled)) / step;
    const places = Math.max(digits, 2);
    const asked = Math.round(wanted * 10 ** places) / 10 ** places;
    if ((minimum ? shown >= asked : shown <= asked) === met || digits >= 9) {
      return [format(places).format(wanted), format(digits).format(shown)];
    }
  }
}

export function checkRows(checks: Check[]): { met: boolean; mark: string; text: string }[] {
  return checks.map(({ name, wanted, reached, met, reason }) => {
    const minimum = !(`max_${name}` in TARGET_LABELS);
    const target = `${minimum ? "min" : "max"}_${name}` as TargetName;
    // agility is wished in words, only the reached value is a number
    const [asked, got] = typeof wanted === "string"
      ? [AGILITY[wanted], format(2).format(Math.floor(reached * 100) / 100)]
      : compared(wanted, reached, met, minimum);
    const text = `${met ? "Erfüllt" : "Verfehlt"} – ${TARGET_LABELS[target]}: gewünscht ${asked}, `
      + `erreicht ${got}${name === "agility" ? " rad/s" : ""}${reason ? `. ${reason}` : ""}`;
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
      () => {
        if (key !== asked) return;
        asked = "";
        show({});
      },
    );
  };
}
