// The interior settings and values. No DOM here; interiorPanel.ts draws them.
import type {
  GeneratedShip, InteriorChoices, InteriorComponent, InteriorSettings, InteriorValues,
} from "./api";

export type Amount = "less" | "normal" | "more";

export const AMOUNTS: [Amount, string][] = [["less", "Weniger"], ["normal", "Normal"], ["more", "Mehr"]];

/** Whether a selectable part or an extra goes in; what the user did not touch follows the class. */
export function isOn(part: InteriorComponent, settings: InteriorSettings, choices: InteriorChoices): boolean {
  if (part.group === "always") return true;
  if (part.group === "extra") return settings.extras.includes(part.id);
  const preset = choices.classes.find((c) => c.id === settings.ship_class)?.preset[settings.material];
  return settings.select[part.id] ?? preset?.includes(part.id) ?? false;
}

export function setOn(part: InteriorComponent, settings: InteriorSettings, on: boolean): Partial<InteriorSettings> {
  if (part.group !== "extra") return { select: { ...settings.select, [part.id]: on } };
  const others = settings.extras.filter((id) => id !== part.id);
  return { extras: on ? [...others, part.id] : others };
}

export function setAmount(id: string, settings: InteriorSettings, amount: Amount): Partial<InteriorSettings> {
  const amounts = { ...settings.amounts, [id]: amount };
  if (amount === "normal") delete amounts[id];
  return { amounts };
}

/** built: per wanted material the one that is used. */
export function materialHint(built: number[], material: number, materials: string[]): string {
  const used = built[material];
  if (used === material) return "";
  return used > material
    ? `braucht ${materials[used]} (muss freigeschaltet sein)`
    : `wird in ${materials[used]} gebaut`;
}

export function armorLabel(choices: InteriorChoices, shipClass: string): string {
  const level = choices.classes.find((c) => c.id === shipClass)?.armor;
  return `Nach Klasse (${choices.armor.find((a) => a.id === level)?.label ?? "?"})`;
}

export function turretLabel(choices: InteriorChoices, shipClass: string): string {
  const kind = choices.classes.find((c) => c.id === shipClass)?.turret;
  return `Nach Klasse (${choices.turrets?.find((t) => t.id === kind)?.label ?? "?"})`;
}

const format = (digits: number) => new Intl.NumberFormat("de-DE", { maximumFractionDigits: digits });
const whole = format(0);
const fine = format(2);
const power = (watts: number) =>
  watts >= 1e9 ? `${fine.format(watts / 1e9)} GW` : `${whole.format(watts / 1e6)} MW`;

/** The rows of the table of values. */
export function valueRows(v: InteriorValues): [string, string][] {
  // the model says so for ships larger than the measured ones
  const rough = v.estimated.some((text) => text.startsWith("Tempo und Drehen")) ? " (geschätzt)" : "";
  return [
    ["Tempo", `${whole.format(v.max_velocity)} m/s${rough}`],
    ["Beschleunigung", `${whole.format(v.acceleration)} m/s²${rough}`],
    ["Gieren", `${fine.format(v.yaw)} rad/s${rough}`],
    ["Nicken", `${fine.format(v.pitch)} rad/s${rough}`],
    ["Rollen", `${fine.format(v.roll)} rad/s${rough}`],
    ["Slots", whole.format(v.sockets)],
    ["Strom erzeugt", power(v.energy_yield)],
    ["Strom verbraucht", power(v.energy_use)],
    ["Crew nötig / Plätze", `${whole.format(v.crew_needed)} / ${whole.format(v.crew_places)}`],
    ["Schild", whole.format(v.shield)],
    ["Fracht", whole.format(v.cargo)],
    ["Torpedos", whole.format(v.torpedoes)],
    ["Hangarplätze", whole.format(v.hangar)],
    ...(v.academy_places ? [["Akademieplätze", whole.format(v.academy_places)] as [string, string]] : []),
    ...(v.cloning_places ? [["Klonplätze", whole.format(v.cloning_places)] as [string, string]] : []),
    ["Masse", whole.format(v.mass)],
  ];
}

const RESOURCES = ["Eisen", "Titan", "Naonit", "Trinium", "Xanion", "Ogonit", "Avorion"];

/** The rows of the table of costs: every resource that the ship needs. */
export function costRows(v: InteriorValues): [string, string][] {
  const needed = (v.by_material ?? []).flatMap((amount, n): [string, string][] =>
    (amount > 0 ? [[RESOURCES[n], whole.format(amount)]] : []));
  return [
    ["Credits", whole.format(v.money)],
    ...needed,
    ...(needed.length === 1 ? [] : [["Material gesamt", whole.format(v.resources)] as [string, string]]),
  ];
}

/** Asks for the choices until they are there; safe to call again. */
export function choicesLoader(
  fetch: () => Promise<InteriorChoices>, offer: (choices: InteriorChoices) => void,
): () => Promise<void> {
  let request: Promise<void> | undefined;
  return () => request ??= fetch().then(offer, () => {
    request = undefined; // an older server never has them
  });
}

/** What is shown over the ship while it is built; the first switch builds another hull. */
export function buildingText(ship: GeneratedShip | undefined, settings?: InteriorSettings): string {
  const built = ship?.interior;
  if (built === undefined || !settings || !!built?.enabled === settings.enabled) return "Wird neu gebaut …";
  return settings.enabled
    ? "Die Hülle wird für das Innenleben neu gebaut …"
    : "Die Hülle ohne Innenleben wird gebaut …";
}

// remarks that hold for nearly every ship
const GENERAL = [/gröber aufgeteilt/, /beim Boosten/, /^Geschätzt/, /^Fighter-Slots zählen/];
const LEFT_OUT = /^(.+): in (\S+) nicht baubar, weggelassen\.$/;

/** What was left out or replaced and warnings first; the general remarks apart. */
export function groupNotes(notes: string[]): { main: string[]; more: string[] } {
  const parts: string[] = [];
  let material = "";
  const rest: string[] = [];
  const more: string[] = [];
  for (const note of notes) {
    const out = LEFT_OUT.exec(note);
    if (out) {
      parts.push(out[1]);
      material = out[2];
    } else {
      (GENERAL.some((pattern) => pattern.test(note)) ? more : rest).push(note);
    }
  }
  const together = parts.length ? [`In ${material} nicht baubar und weggelassen: ${parts.join(", ")}`] : [];
  return { main: [...together, ...rest], more };
}
