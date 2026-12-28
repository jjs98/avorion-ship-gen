// The interior settings and values. No DOM here; interiorPanel.ts draws them.
import type { InteriorChoices, InteriorComponent, InteriorSettings, InteriorValues } from "./api";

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
    ["Kosten (Credits)", whole.format(v.money)],
    ["Kosten (Material)", whole.format(v.resources)],
  ];
}
