import "./style.css";
import { getCatalog, getShip, getShips, type Ship, type ShipList } from "./api";
import { GROUPS, materialName, orientation, typeInfo, groupOf, type Catalog, type ShipBlock } from "./geometry";
import { Viewer, type Axis, type Direction, type Display, type View } from "./viewer";

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const search = element<HTMLInputElement>("search");
const cut = element<HTMLInputElement>("cut");
const edges = element<HTMLInputElement>("edges");

const number = new Intl.NumberFormat("de-DE", { maximumFractionDigits: 2 });
const dimensions = (size: number[]) => size.map((v) => number.format(v)).join(" × ");

const hidden = new Set<string>();
const display: Display = { view: "hull", edges: true, hidden, axis: 2, cut: 0.5 };

let list: ShipList | undefined;
let catalog: Catalog | undefined;
let ship: Ship | undefined;
let current: string | undefined; // name of the ship picked last
let request = new AbortController();
let viewer: Viewer | undefined;

function say(text: string): void {
  element("message").textContent = text;
}

try {
  viewer = new Viewer(element<HTMLCanvasElement>("scene"), showBlock);
  if (import.meta.env.DEV) Object.assign(window, { viewer });
} catch {
  say("Der Browser kann keine 3D-Grafik (WebGL) darstellen.");
}

function facts(id: string, rows: [string, string][]): void {
  element(id).replaceChildren(...rows.flatMap(([term, value]) => {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = term;
    dd.textContent = value;
    return [dt, dd];
  }));
}

function showBlock(block: ShipBlock | undefined): void {
  viewer?.select(block);
  element("block-none").hidden = !!block;
  if (!block || !catalog) return facts("block-facts", []);
  const type = typeInfo(block.type, catalog);
  const { valid } = orientation(block.look, block.up);
  const axis = (code: number) => (code % 2 ? "+" : "−") + "xyz"[code >> 1];
  facts("block-facts", [
    ["Name", type.name],
    ["Gruppe", groupOf(type.group).label],
    ["Material", materialName(block.material, catalog)],
    ["Maße", dimensions(block.upper.map((u, i) => Math.abs(u - block.lower[i])))],
    ["Ausrichtung", valid
      ? `Blick ${axis(block.look)}, oben ${axis(block.up)}`
      : `ungültig (${block.look}/${block.up}), gezeigt als 1/3`],
    ["Block-ID", String(block.id)],
  ]);
}

function showList(): void {
  if (!list) return;
  const needle = search.value.trim().toLocaleLowerCase("de");
  const names = list.ships.map((s) => s.name).filter((n) => n.toLocaleLowerCase("de").includes(needle));
  element("list-note").textContent = !list.folder_exists
    ? `Der Schiffsordner fehlt: ${list.folder}`
    : !list.ships.length
      ? `Keine Schiffe in ${list.folder}`
      : names.length ? "" : "Kein Schiff passt zur Suche.";
  element("ships").replaceChildren(...names.map((name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-current", String(name === current));
    button.addEventListener("click", () => {
      for (const other of element("ships").querySelectorAll("button")) {
        other.setAttribute("aria-current", String(other === button));
      }
      void openShip(name);
    });
    const item = document.createElement("li");
    item.append(button);
    return item;
  }));
}

function showLegend(): void {
  const blocks = ship?.blocks ?? [];
  element("legend-box").hidden = display.view === "hull" || !blocks.length;
  if (!catalog) return;
  const counts = new Map<string, number>();
  for (const block of blocks) {
    const group = groupOf(typeInfo(block.type, catalog).group).id;
    counts.set(group, (counts.get(group) ?? 0) + 1);
  }
  element("legend").replaceChildren(...GROUPS.filter((g) => counts.has(g.id)).map((group) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(!hidden.has(group.id)));
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = group.color;
    const label = document.createElement("span");
    label.textContent = group.label;
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = number.format(counts.get(group.id)!);
    button.append(swatch, label, count);
    button.addEventListener("click", () => {
      if (!hidden.delete(group.id)) hidden.add(group.id);
      // keep the button, and with it the keyboard focus
      button.setAttribute("aria-pressed", String(!hidden.has(group.id)));
      viewer?.update(display);
    });
    const item = document.createElement("li");
    item.append(button);
    return item;
  }));
}

function removeShip(): void {
  ship = undefined;
  viewer?.clearShip();
  showBlock(undefined);
  showLegend();
  element("ship-info").hidden = true;
  element("block-info").hidden = true;
}

async function openShip(name: string): Promise<void> {
  if (name !== current) hidden.clear();
  current = name;
  request.abort(); // a late answer for another ship must not win
  const own = (request = new AbortController());
  removeShip();
  say(`„${name}“ wird geladen …`);
  try {
    catalog ??= await getCatalog();
    const loaded = await getShip(name, own.signal);
    if (own.signal.aborted) return;
    ship = loaded;
    viewer?.setShip(ship.blocks, catalog, display);
    element("ship-name").textContent = ship.name;
    facts("ship-facts", [
      ["Maße (x × y × z)", dimensions(ship.size)],
      ["Blöcke", number.format(ship.blocks.length)],
    ]);
    element("ship-info").hidden = false;
    element("block-info").hidden = false;
    showBlock(undefined);
    showLegend();
    if (viewer) say(ship.blocks.length ? "" : "Das Schiff hat keine Blöcke.");
    else say("Der Browser kann keine 3D-Grafik (WebGL) darstellen.");
  } catch (error) {
    if (!own.signal.aborted) say((error as Error).message);
  }
}

// once a ship was picked, or without WebGL, the message is not the list's to change
const idle = () => !!viewer && !current;

async function loadList(): Promise<void> {
  element("list-note").textContent = "Liste wird geladen …";
  try {
    catalog ??= await getCatalog();
    list = await getShips();
    showList();
    if (idle()) {
      say(!list.folder_exists
        ? "Der Schiffsordner wurde nicht gefunden. Wurde in Avorion schon ein Schiff gespeichert?"
        : list.ships.length ? "Links ein Schiff wählen." : "Der Schiffsordner ist leer.");
    }
  } catch (error) {
    list = undefined;
    element("ships").replaceChildren();
    element("list-note").textContent = (error as Error).message;
    if (idle()) say((error as Error).message);
  }
}

function press(groupId: string, pressed: HTMLElement): void {
  for (const button of element(groupId).querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === pressed));
  }
}

function onButtons(groupId: string, action: (button: HTMLButtonElement) => void): void {
  for (const button of element(groupId).querySelectorAll("button")) {
    button.addEventListener("click", () => action(button));
  }
}

onButtons("views", (button) => {
  press("views", button);
  display.view = button.dataset.view as View;
  element("section").hidden = display.view !== "section";
  viewer?.update(display);
  showLegend();
});
onButtons("axes", (button) => {
  press("axes", button);
  display.axis = Number(button.dataset.axis) as Axis;
  viewer?.setCut(display.axis, display.cut);
});
onButtons("directions", (button) => viewer?.look(button.dataset.direction as Direction));
cut.addEventListener("input", () => {
  display.cut = Number(cut.value) / Number(cut.max);
  viewer?.setCut(display.axis, display.cut);
});
edges.addEventListener("change", () => {
  display.edges = edges.checked;
  viewer?.update(display);
});
search.addEventListener("input", showList);
element("reload").addEventListener("click", () => void loadList());

// the browser may restore form values after a reload
display.edges = edges.checked;
display.cut = Number(cut.value) / Number(cut.max);
void loadList();
