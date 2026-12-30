import "./style.css";
import {
  getCatalog, getGpu, getImpossible, getInteriorOptions, getShip, getShips, getTextures, jobApi, pictureApi,
  type GpuMemory, type Ship, type Side, type ShipList,
} from "./api";
import {
  canBuild, canCancel, canExport, canSet, canStart, duration, Generator, MAX_IMAGES, shortage, type GeneratorState,
} from "./generate";
import { buildingText, choicesLoader } from "./interior";
import { InteriorPanel } from "./interiorPanel";
import { Pictures, picturesBusy } from "./pictures";
import { PicturesPanel } from "./picturesPanel";
import { impossibleLoader } from "./targets";
import { TargetsPanel } from "./targetsPanel";
import { countTypes, materialName, orientation, typeInfo, groupOf, type Catalog, type ShipBlock } from "./geometry";
import { TextureSwitch, type SwitchState } from "./textureSwitch";
import { Viewer, type Axis, type Direction, type Display, type Pose, type View } from "./viewer";

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const search = element<HTMLInputElement>("search");
const cut = element<HTMLInputElement>("cut");
const edges = element<HTMLInputElement>("edges");
const file = element<HTMLInputElement>("file");
const previews = element<HTMLUListElement>("previews");
const shape = element<HTMLSelectElement>("shape");
const lay = element<HTMLSelectElement>("lay");
const detail = element<HTMLInputElement>("detail");
const symmetry = element<HTMLSelectElement>("symmetry");
const align = element<HTMLSelectElement>("align");
const layers = element<HTMLSelectElement>("layers");
const paint = element<HTMLSelectElement>("paint");
const textures = element<HTMLInputElement>("textures");
const length = element<HTMLInputElement>("length");
const exportName = element<HTMLInputElement>("export-name");
const flags = { glow: "glow", turn: "turn", flip_front: "flip-front", flip_up: "flip-up" } as const;

const number = new Intl.NumberFormat("de-DE", { maximumFractionDigits: 2 });
const dimensions = (size: number[]) => size.map((v) => number.format(v)).join(" × ");

type Tab = "create" | "library";

// hidden block types per tab, and the ship they were chosen for
const hiddenTypes: Record<Tab, Set<number>> = { create: new Set(), library: new Set() };
const hiddenFor: Partial<Record<Tab, string>> = {};
const display: Display = { view: "hull", edges: true, textures: true, hidden: hiddenTypes.create, axis: 2, cut: 0.5 };

let list: ShipList | undefined;
let catalog: Catalog | undefined;
let catalogRequest: Promise<Catalog> | undefined;
let catalogError: string | undefined;
let tab: Tab = "create";
let libraryShip: Ship | undefined;
let libraryMessage = "";
let current: string | undefined; // name of the ship picked last
let request = new AbortController();
let viewer: Viewer | undefined;
// what the viewer shows, and per tab the last camera with the ship it belongs to
let drawn: { tab: Tab; ship: Ship; key: string } | undefined;
const poses: Partial<Record<Tab, { key: string; pose: Pose }>> = {};

const sessionStore = (key: string) => ({
  load: () => {
    try { return sessionStorage.getItem(key); } catch { return null; }
  },
  save: (value: string | null) => {
    try {
      if (value === null) sessionStorage.removeItem(key);
      else sessionStorage.setItem(key, value);
    } catch { /* without storage a reload starts clean */ }
  },
});
const generator = new Generator(jobApi, sessionStore("avogen.job"));
const pictures = new Pictures(pictureApi, sessionStore("avogen.pictures"), (file) => generator.take(file));
const shipBusy = () => generator.state.phase === "uploading" || generator.state.phase === "running";
const picturesPanel = new PicturesPanel({
  describe: (prompt) => pictures.describe(prompt),
  choose: (shipClass) => {
    const { interior } = generator.state.settings;
    if (interior) generator.change({ interior: { ...interior, ship_class: shipClass } });
  },
  make: () => void pictures.start(shipBusy(), generator.state.settings.interior?.ship_class),
  cancel: () => void pictures.cancel(),
  reconnect: () => pictures.reconnect(),
  pick: (n) => void pictures.pick(n),
}, pictureApi.url);
const interior = new InteriorPanel((settings) => generator.change({ interior: settings }));
const targets = new TargetsPanel((wanted) => generator.change({ targets: wanted }));
const askImpossible = impossibleLoader(getImpossible, (found) => targets.showImpossible(found));

// writes only on a change, so that live regions do not repeat themselves
function write(id: string, text: string): void {
  if (element(id).textContent !== text) element(id).textContent = text;
}

const shownShip = () => (tab === "create" ? generator.state.ship : libraryShip);

/** One request for all; after a failure the error stays until retryCatalog. */
function loadCatalog(): Promise<Catalog> {
  if (!catalogRequest) {
    catalogRequest = getCatalog().then((loaded) => (catalog = loaded), (error: Error) => {
      catalogError = error.message;
      throw error;
    });
    // whoever asked first: redraw with the ship or with the error
    const redraw = () => {
      drawPanel();
      drawStage();
    };
    void catalogRequest.then(redraw, redraw);
  }
  return catalogRequest;
}

// only on an action of the user
function retryCatalog(): void {
  if (!catalogError) return;
  catalogRequest = catalogError = undefined;
}

try {
  viewer = new Viewer(element<HTMLCanvasElement>("scene"), showBlock);
  if (import.meta.env.DEV) Object.assign(window, { viewer });
} catch {
  // drawStage says so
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
  const blocks = shownShip()?.blocks ?? [];
  element("legend-box").hidden = display.view === "hull" || !blocks.length;
  if (!catalog) return;
  const hidden = hiddenTypes[tab];
  const rows = countTypes(blocks, catalog);
  const buttons = rows.map(({ type, name, color, count }) => {
    const button = document.createElement("button");
    button.type = "button";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = color;
    const label = document.createElement("span");
    label.textContent = name;
    const amount = document.createElement("span");
    amount.className = "count";
    amount.textContent = number.format(count);
    button.append(swatch, label, amount);
    button.addEventListener("click", () => {
      if (!hidden.delete(type)) hidden.add(type);
      update();
    });
    return button;
  });
  // keeps the buttons, and with them the keyboard focus
  const mark = () => buttons.forEach((button, i) =>
    button.setAttribute("aria-pressed", String(!hidden.has(rows[i].type))));
  const update = () => {
    mark();
    viewer?.update(display);
  };
  mark();
  element("legend").replaceChildren(...buttons.map((button) => {
    const item = document.createElement("li");
    item.append(button);
    return item;
  }));
  element("legend-all").onclick = () => {
    hidden.clear();
    update();
  };
  element("legend-none").onclick = () => {
    for (const { type } of rows) hidden.add(type);
    update();
  };
}

function stageMessage(): string {
  if (!viewer) return "Der Browser kann keine 3D-Grafik (WebGL) darstellen.";
  const ship = shownShip();
  if (ship && !catalog) return catalogError ?? "Die Blockdaten werden geladen …";
  if (ship) return ship.blocks.length ? "" : "Das Schiff hat keine Blöcke.";
  if (tab === "library") return libraryMessage;
  const { phase, building } = generator.state;
  if (phase === "uploading" || phase === "running") return "Das Schiff wird erzeugt …";
  return building ? "Das Schiff wird gebaut …" : "Links ein Bild wählen oder ablegen.";
}

/** Brings viewer and ship info in line with the tab and its ship. */
function drawStage(): void {
  const state = generator.state;
  const ship = shownShip();
  const key = (tab === "create" ? state.shipJob : current) ?? "";
  write("rebuilding", tab === "create" && state.building && ship
    ? buildingText(state.ship, state.settings.interior) : "");
  interior.showValues(ship);

  // a failure is shown by stageMessage
  if (ship && !catalog) loadCatalog().catch(() => {});
  const next = ship && catalog ? { tab, ship, key } : undefined;
  if (next?.ship !== drawn?.ship || next?.tab !== drawn?.tab) {
    const pose = viewer?.pose();
    if (drawn && pose) poses[drawn.tab] = { key: drawn.key, pose };
    drawn = next;
    if (next) {
      retryTextures();
      if (hiddenFor[next.tab] !== next.key) hiddenTypes[next.tab].clear();
      hiddenFor[next.tab] = next.key;
      display.hidden = hiddenTypes[next.tab];
      // the same ship keeps its camera, a new one is framed
      const kept = poses[next.tab];
      viewer?.setShip([...next.ship.blocks, ...(next.ship.turrets ?? [])], catalog!, display, kept?.key === next.key ? kept.pose : undefined);
    } else {
      viewer?.clearShip();
    }
    element("ship-info").hidden = !next;
    element("block-info").hidden = !next;
    if (next) {
      element("ship-name").textContent = next.ship.name;
      facts("ship-facts", [
        ["Maße (x × y × z)", dimensions(next.ship.size)],
        ["Blöcke", number.format(next.ship.blocks.length)],
      ]);
    }
    showBlock(undefined);
    showLegend();
  }
  write("message", stageMessage());
}

async function openShip(name: string): Promise<void> {
  retryCatalog();
  current = name;
  request.abort(); // a late answer for another ship must not win
  const own = (request = new AbortController());
  libraryShip = undefined;
  libraryMessage = `„${name}“ wird geladen …`;
  drawStage();
  delete poses.library; // a picked ship is framed again
  try {
    await loadCatalog();
    const loaded = await getShip(name, own.signal);
    if (own.signal.aborted) return;
    libraryShip = loaded;
  } catch (error) {
    if (own.signal.aborted) return;
    libraryMessage = (error as Error).message;
  }
  drawStage();
}

async function loadList(): Promise<void> {
  element("list-note").textContent = "Liste wird geladen …";
  retryCatalog();
  try {
    await loadCatalog();
    list = await getShips();
    showList();
    // once a ship was picked, the message is not the list's to change
    if (!current) {
      libraryMessage = !list.folder_exists
        ? "Der Schiffsordner wurde nicht gefunden. Wurde in Avorion schon ein Schiff gespeichert?"
        : list.ships.length ? "Links ein Schiff wählen." : "Der Schiffsordner ist leer.";
    }
  } catch (error) {
    list = undefined;
    element("ships").replaceChildren();
    element("list-note").textContent = (error as Error).message;
    if (!current) libraryMessage = (error as Error).message;
  }
  drawStage();
}

const clock = (since: number) => {
  const seconds = Math.max(0, Math.floor((Date.now() - since) / 1000));
  return `Vergangen: ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

let previewed: File[] | undefined;
const urls = new Map<File, string>();

const SIDES: [Side, string][] = [
  ["auto", "Seite: automatisch"], ["front", "Vorn"], ["back", "Hinten"],
  ["left", "Links (Bug zeigt nach links)"], ["right", "Rechts (Bug zeigt nach rechts)"],
  ["top", "Oben"], ["bottom", "Unten"],
];

function sideChoice(picture: File, index: number, sides: GeneratorState["sides"]): HTMLSelectElement {
  const select = document.createElement("select");
  select.setAttribute("aria-label", `Bild ${index + 1} zeigt das Schiff von`);
  select.append(...SIDES.map(([side, text]) => new Option(text, side)));
  select.value = sides.get(picture) ?? "auto";
  select.addEventListener("change", () => generator.setSide(picture, select.value as Side));
  return select;
}

function showPreviews({ files, sides, phase }: GeneratorState): void {
  for (const select of previews.querySelectorAll("select")) {
    select.disabled = phase === "uploading" || phase === "running";
  }
  if (files === previewed) return;
  previewed = files;
  for (const [picture, url] of urls) {
    if (files.includes(picture)) continue;
    URL.revokeObjectURL(url);
    urls.delete(picture);
  }
  previews.replaceChildren(...files.map((picture, index) => {
    if (!urls.has(picture)) urls.set(picture, URL.createObjectURL(picture));
    const image = document.createElement("img");
    image.src = urls.get(picture)!;
    image.alt = `Bild ${index + 1}: ${picture.name}`;
    const label = document.createElement("span");
    label.textContent = String(index + 1);
    label.setAttribute("aria-hidden", "true");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "×";
    button.title = `Bild ${index + 1} entfernen`;
    button.setAttribute("aria-label", button.title);
    button.addEventListener("click", () => {
      pictures.dropPick();
      generator.remove(index);
      // the keyboard goes on with the image that moved up
      const buttons = previews.querySelectorAll("button");
      (buttons[Math.min(index, buttons.length - 1)] ?? element("choose")).focus();
    });
    const item = document.createElement("li");
    item.append(image, label, button);
    if (files.length > 1) item.append(sideChoice(picture, index, sides));
    return item;
  }));
}

let shapesShown = "";

// the number after those of the images is the shape made from all of them (MAX_IMAGES + 1)
const shapeName = (number?: number) => (number === 7 ? "Alle Ansichten" : `Bild ${number}`);

function showShapes({ ship, settings }: GeneratorState): void {
  const shapes = ship?.shapes ?? [];
  element("shape-field").hidden = shapes.length < 2;
  const key = `${shapes.join()} ${ship?.best}`;
  if (key !== shapesShown) {
    shapesShown = key;
    shape.replaceChildren(
      new Option(`Automatisch (${shapeName(ship?.best)})`, "0"),
      ...shapes.map((n) => new Option(shapeName(n), String(n))));
  }
  shape.value = String(settings.shape);
}

function summary({ ship, settings }: GeneratorState): string {
  if (!ship) return "";
  const parts = ship.one_sided ?? 0;
  const alone = parts ? `, ${parts} ${parts === 1 ? "Teil" : "Teile"} nur auf einer Seite` : "";
  const mirrored = settings.symmetry === "auto"
    ? (ship.symmetric ? `Symmetrie erkannt${alone}` : "keine Symmetrie erkannt")
    : (ship.symmetric ? "gespiegelt" : "nicht gespiegelt");
  const source = ship.shape === 7 ? "allen Ansichten" : `Bild ${ship.shape}`;
  const from = (ship.images ?? 1) > 1 ? `Form aus ${source}, ` : "";
  return `${from}${number.format(ship.blocks.length)} Blöcke, Länge ${number.format(ship.size[2])}, ${mirrored}`;
}

let notesShown: string[] | undefined;

let gpu: GpuMemory | undefined;

/** Look at the memory of the GPU while images wait to be made into a ship. */
async function watchGpu(): Promise<void> {
  const { files, phase } = generator.state;
  if (document.hidden || !files.length || phase === "uploading" || phase === "running") return;
  gpu = await getGpu().catch(() => undefined); // older servers do not know it
  drawPanel();
}

function drawPanel(): void {
  const state = generator.state;
  const { phase, settings, ship } = state;
  const working = phase === "uploading" || phase === "running";
  const focused = document.activeElement as HTMLElement | null;

  showPreviews(state);
  const [first] = state.files;
  write("file-name", state.files.length > 1
    ? `${state.files.length} Bilder`
    : first?.name ?? (state.fileName ? `Auftrag: ${state.fileName}` : ""));
  write("choose", first ? "Weitere Bilder hinzufügen" : "Bilder wählen");
  element<HTMLButtonElement>("choose").disabled = state.files.length >= MAX_IMAGES;
  element("clear").hidden = !first;
  write("duration", duration(state.images, state.remaining));
  write("gpu-note", first && !working ? shortage(gpu) : "");
  showShapes(state);
  write("file-error", state.fileError ?? "");
  const views = state.sheet?.views.filter((view) => state.files.includes(view)).length ?? 0;
  write("sheet-note", state.splitting ? "Suche nach mehreren Ansichten …"
    : views ? `${state.sheet!.image.name} zeigt mehrere Ansichten und wurde geteilt. Teile, die nicht passen, bitte entfernen.`
      : "");
  element("unsplit").hidden = !views || state.splitting;
  // one AI at a time
  element<HTMLButtonElement>("generate").disabled =
    !canStart(state) || picturesBusy(pictures.state) || pictures.state.taking !== undefined;
  picturesPanel.draw(pictures.state, state.files, shipBusy(), state.settings.interior?.ship_class);
  write("pictures-elapsed", picturesBusy(pictures.state) ? clock(pictures.state.startedAt) : "");

  element("progress").hidden = !working;
  write("step", state.cancelling ? "Wird abgebrochen …" : `${state.step} …`);
  write("elapsed", working ? clock(state.startedAt) : "");
  write("notice", state.notice ?? "");
  element<HTMLButtonElement>("cancel").disabled = !canCancel(state);
  write("job-error", state.error ?? (phase === "cancelled" ? "Abgebrochen." : ""));
  element("reconnect").hidden = !state.connectionLost;

  element("result").hidden = !ship && !canBuild(state);
  write("summary", summary(state));
  if (ship?.notes !== notesShown) {
    notesShown = ship?.notes;
    // those about the interior stand below its values
    const hull = (notesShown ?? []).filter((note) => !ship?.interior_notes?.includes(note));
    element("notes").replaceChildren(...hull.map((note) => {
      const item = document.createElement("li");
      item.textContent = note;
      return item;
    }));
  }

  element<HTMLFieldSetElement>("settings").disabled = !canBuild(state);
  element<HTMLFieldSetElement>("size").disabled = !canSet(state);
  element("first-note").hidden = !first && !working;
  element("wishes").hidden = !first && !ship && !working;
  write("detail-value", `ca. ${number.format(settings.detail)} Blöcke`);
  detail.value = String(settings.detail);
  symmetry.value = settings.symmetry;
  align.value = settings.align;
  lay.value = settings.lay;
  layers.value = settings.layers;
  paint.value = settings.paint;
  // not while typing
  if (document.activeElement !== length) {
    length.value = String(settings.length);
    write("length-error", "");
  }
  for (const [key, id] of Object.entries(flags)) {
    element<HTMLInputElement>(id).checked = settings[key as keyof typeof flags];
  }
  // a ship with an interior: the server has choices, so ask again if they are missing
  if (ship !== checked) {
    checked = ship;
    if (ship?.values) void loadInterior();
  }
  interior.draw(settings.interior, canSet(state));
  const enabled = !!settings.interior?.enabled;
  targets.draw(settings.targets, enabled, canSet(state));
  askImpossible(enabled ? settings.interior : undefined, settings.targets);
  write("build-error", state.buildError ?? "");
  element("rebuild").hidden = !state.buildError;

  if (exportName.value !== state.exportName) exportName.value = state.exportName;
  // nothing is exported that cannot be looked at
  element<HTMLButtonElement>("export").disabled = !canExport(state) || !catalog || !viewer;
  write("exported", state.exporting
    ? "Wird exportiert …"
    : state.exported
      ? `Gespeichert als „${state.exported}“. Im Spiel im Baumodus unter den gespeicherten Schiffen zu finden.`
      : "");
  write("export-error", state.exportError ?? "");
  keepFocus(focused);
}

// where the keyboard focus goes when its button is hidden or disabled
const NEIGHBOURS: Record<string, string[]> = {
  generate: ["cancel", "choose"],
  choose: ["generate"],
  clear: ["choose"],
  cancel: ["generate", "choose"],
  reconnect: ["cancel", "generate", "choose"],
  rebuild: ["detail", "choose"],
  export: ["export-name", "choose"],
  "make-pictures": ["cancel-pictures", "description"],
  "cancel-pictures": ["make-pictures", "description"],
  "retry-pictures": ["cancel-pictures", "make-pictures", "description"],
};

function keepFocus(focused: HTMLElement | null): void {
  const usable = (target: HTMLElement) => !target.matches(":disabled") && !target.closest("[hidden]");
  if (!focused || !(focused.id in NEIGHBOURS) || usable(focused)) return;
  NEIGHBOURS[focused.id].map((id) => element(id)).find(usable)?.focus({ preventScroll: true });
}

const tabButtons = [...element("tabs").querySelectorAll("button")];

function selectTab(button: HTMLButtonElement): void {
  tab = button.dataset.tab as Tab;
  retryCatalog();
  if (tab === "create" && !pictures.state.offered) void pictures.check();
  for (const other of tabButtons) {
    other.setAttribute("aria-selected", String(other === button));
    other.tabIndex = other === button ? 0 : -1;
    element(other.getAttribute("aria-controls")!).hidden = other !== button;
  }
  drawStage();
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
// without storage the switch starts on and is not remembered
const TEXTURES_KEY = "avogen.textures";
const textureSwitch = new TextureSwitch(getTextures, {
  load: () => {
    try { return localStorage.getItem(TEXTURES_KEY); } catch { return null; }
  },
  save: (value) => {
    try { localStorage.setItem(TEXTURES_KEY, value); } catch { /* not remembered */ }
  },
}, showTextures, (info) => viewer?.setTextures(info));

function showTextures({ on, disabled, note }: SwitchState): void {
  textures.checked = on;
  // not "disabled": the keyboard still reaches the switch and hears why
  textures.setAttribute("aria-disabled", String(disabled));
  write("texture-note", note);
  if (display.textures === on) return;
  display.textures = on;
  viewer?.update(display);
}

// a failure may have passed: try again when the user moves on
function retryTextures(): void {
  void textureSwitch.load();
  viewer?.retryTextures();
}

textures.addEventListener("change", () => textureSwitch.toggle(textures.checked));
if (viewer) viewer.onMissing = (missing) => textureSwitch.missing(missing);
search.addEventListener("input", showList);
element("reload").addEventListener("click", () => {
  retryTextures();
  void loadList();
});

for (const button of tabButtons) button.addEventListener("click", () => selectTab(button));
element("tabs").addEventListener("keydown", (event) => {
  const at = tabButtons.indexOf(event.target as HTMLButtonElement);
  const steps: Record<string, number> = {
    ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: tabButtons.length - 1,
  };
  if (at < 0 || !(event.key in steps)) return;
  event.preventDefault();
  const next = tabButtons[(steps[event.key] + tabButtons.length) % tabButtons.length];
  next.focus();
  selectTab(next);
});

element("choose").addEventListener("click", () => file.click());
file.addEventListener("change", () => {
  if (file.files?.length) {
    pictures.dropPick();
    void generator.add([...file.files]);
  }
  file.value = ""; // the same file can be picked again
});

// the whole left column takes a drop while "Erzeugen" is open
const column = document.querySelector<HTMLElement>(".list")!;
const hasFiles = (event: DragEvent) => !!event.dataTransfer?.types.includes("Files");
const takes = (event: DragEvent) =>
  tab === "create" && hasFiles(event) && column.contains(event.target as Node);
const highlight = (on: boolean) => element("panel-create").classList.toggle("drag", on);
// a file dropped anywhere else must not replace the page
window.addEventListener("dragover", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  event.dataTransfer!.dropEffect = takes(event) ? "copy" : "none";
  highlight(takes(event));
});
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) highlight(false);
});
window.addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  highlight(false);
  const dropped = [...event.dataTransfer!.files];
  if (dropped.length && takes(event)) {
    pictures.dropPick();
    void generator.add(dropped);
  }
});

element("unsplit").addEventListener("click", () => generator.unsplit());
element("clear").addEventListener("click", () => {
  pictures.dropPick();
  generator.clear();
  element("choose").focus();
});
shape.addEventListener("change", () => generator.change({ shape: Number(shape.value) }));
// a server from before the interior has no such address: the section stays away
const loadInterior = choicesLoader(getInteriorOptions, (choices) => {
  interior.offer(choices);
  picturesPanel.offer(choices.classes);
  targets.offer(choices);
  generator.offerInterior(choices.defaults);
  drawPanel();
});
let checked: object | undefined; // the last ship looked at for an interior

element("generate").addEventListener("click", () => {
  retryCatalog();
  void loadInterior();
  void generator.start();
});
element("cancel").addEventListener("click", () => void generator.cancel());
element("reconnect").addEventListener("click", () => generator.reconnect());
element("rebuild").addEventListener("click", () => generator.change({}));

detail.addEventListener("input", () => generator.change({ detail: Number(detail.value) }));
symmetry.addEventListener("change", () => {
  generator.change({ symmetry: symmetry.value as "auto" | "on" | "off" });
});
lay.addEventListener("change", () => {
  generator.change({ lay: lay.value as "auto" | "flat" | "upright" });
});
align.addEventListener("change", () => {
  generator.change({ align: align.value as "auto" | "off" });
});
layers.addEventListener("change", () => {
  generator.change({ layers: layers.value as "auto" | "vertical" | "sideways" | "lengthwise" });
});
paint.addEventListener("change", () => {
  generator.change({ paint: paint.value as "off" | "normal" | "fine" });
});
length.addEventListener("input", () => {
  const valid = length.checkValidity();
  write("length-error", valid ? "" : "Bitte eine Länge von 5 bis 2000 angeben.");
  if (valid) generator.change({ length: length.valueAsNumber });
});
length.addEventListener("blur", drawPanel); // back to the last valid value
for (const [key, id] of Object.entries(flags)) {
  const box = element<HTMLInputElement>(id);
  box.addEventListener("change", () => generator.change({ [key]: box.checked }));
}
exportName.addEventListener("input", () => generator.rename(exportName.value));
element("export-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void generator.export();
});

let pickedBefore = 0;
generator.onChange = () => {
  const picked = generator.state.files.length;
  if (picked && !pickedBefore) void watchGpu();
  pickedBefore = picked;
  drawPanel();
  drawStage();
};
generator.onExported = () => void loadList();
pictures.onChange = drawPanel;
setInterval(() => {
  if (picturesBusy(pictures.state)) write("pictures-elapsed", clock(pictures.state.startedAt));
  const { phase, startedAt } = generator.state;
  if (phase === "uploading" || phase === "running") write("elapsed", clock(startedAt));
}, 1000);
setInterval(() => void watchGpu(), 5000);

// the browser may restore form values after a reload
showTextures(textureSwitch.state);
display.edges = edges.checked;
display.cut = Number(cut.value) / Number(cut.max);
generator.restore();
pictures.restore();
drawPanel();
drawStage();
void loadInterior();
void loadList();
void textureSwitch.load();
void pictures.check();
