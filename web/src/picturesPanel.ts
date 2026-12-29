// Draws "Beschreibung": the text, the progress and the four pictures.
import { canDescribe, PICTURES, picturesBusy, type PicturesState } from "./pictures";

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// writes only on a change, so that live regions do not repeat themselves
function write(id: string, text: string): void {
  const node = element(id);
  if (node.textContent !== text) node.textContent = text;
}

export interface PictureHandlers {
  describe(prompt: string): void;
  choose(shipClass: string): void;
  make(): void;
  cancel(): void;
  reconnect(): void;
  pick(n: number): void;
}

export class PicturesPanel {
  private run?: string;
  private buttons = new Map<number, HTMLButtonElement>();

  constructor(private on: PictureHandlers, private url: (run: string, n: number) => string) {
    const text = element<HTMLTextAreaElement>("description");
    text.addEventListener("input", () => on.describe(text.value));
    const kind = element<HTMLSelectElement>("picture-class");
    kind.addEventListener("change", () => on.choose(kind.value));
    element("make-pictures").addEventListener("click", () => on.make());
    element("cancel-pictures").addEventListener("click", () => on.cancel());
    element("retry-pictures").addEventListener("click", () => on.reconnect());
  }

  /** Once the server has said which classes there are. */
  offer(classes: { id: string; label: string }[]): void {
    element("picture-class").replaceChildren(...classes.map((c) => new Option(c.label, c.id)));
  }

  /** files: the chosen images; shipBusy: a ship is being made; shipClass: the same as that of the interior. */
  draw(state: PicturesState, files: File[], shipBusy: boolean, shipClass?: string): void {
    element("picture-class-row").hidden = !shipClass;
    const kind = element<HTMLSelectElement>("picture-class");
    if (shipClass && kind.value !== shipClass) kind.value = shipClass;
    kind.disabled = shipBusy || picturesBusy(state);
    element("pictures").hidden = !state.offered;
    element("pictures-form").hidden = !!state.reason;
    element("pictures-reason").hidden = !state.reason;
    write("pictures-reason", state.reason ? `Bilder aus einer Beschreibung: ${state.reason}` : "");

    const text = element<HTMLTextAreaElement>("description");
    if (text.value !== state.prompt) text.value = state.prompt;
    element<HTMLButtonElement>("make-pictures").disabled = shipBusy || !canDescribe(state);
    const working = picturesBusy(state);
    element("pictures-progress").hidden = !working;
    write("pictures-step", !working ? "" : state.cancelling ? "Wird abgebrochen …" : `${state.step} …`);
    write("pictures-notice", state.notice ?? "");
    element<HTMLButtonElement>("cancel-pictures").disabled = !working || state.cancelling;
    write("pictures-error", state.error ?? (state.phase === "cancelled" ? "Abgebrochen." : ""));
    element("retry-pictures").hidden = !state.connectionLost;

    this.showPictures(state);
    const chosen = state.chosen && files.includes(state.chosen.file) ? state.chosen.n : undefined;
    for (const [n, button] of this.buttons) button.setAttribute("aria-pressed", String(n === chosen));
    write("pictures-hint", state.taking !== undefined
      ? `Bild ${state.taking} wird übernommen …`
      : chosen !== undefined
        ? `Bild ${chosen} übernommen. „Erzeugen“ baut daraus das Schiff.`
        : state.images.length ? "Ein Bild anklicken, um es zu übernehmen." : "");
  }

  // only adds what is new, so that the keyboard focus stays on its picture
  private showPictures({ run, images }: PicturesState): void {
    const list = element("candidates");
    if (run !== this.run || !images.length) {
      this.run = run;
      this.buttons.clear();
      list.replaceChildren();
    }
    for (const n of images) {
      if (this.buttons.has(n)) continue;
      const image = document.createElement("img");
      image.src = this.url(run!, n);
      image.alt = ""; // the text of the button names it
      const label = document.createElement("span");
      label.textContent = `Bild ${n} von ${PICTURES} übernehmen`;
      const button = document.createElement("button");
      button.type = "button";
      button.append(image, label);
      button.addEventListener("click", () => this.on.pick(n));
      this.buttons.set(n, button);
      const item = document.createElement("li");
      item.append(button);
      list.append(item);
    }
  }
}
