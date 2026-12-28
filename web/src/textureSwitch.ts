// State of the switch "Texturen". No DOM here; main.ts draws it.
import { ApiError } from "./api";
import type { TextureInfo } from "./textures";

export interface SwitchState {
  on: boolean;
  disabled: boolean;
  note: string;
}

interface Store {
  load(): string | null;
  save(value: string): void;
}

export class TextureSwitch {
  private wanted: boolean; // remembered in the browser, also while there are no textures
  private info?: TextureInfo;
  private problem = "";
  private incomplete = false;
  private loading = false;

  constructor(
    private fetchInfo: () => Promise<TextureInfo>,
    private store: Store,
    private onChange: (state: SwitchState) => void,
    private onInfo: (info: TextureInfo) => void,
  ) {
    this.wanted = store.load() !== "off";
  }

  get state(): SwitchState {
    return {
      on: this.wanted && !this.problem,
      disabled: !!this.problem,
      note: this.problem
        || (this.incomplete ? "Texturen: Einige Bilder konnten nicht geladen werden." : ""),
    };
  }

  /** Asks the server until it has given the textures; safe to call again. */
  async load(): Promise<void> {
    if (this.info || this.loading) return;
    this.loading = true;
    try {
      const info = await this.fetchInfo();
      if (info.available) {
        this.info = info;
        this.problem = "";
        this.onInfo(info);
      } else {
        this.problem = "Texturen: Avorion nicht gefunden (AVORION_DIR setzen).";
      }
    } catch (error) {
      this.problem = error instanceof ApiError && error.status === 404
        ? "Texturen: erst nach einem Neustart der App."
        : "Texturen sind gerade nicht verfügbar.";
    }
    this.loading = false;
    this.onChange(this.state);
  }

  toggle(on: boolean): void {
    if (!this.problem) {
      this.wanted = on;
      this.store.save(on ? "on" : "off");
    }
    this.onChange(this.state);
  }

  missing(incomplete: boolean): void {
    this.incomplete = incomplete;
    this.onChange(this.state);
  }
}
