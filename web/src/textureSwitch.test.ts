import { describe, expect, it } from "vitest";
import { ApiError } from "./api";
import { TextureSwitch, type SwitchState } from "./textureSwitch";
import type { TextureInfo } from "./textures";

const there: TextureInfo = { available: true, names: ["plates0"], types: {} };
const absent: TextureInfo = { available: false, names: [], types: {} };

function setup(answers: (TextureInfo | Error)[], saved: string | null = null) {
  const shown: SwitchState[] = [];
  const got: TextureInfo[] = [];
  const store = { value: saved, load: () => store.value, save: (v: string) => void (store.value = v) };
  let asked = 0;
  const control = new TextureSwitch(async () => {
    const answer = answers[Math.min(asked++, answers.length - 1)];
    if (answer instanceof Error) throw answer;
    return answer;
  }, store, (state) => shown.push(state), (info) => got.push(info));
  return { control, store, got, last: () => shown[shown.length - 1], asked: () => asked };
}

describe("TextureSwitch", () => {
  it("starts switched on and remembers the choice", async () => {
    const { control, store, got, last } = setup([there]);
    await control.load();
    expect(last()).toEqual({ on: true, disabled: false, note: "" });
    expect(got).toEqual([there]);

    control.toggle(false);
    expect(store.value).toBe("off");
    expect(last().on).toBe(false);
    expect(setup([there], "off").control.state.on).toBe(false);
  });

  it("is off with a reason on an older server and without the game, and keeps the choice", async () => {
    for (const [answer, reason] of [
      [new ApiError("Not Found", 404), /Neustart/], [absent, /Avorion nicht gefunden/],
    ] as const) {
      const { control, store, last } = setup([answer], "on");
      await control.load();
      control.toggle(true);

      expect(last()).toMatchObject({ on: false, disabled: true });
      expect(last().note).toMatch(reason);
      expect(store.value).toBe("on");
    }
  });

  it("asks again after a failed request, but not once it has the list", async () => {
    const { control, got, last, asked } = setup([new ApiError("weg", 0), there]);
    await control.load();
    expect(last().disabled).toBe(true);

    await control.load();
    await control.load();

    expect(last()).toEqual({ on: true, disabled: false, note: "" });
    expect(asked()).toBe(2);
    expect(got).toEqual([there]);
  });

  it("notes a missing texture while the switch stays usable", async () => {
    const { control, last } = setup([there]);
    await control.load();
    control.missing(true);
    expect(last()).toMatchObject({ on: true, disabled: false });
    expect(last().note).toMatch(/nicht geladen/);
    control.missing(false);
    expect(last().note).toBe("");
  });
});
