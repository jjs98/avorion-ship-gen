import { describe, expect, it } from "vitest";
import config from "../vite.config";

describe("dev server", () => {
  it("keeps the Host header, so that writing requests pass the Origin check", () => {
    // the string shorthand would mean changeOrigin: true
    expect(config.server?.proxy?.["/api"]).toEqual({ target: "http://127.0.0.1:8770", changeOrigin: false });
  });
});
