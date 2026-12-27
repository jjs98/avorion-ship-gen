import { defineConfig } from "vite";

export default defineConfig({
  build: { chunkSizeWarningLimit: 900 }, // three.js, served locally
  server: {
    host: "127.0.0.1",
    // the Host header stays, so that it matches the Origin of writing requests
    proxy: { "/api": { target: "http://127.0.0.1:8770", changeOrigin: false } },
  },
});
