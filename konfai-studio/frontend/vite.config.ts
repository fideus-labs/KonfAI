// SPDX-License-Identifier: Apache-2.0

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` serves on :5173 and proxies API/file routes to the BFF.
// Build: emits into the Python package's web/ dir (kept alongside the logos).
const BFF = "http://localhost:8730";

// The bundles carry third-party code whose licences ask for their notice in every copy.
const license = { fileName: "THIRD_PARTY_LICENSES.md" };

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  // `--mode demo` builds the recorded demonstration into the site, which serves it from a sub-path.
  base: mode === "demo" ? "./" : "/",
  build:
    mode === "demo"
      ? { outDir: "../../site/demo", emptyOutDir: true, rollupOptions: { input: "demo.html" }, license }
      : {
          outDir: "../konfai_studio/web",
          emptyOutDir: false, // keep konfai-logo.png next to the built index.html
          license,
        },
  server: {
    port: 5173,
    fs: { allow: [".", "../../site/design"] }, // the family's fonts, served beside the tokens Studio imports
    proxy: {
      "/api": BFF,
      "/files": BFF,
      "/konfai-logo.png": BFF,
    },
  },
}));
