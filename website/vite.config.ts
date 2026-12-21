import { defineConfig, type Plugin } from "vite";

// SITE_BASE is the path the host serves the site under; SITE_URL is the published address. Both are set at deploy
// time. Until then SITE_URL is a reserved .example stand-in, so share tags never point at localhost.
const SITE_URL = (process.env.SITE_URL ?? "https://site-address-after-deployment.example/").replace(/\/?$/, "/");

function siteFiles(): Plugin {
  return {
    name: "site-files",
    transformIndexHtml: (html) => html.replaceAll("%SITE_URL%", SITE_URL),
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "robots.txt", source: "User-agent: *\nDisallow: /\n" });
    },
  };
}

// The hero heading and body text render in Epilogue and Spectral; preloading their Latin files stops the font swap
// from moving the first screen (desktop CLS was 0.061 without it).
function preloadFonts(): Plugin {
  return {
    name: "preload-fonts",
    transformIndexHtml: {
      order: "post",
      handler: (html, ctx) => {
        const base = process.env.SITE_BASE ?? "/";
        const files = Object.keys(ctx.bundle ?? {}).filter((f) => /(epilogue-latin-wght-normal|spectral-latin-400-normal)-[^/]+\.woff2$/.test(f));
        const links = files.map((f) => `<link rel="preload" href="${base}${f}" as="font" type="font/woff2" crossorigin>`).join("\n    ");
        return links ? html.replace("</title>", `</title>\n    ${links}`) : html;
      },
    },
  };
}

export default defineConfig({
  base: process.env.SITE_BASE ?? "/",
  plugins: [siteFiles(), preloadFonts()],
  build: { outDir: "dist", emptyOutDir: true, assetsInlineLimit: 0, rollupOptions: { input: { main: "index.html", notfound: "404.html" } } },
});
