// SPDX-License-Identifier: Apache-2.0
//
// Records what the site's demonstration replays (src/demo.ts): every answer Studio's front asks a running
// Studio for, taken while this script walks its experiments, then visits them in a browser.
//
//   node demo/record.mjs http://127.0.0.1:8730 ../../site/demo-data [--fidlab=<experiment>] [from=to ...]
//
// The Studio must hold only what may be published. `from=to` rewrites a path prefix of the recording machine.
// A `to` that is a URL names a public copy of the volumes under `from`: they are read from there, not recorded.
// FidLab's page is recorded for the one experiment named, the list is cut down to it, and its documents to the
// question it was asked: the protocol and the report stay in the lab.
// A volume is kept compressed, under a name no server takes for an encoding (.bin). Scout's working folders and
// TensorBoard's event folders are left out of the tree, and so is any file over 450 kB. The recording is made
// beside the published one and replaces it only once whole and free of private strings: a run that fails keeps it.

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { hostname, userInfo } from "node:os";
import { resolve } from "node:path";
import { gzipSync } from "node:zlib";
import { chromium } from "@playwright/test";

const [studio, destination, ...rest] = process.argv.slice(2);
const published = resolve(destination); // without a trailing slash, so that the staging folder is its sibling
const out = `${published}.next`;
const pairs = rest.filter((a) => !a.startsWith("--") && a.includes("=")).map((a) => a.split(/=(.*)/s).slice(0, 2));
const isUrl = ([, to]) => /^https?:/.test(to);
const LIMIT = 450_000;
const TEXT = /\.(ya?ml|jsonl?|txt|md|py|csv|log)$/i;
const VOLUME = /\.(mha|mhd|nii|nii\.gz|nrrd)$/i;
const SKIPPED = new Set(["work", "tb"]);
const FROM_THE_WALK = /^\/api\/(live|tensorboard|fidlab)/; // never taken as the page asked for them
const shown = rest.find((a) => a.startsWith("--fidlab="))?.slice(9);

const rewrite = (s) => pairs.filter((p) => !isUrl(p)).reduce((t, [from, to]) => t.replaceAll(from, to), s);
const key = (u) => rewrite(`${u.pathname}?${[...u.searchParams].map(([k, v]) => `${k}=${v}`).sort().join("&")}`);
const q = encodeURIComponent;
// One newline at the end, as the repository's hooks leave a text file: the recording is committed.
const written = (text) => Buffer.from(`${rewrite(text).trimEnd()}\n`);
const index = { "/konfai-logo.png?": "../assets/konfai-logo.png" };

// A PNG is re-encoded: the views of two Scout reports weigh 4 MB as recorded, and git keeps every recording.
const webp = async (body, type) => {
  const url = await page.evaluate(async (src) => {
    const bitmap = await createImageBitmap(await (await fetch(src)).blob());
    const canvas = Object.assign(document.createElement("canvas"), { width: bitmap.width, height: bitmap.height });
    canvas.getContext("2d").drawImage(bitmap, 0, 0);
    return canvas.toDataURL("image/webp", 0.85);
  }, `data:${type};base64,${body.toString("base64")}`);
  return Buffer.from(url.split(",")[1], "base64");
};

async function keep(url, body, type) {
  const u = new URL(url, studio);
  const k = key(u);
  if (k in index) return;
  const path = u.pathname === "/files/volume" && u.searchParams.get("path");
  const copy = path && pairs.find((p) => isUrl(p) && path.startsWith(p[0]));
  if (copy) return void (index[k] = copy[1] + path.slice(copy[0].length));
  const text = /json|text|yaml|svg/.test(type);
  const image = !text && /image/.test(type);
  const packed = () => (image ? webp(body, type) : gzipSync(body, { level: 9 }));
  const data = text ? written(body.toString("utf8")) : await packed();
  if (data.length > LIMIT) return void console.warn(`left out, ${data.length} bytes: ${k}`);
  const ext = /json/.test(type) ? "json" : /svg/.test(type) ? "svg" : text ? "txt" : image ? "webp" : "bin";
  index[k] = `${createHash("sha1").update(k).digest("hex").slice(0, 12)}.${ext}`;
  writeFileSync(`${out}/${index[k]}`, data);
}

async function get(path) {
  const r = await fetch(studio + path);
  if (!r.ok) return null;
  const body = Buffer.from(await r.arrayBuffer());
  await keep(path, body, r.headers.get("content-type") || "");
  return body;
}

const json = async (path) => JSON.parse((await get(path)) ?? "null");

async function volume(path) {
  await get(`/api/stat?path=${q(path)}`);
  await get(`/files/volume?path=${q(path)}`);
}

async function tree(session, path = "") {
  const r = await fetch(`${studio}/api/experiment/ls?session=${q(session)}&path=${q(path)}`);
  if (!r.ok) return;
  const ls = await r.json();
  ls.dirs = ls.dirs.filter((d) => !SKIPPED.has(d));
  await keep(r.url, Buffer.from(JSON.stringify(ls)), "application/json");
  const under = (name) => (path ? `${path}/${name}` : name);
  for (const f of ls.files) {
    const file = `/api/experiment/file?session=${q(session)}&path=${q(under(f.name))}`;
    if (TEXT.test(f.name) && f.size < LIMIT) await get(file);
    else if (VOLUME.test(f.name)) await volume(`${ls.root}/${under(f.name)}`);
  }
  for (const d of ls.dirs) await tree(session, under(d));
}

async function dataset(path) {
  await get(`/api/stat?path=${q(path)}`);
  const ls = await json(`/api/browse?path=${q(path)}`);
  for (const f of ls?.files ?? []) if (VOLUME.test(f)) await volume(`${path}/${f}`);
  for (const d of ls?.dirs ?? []) await dataset(`${path}/${d}`);
}

// The live stream never ends: what a Studio sends on connection is the state the demonstration shows.
async function live(session) {
  const stop = new AbortController();
  const r = await fetch(`${studio}/api/live?session=${q(session)}`, { signal: stop.signal });
  const reader = r.body.getReader();
  const chunks = [];
  for (;;) {
    const quiet = new Promise((done) => setTimeout(done, 2000, { done: true }));
    const { value, done } = await Promise.race([reader.read(), quiet]);
    if (done) break;
    chunks.push(Buffer.from(value));
  }
  stop.abort();
  const frames = Buffer.concat(chunks).toString("utf8").replaceAll('data: {"type": "ping"}\n\n', "");
  index[key(new URL(r.url))] = `${createHash("sha1").update(session).digest("hex").slice(0, 12)}.txt`;
  writeFileSync(`${out}/${index[key(new URL(r.url))]}`, written(frames));
}

// What a visit only reaches by scrolling or choosing: every view of a report, the two runs a diff compares.
async function reports(session) {
  const s = `session=${q(session)}`;
  for (const { name } of (await json(`/api/scout/reports?${s}`))?.reports ?? []) {
    const report = await json(`/api/scout/report?${s}&name=${q(name)}`);
    for (const { id } of report?.views_meta ?? []) await get(`/api/scout/evidence?${s}&name=${q(name)}&view=${id}`);
  }
  const ranked = Object.values((await json(`/api/leaderboard?${s}&split=TRAIN`))?.leaderboards ?? {});
  const runs = [...new Set(ranked.flat().map((row) => row.run_name))];
  const compared = runs.flatMap((a) => runs.filter((b) => b !== a).map((b) => [a, b]));
  for (const [a, b] of compared) await get(`/api/run/config_diff?${s}&run_a=${q(a)}&run_b=${q(b)}`);
}

// Only what reads: a tab, a report, an experiment. Never a button that runs, sends or deletes.
async function visit(page) {
  const each = async (selector, then = async () => {}) => {
    for (let i = 0; i < (await page.locator(selector).count()); i++) {
      await page.locator(selector).nth(i).click();
      await page.waitForTimeout(2500);
      await then();
    }
  };
  await each(".task", () => each(".rtab", () => each(".run-tab, .scout-tab")));
}

rmSync(out, { recursive: true, force: true }); // what a run that stopped halfway left
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
page.on("response", async (r) => {
  const { pathname } = new URL(r.url());
  if (r.request().method() !== "GET" || r.status() !== 200 || !/^\/(api|files)\//.test(pathname)) return;
  if (FROM_THE_WALK.test(pathname)) return;
  const body = await r.body().catch(() => null); // a response the page dropped has no body to keep
  if (body) await keep(r.url(), body, r.headers()["content-type"] || "");
});
await page.goto(studio, { waitUntil: "load" });
await page.waitForTimeout(4000);

const { sessions, datasets } = await json("/api/sessions");
for (const s of [...sessions, "__new__"]) await live(s);
for (const s of sessions) await tree(s);
for (const s of sessions) await reports(s);
for (const d of new Set(Object.values(datasets))) await dataset(d);
for (const app of (await json("/api/apps?session=apps"))?.apps ?? []) for (const url of [app.preview, app.preview_input]) if (url) await get(url);
if (shown) {
  const all = await (await fetch(`${studio}/api/fidlab`)).json();
  all.experiments = all.experiments.filter((e) => e.name === shown);
  delete all.fabro;
  await keep("/api/fidlab", Buffer.from(JSON.stringify(all)), "application/json");
  const address = `/api/fidlab/experiment?name=${q(shown)}`;
  const experiment = await (await fetch(studio + address)).json();
  const asked = experiment.documents.request?.match(/\*\*Question\*\*[\s\S]+?(?=\n- \*\*|\n\n|$)/);
  experiment.documents = asked ? { request: asked[0] } : {};
  await keep(address, Buffer.from(JSON.stringify(experiment)), "application/json");
}
await visit(page);
await browser.close();

writeFileSync(`${out}/index.json`, `${JSON.stringify(index, null, 1)}\n`);
const EMAIL = "[\\w.+-]+@[\\w-]+\\.[a-z]{2,}";
const strings = [userInfo().username, hostname(), "/home/(?!demo/)", "/tmp/", EMAIL, "sk-ant-", "hf_\\w{20,}"];
const isPrivate = new RegExp(strings.join("|"), "gi");
const found = new Set();
for (const f of readdirSync(out)) {
  if (!/\.(json|txt)$/.test(f)) continue;
  for (const m of readFileSync(`${out}/${f}`, "utf8").match(isPrivate) ?? []) found.add(`${f}: ${m}`);
}
if (found.size) {
  rmSync(out, { recursive: true, force: true });
  console.error(`private strings found, ${published} left as it was:\n${[...found].join("\n")}`);
  process.exit(1);
}
rmSync(published, { recursive: true, force: true });
renameSync(out, published);
console.log(`${Object.keys(index).length} answers recorded in ${published}`);
