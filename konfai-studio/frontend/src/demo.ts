// SPDX-License-Identifier: Apache-2.0

// The demonstration the KonfAI site serves: this front, with every request answered from a recording
// (demo/record.mjs) instead of a Studio. Nothing runs and nothing is written. `npm run build:demo` builds it.

const DATA = new URL("../demo-data/", document.baseURI);
const REFUSAL = "This is a recorded demonstration: nothing runs here. Install KonfAI Studio to use it on your data.";
const index: Record<string, string> = await (await fetch(new URL("index.json", DATA))).json();

function recorded(u: URL): string | undefined {
  if (u.origin !== location.origin) return undefined;
  const file = index[`${u.pathname}?${[...u.searchParams].map(([k, v]) => `${k}=${v}`).sort().join("&")}`];
  return file && new URL(file, DATA).href;
}

const native = window.fetch.bind(window);
const refusal = (status: number) => Response.json({ detail: REFUSAL }, { status });

// The stream stays open as a Studio's does: when it ends the front reconnects and wipes its curves.
async function live(file: string, signal?: AbortSignal | null): Promise<Response> {
  const text = new TextEncoder();
  const frames = text.encode(`${await (await native(file)).text()}\n\n`); // the file's last frame ends here
  let ping = 0;
  return new Response(
    new ReadableStream({
      start(stream) {
        stream.enqueue(frames);
        ping = window.setInterval(() => stream.enqueue(text.encode('data: {"type": "ping"}\n\n')), 10_000);
        signal?.addEventListener("abort", () => {
          clearInterval(ping);
          stream.error(signal.reason);
        });
      },
      cancel: () => clearInterval(ping),
    }),
  );
}

window.fetch = async (input, init) => {
  const request = input instanceof Request ? input : null;
  const u = new URL(request ? request.url : String(input), location.href);
  if (u.origin !== location.origin || !/^\/(api|files)\//.test(u.pathname)) return native(input, init);
  if ((init?.method ?? request?.method ?? "GET").toUpperCase() !== "GET") return refusal(403);
  const file = recorded(u);
  if (!file) return refusal(404);
  const signal = init?.signal ?? request?.signal;
  if (u.pathname === "/api/live") return live(file, signal);
  const answer = await native(file, { signal });
  if (!file.endsWith(".bin") || !answer.body) return answer; // a volume, recorded compressed
  return new Response(answer.body.pipeThrough(new DecompressionStream("gzip")));
};

// An <img> asks the browser, not fetch: its address is swapped for the recorded file.
const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src")!;
Object.defineProperty(HTMLImageElement.prototype, "src", {
  ...src,
  set(value: string) {
    src.set!.call(this, recorded(new URL(value, location.href)) ?? value);
  },
});

const note = document.createElement("a");
note.href = new URL("../studio.html", DATA).href;
note.target = "_top";
note.textContent = "Recorded demonstration: nothing runs here";
note.style.cssText =
  "position:fixed;z-index:1000;top:0;left:50%;translate:-50%;padding:3px 12px;border-radius:0 0 10px 10px;" +
  "background:#1b2a4a;color:#fff;font:500 12px/1.4 system-ui,sans-serif;text-decoration:none;white-space:nowrap";
document.body.append(note);

await import("./main");

export {};
