// SPDX-License-Identifier: Apache-2.0
//
// Mounts one component of the app alone, with the props a test hands it: the real code, the real
// vite build, the API answered by the test's routes. `window.__mount(name, props)` re-renders in
// place, so a second call is a prop change and not a fresh mount.
import React, { Suspense, lazy, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Niivue } from "@niivue/niivue";
import App from "../src/App";
import FolderBrowser from "../src/FolderBrowser";
import RightPanel from "../src/RightPanel";
import { useJobStream, type JobStream } from "../src/useJobStream";
import { useJson } from "../src/useJson";
import "../src/styles.css";

const Viewer = lazy(() => import("../src/Viewer"));
// The last NiiVue instance attached, for a test that reads its crosshair.
const attach = Niivue.prototype.attachToCanvas;
Niivue.prototype.attachToCanvas = function (...args) {
  (window as any).__nv = this;
  return attach.apply(this, args);
};
const Deploy = lazy(() => import("../src/Deploy"));
const FidLab = lazy(() => import("../src/FidLab"));

function FolderPicker() {
  const [open, setOpen] = useState(false);
  const [picked, setPicked] = useState("");
  return <>
    <button onClick={() => setOpen(true)}>Browse folders</button>
    <button>Outside control</button>
    <output>{picked}</output>
    {open && <FolderBrowser start="/data" onClose={() => setOpen(false)} onPick={(path) => {
      setPicked(path);
      setOpen(false);
    }} />}
  </>;
}

// `pointed` is the assistant naming a volume: App answers its event with the path and a new nonce.
function PanelProbe({ stream, session = "S", pointed }: { stream: JobStream; session?: string; pointed?: { path: string; nonce: number } }) {
  const [path, setPath] = useState<string | null>(null);
  const [compare, setCompare] = useState<string | null>(null);
  const [asked, setAsked] = useState(""); // what a menu handed to the assistant
  useEffect(() => {
    if (pointed) setPath(pointed.path);
  }, [pointed?.nonce]);
  // A grid, as in the app: the panel takes the height it is given, not the height of what it holds.
  return <section className="right-panel" style={{ height: "100vh", display: "grid" }}>
    <RightPanel session={session} stream={stream} volumePath={path} volumeNonce={pointed?.nonce ?? 0} onVolumePathChange={setPath}
      comparePath={compare} onComparePathChange={(p) => setCompare(p || null)} onAsk={setAsked} />
    <output id="volumes" hidden>{JSON.stringify({ path, compare })}</output>
    <output id="asked" hidden>{asked}</output>
  </section>;
}

function JsonProbe({ url }: { url: string }) {
  const { data, loading, error } = useJson<unknown>(url, [url]);
  return <pre id="json">{JSON.stringify({ url, data, loading, error })}</pre>;
}

function StreamProbe({ session }: { session: string }) {
  const stream = useJobStream(session, 0);
  return <pre id="stream">{JSON.stringify({ status: stream.status, run: stream.run, lines: stream.lines.length })}</pre>;
}

const components: Record<string, (props: any) => React.ReactElement> = {
  PanelProbe: (props) => <PanelProbe {...props} />,
  App: () => <App />,
  FolderPicker: () => <FolderPicker />,
  Viewer: (props) => <Suspense><Viewer path={props.path ?? null} focus={props.focus} onPathChange={() => undefined} /></Suspense>,
  FolderBrowser: (props) => (
    <FolderBrowser
      start={props.start ?? ""}
      onPickFile={props.pickFile ? (p) => ((window as any).__picked = p) : undefined}
      onClose={() => ((window as any).__closed = ((window as any).__closed ?? 0) + 1)}
    />
  ),
  JsonProbe: (props) => <JsonProbe url={props.url} />,
  Deploy: (props) => <Suspense><Deploy app={{ ref: props.ref }} onClose={() => undefined} /></Suspense>,
  StreamProbe: (props) => <StreamProbe session={props.session} />,
  FidLab: () => <Suspense><FidLab /></Suspense>,
};

const root = createRoot(document.getElementById("root")!);
(window as any).__mount = (name: string, props: Record<string, unknown> = {}) => {
  root.render(React.createElement(components[name], props));
};
(window as any).__unmount = () => root.render(null);
