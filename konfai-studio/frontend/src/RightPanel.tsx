// SPDX-License-Identifier: Apache-2.0

import { Component, Suspense, useCallback, useEffect, useId, useRef, useState, type ReactNode } from "react";
import { lazyWithRetry } from "./lazy";

// The viewer (NiiVue) loads when first shown, not with the shell.
const Viewer = lazyWithRetry(() => import("./Viewer"));
const Scout = lazyWithRetry(() => import("./Scout"));
import type { Control, JobStream, LiveStatus, Point, RunFeed, Series } from "./useJobStream";
import type { Focus, PaneId } from "./Viewer";
import { Menu, MoreButton, asks, menuAt, useEscapeToClose, type MenuItem } from "./Menu";
import { getJson, postJson } from "./api";
import { useJson } from "./useJson";
import { isRunning, jobState } from "./status";
import { DotsIcon } from "./icons";
import { VOLUME_FILE_RE } from "./recorded.mjs";

// A render error in the feed must never blank the whole app: catch it, show a line, and retry when new
// data arrives (resetKey changes on each stream update).
class FeedBoundary extends Component<{ resetKey: unknown; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidUpdate(prev: { resetKey: unknown }) {
    if (this.state.failed && prev.resetKey !== this.props.resetKey) this.setState({ failed: false });
  }
  render() {
    if (this.state.failed) return <div className="feed-sub">A panel hit a display error: recovering…</div>;
    return this.props.children;
  }
}

function fmt(v: number | undefined): string {
  return typeof v === "number" ? v.toFixed(4) : ": ";
}

// The last segment names the metric ("PRED:SEG:Dice" -> "Dice"), unless it is an index: a bare number
// on its own titles a chart with nothing, so it keeps the metric it indexes ("PRED:SEG:Dice:1" -> "Dice:1").
function shortMetric(name: string): string {
  const parts = name.split(/[:/]/).filter(Boolean);
  const last = parts[parts.length - 1];
  if (last === undefined) return name;
  return parts.length > 1 && /^\d+$/.test(last) ? `${parts[parts.length - 2]}:${last}` : last;
}

// Wall-clock HH:MM:SS, when a feed item was last produced.
function fmtClock(ms: number): string {
  return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// A run's status at a glance: a spinner while it runs, a coloured dot once it settles (green done, red
// error): so "still going" never looks like "finished".
function StatusMark({ status }: { status: string }) {
  if (isRunning(status)) return <span className="rt-spin" title={status} />;
  return <span className={`rt-dot ${status}`} title={status} />;
}

// A compact y-axis tick label that stays readable across metric scales (losses ~1e-3, counts ~1e2).
function yTick(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}

const W = 320;
const H = 120;

// An interactive TensorBoard-style chart: hover for the value at a point, drag horizontally to zoom into
// an x-range, double-click to reset.
function ZoomChart({ series }: { series: Series }) {
  const [range, setRange] = useState<[number, number] | null>(null);
  const [hover, setHover] = useState<{ px: number; py: number; p: Point } | null>(null);
  const [sel, setSel] = useState<{ a: number; b: number } | null>(null);
  const ref = useRef<SVGSVGElement>(null);
  const VW = 1000;
  const VH = 420;
  const pts = series.points;
  const perCase = !(series.stage === "training" || series.stage === "validation"); // markers only: see MetricChart
  const xUnit = perCase ? "case" : "point";
  if (pts.length === 0) return null;
  const xs = pts.map((p) => p.x);
  const [xmin, xmax] = range ?? [Math.min(...xs), Math.max(...xs)];
  const vis = pts.filter((p) => p.x >= xmin && p.x <= xmax);
  const ys = (vis.length ? vis : pts).map((p) => p.y);
  const ymin = Math.min(...ys);
  const ymax = Math.max(...ys);
  const xr = xmax - xmin || 1;
  const yr = ymax - ymin || 1;
  const X = (x: number) => ((x - xmin) / xr) * VW;
  const Y = (y: number) => VH - ((y - ymin) / yr) * VH;
  const color = lineColor(series.label);
  const pxAt = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return ((e.clientX - r.left) / r.width) * VW;
  };
  const onMove = (e: React.MouseEvent) => {
    const xval = xmin + (pxAt(e) / VW) * xr;
    let near: Point | null = null;
    for (const p of vis) if (!near || Math.abs(p.x - xval) < Math.abs(near.x - xval)) near = p;
    setHover(near ? { px: X(near.x), py: Y(near.y), p: near } : null);
    if (sel) setSel({ ...sel, b: pxAt(e) });
  };
  const onUp = () => {
    if (sel && Math.abs(sel.b - sel.a) > 12) {
      setRange([xmin + (Math.min(sel.a, sel.b) / VW) * xr, xmin + (Math.max(sel.a, sel.b) / VW) * xr]);
    }
    setSel(null);
  };
  const line = vis.map((p) => `${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(" ");
  return (
    <div className="zoomchart">
      <svg
        ref={ref}
        className="zoom-svg"
        viewBox={`0 0 ${VW} ${VH}`}
        preserveAspectRatio="none"
        onMouseMove={onMove}
        onMouseDown={(e) => setSel({ a: pxAt(e), b: pxAt(e) })}
        onMouseUp={onUp}
        onMouseLeave={() => {
          setHover(null);
          setSel(null);
        }}
        onDoubleClick={() => setRange(null)}
      >
        {[0.25, 0.5, 0.75].map((f) => (
          <line key={f} className="grid" x1="0" x2={VW} y1={VH * f} y2={VH * f} vectorEffect="non-scaling-stroke" />
        ))}
        {!perCase && (
          <polyline className="line" points={line} vectorEffect="non-scaling-stroke" style={{ stroke: color }} />
        )}
        {(perCase || vis.length <= 80) &&
          vis.map((p, i) => <circle key={i} cx={X(p.x)} cy={Y(p.y)} r="3" style={{ fill: color }} vectorEffect="non-scaling-stroke" />)}
        {sel && <rect className="zoom-sel" x={Math.min(sel.a, sel.b)} y="0" width={Math.abs(sel.b - sel.a)} height={VH} />}
        {hover && <line className="zoom-cross" x1={hover.px} x2={hover.px} y1="0" y2={VH} vectorEffect="non-scaling-stroke" />}
        {hover && <circle cx={hover.px} cy={hover.py} r="5" style={{ fill: color }} vectorEffect="non-scaling-stroke" />}
      </svg>
      <span className="zoom-yhi">{yTick(ymax)}</span>
      <span className="zoom-ylo">{yTick(ymin)}</span>
      {hover && (
        <div className="zoom-tip" style={{ left: `${(hover.px / VW) * 100}%`, top: `${(hover.py / VH) * 100}%` }}>
          {xUnit} {hover.p.x} · <b>{hover.p.y.toFixed(5)}</b>
        </div>
      )}
      <div className="zoom-hint">{range ? "double-click to reset" : "drag to zoom · hover for values"}</div>
    </div>
  );
}

// Click a chart → zoom it: an interactive, TensorBoard-style view of the same live curve.
function CurveZoom({ id, series, runName, onClose }: { id: string; series: Series; runName: string; onClose: () => void }) {
  useEscapeToClose(onClose);
  return (
    <div className="lightbox" onClick={onClose}>
      <div className="curve-zoom" onClick={(e) => e.stopPropagation()}>
        <div className="curve-zoom-head">
          <span>
            {id} · {series.label} · <span className="dim">{runName}</span>
          </span>
          <button onClick={onClose}>✕</button>
        </div>
        <ZoomChart series={series} />
      </div>
    </div>
  );
}

type Preview = { label: string; steps: number[]; step: number };

// One output montage with its step history: the latest by default, a slider to scrub back. Frames are
// fetched lazily per step (never inlined), so a long history stays cheap.
function SampleRow({ session, base, type, label, steps, onOpen }: { session: string; base: string; type: string; label: string; steps: number[]; onOpen: (url: string) => void }) {
  const [sel, setSel] = useState<number | null>(null); // null = follow the latest step as new ones arrive
  const idx = sel == null ? steps.length - 1 : Math.min(sel, steps.length - 1);
  const step = steps[idx];
  const src = `/api/preview_image?session=${encodeURIComponent(session)}&base=${encodeURIComponent(base)}&tag=${encodeURIComponent(label)}&step=${step}`;
  return (
    <div className="sample-row">
      <div className="sample-row-head">
        <span className="sample-type">{type}</span>
        <span className="sample-step">
          step {step}
          {sel == null && steps.length > 1 && <span className="sample-live"> · live</span>}
        </span>
      </div>
      <button className="sample-big" onClick={() => onOpen(src)} title={`${label} · step ${step}: click to enlarge`}>
        <img src={src} alt={label} />
      </button>
      {steps.length > 1 && (
        <input
          className="sample-slider"
          type="range"
          min={0}
          max={steps.length - 1}
          value={idx}
          onChange={(e) => setSel(Number(e.target.value) === steps.length - 1 ? null : Number(e.target.value))}
          title="Scrub the step history"
        />
      )}
    </div>
  );
}

function LoadError({ label, error, onRetry }: { label: string; error: string; onRetry: () => void }) {
  return (
    <div className="feed-sub" role="alert">
      Could not load {label}: {error}.{" "}
      <button className="tb-link" onClick={onRetry}>
        Retry
      </button>
    </div>
  );
}

// Thumbnails of what the model is producing (TensorBoard image summaries). Click enlarges.
function Samples({
  session,
  base,
  refresh,
  onOpen,
}: {
  session: string;
  base: string;
  refresh: number;
  onOpen: (url: string) => void;
}) {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setTick((t) => t + 1), 12000); // konfai writes sample images mid-run: pick them up as they land
    return () => window.clearInterval(id);
  }, []);
  const { data, error } = useJson<{ previews?: Preview[] }>(
    `/api/previews?session=${encodeURIComponent(session)}&base=${encodeURIComponent(base)}`,
    [session, base, refresh, tick],
  );
  const previews = data?.previews ?? [];

  if (error) return <LoadError label="model samples" error={error} onRetry={() => setTick((t) => t + 1)} />;
  if (previews.length === 0) return null;
  // One card per phase (Training / Validation), each assembling its outputs as labelled rows (CT, MR,
  // Head.Tanh) with a step-history slider. The montage's own tag becomes the row label; phase the card.
  const byPhase = new Map<string, { type: string; label: string; steps: number[] }[]>();
  for (const p of previews) {
    const [phase, ...rest] = p.label.split("/");
    const row = { type: rest.join("/") || phase, label: p.label, steps: p.steps };
    (byPhase.get(phase) ?? byPhase.set(phase, []).get(phase)!).push(row);
  }
  const phases = [...byPhase.entries()].sort(([a], [b]) => (/valid/i.test(a) ? 1 : 0) - (/valid/i.test(b) ? 1 : 0));
  return (
    <section className="feed-sec">
      <div className="feed-label">Samples · model outputs</div>
      <div className="sample-cards">
        {phases.map(([phase, rows]) => (
          <div key={phase} className="sample-card">
            <div className="sample-card-head">
              <span className={`stage ${/valid/i.test(phase) ? "validation" : "training"}`}>{phase}</span>
            </div>
            <div className="sample-figure">
              {rows
                .sort((a, b) => a.type.localeCompare(b.type))
                .map((r) => (
                  <SampleRow key={r.label} session={session} base={base} type={r.type} label={r.label} steps={r.steps} onOpen={onOpen} />
                ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

type EvalMetric = {
  name: string;
  direction?: string;
  mean?: number;
  std?: number;
  min?: number;
  "50pc"?: number;
  max?: number;
};
type EvalCase = { case: string; values: Record<string, number> };
type EvalRun = {
  run: string;
  split: string;
  metrics: EvalMetric[];
  cases: number;
  case_metrics: string[];
  case_rows: EvalCase[];
};

// What a Scout request tells before it is sent: the assistant reads with the model of this machine when it can,
// and a hosted one is the user's decision, taken in the conversation.
const SCOUT_HINT = "Scout shows images of the case to a vision model: its own on this machine, or a hosted one only if you agree";

// A run's cases, worst first by its first metric that says which way is better: the ones to open lead.
function worstFirst(r: EvalRun): EvalCase[] | null {
  const by = r.metrics.find((m) => m.direction && r.case_metrics.includes(m.name));
  if (!by || r.case_rows.length < 2) return null;
  const sign = by.direction === "max" ? 1 : -1;
  const at = (c: EvalCase) => (Number.isFinite(c.values[by.name]) ? sign * c.values[by.name] : -Infinity);
  return [...r.case_rows].sort((a, b) => at(a) - at(b));
}

function EvaluationView({
  session,
  refresh,
  hideWhenEmpty,
  onHasData,
  onOpenCase,
  onCaseMenu,
}: {
  session: string;
  refresh: number;
  hideWhenEmpty: boolean;
  onHasData?: (has: boolean) => void;
  onOpenCase?: (run: string, caseName: string) => void;
  onCaseMenu: (e: React.MouseEvent, run: string, caseName: string) => void;
}) {
  const [retry, setRetry] = useState(0);
  const { data, loading, error } = useJson<{ runs?: EvalRun[] }>(
    `/api/evaluations?session=${encodeURIComponent(session)}`,
    [session, refresh, retry],
  );
  const runs: EvalRun[] = data?.runs ?? [];
  const worst = new Map(runs.map((r) => [r, worstFirst(r)]));
  const loaded = !loading;
  useEffect(() => {
    if (loading || !data) return; // report only on a real load, never on the error path
    onHasData?.((data.runs ?? []).length > 0);
  }, [loading, data, onHasData]);

  if (error) return <LoadError label="evaluation scores" error={error} onRetry={() => setRetry((n) => n + 1)} />;
  if (runs.length === 0) {
    if (hideWhenEmpty || !loaded) return null;
    return <div className="empty">no evaluation yet: run an evaluation and its scores will appear here.</div>;
  }

  return (
    <div className="evals">
      {runs.map((r, i) => (
        <div key={`${r.run}-${r.split}-${i}`} className="evrun">
          <div className="evrun-head">
            <span className="evname" title={r.run}>
              {r.run}
            </span>
            <span className="evsplit">{r.split}</span>
            <span className="evcases">
              {r.cases} case{r.cases === 1 ? "" : "s"}
            </span>
          </div>
          <table className="evtable">
            <thead>
              <tr>
                <th>metric</th>
                <th>mean</th>
                <th>std</th>
                <th>min</th>
                <th>median</th>
                <th>max</th>
              </tr>
            </thead>
            <tbody>
              {r.metrics.map((m) => (
                <tr key={m.name} title={m.name}>
                  <td className="evm">
                    {shortMetric(m.name)}
                    {m.direction === "max" && <span className="dir up">↑</span>}
                    {m.direction === "min" && <span className="dir down">↓</span>}
                  </td>
                  <td className="num strong">{fmt(m.mean)}</td>
                  <td className="num">{fmt(m.std)}</td>
                  <td className="num">{fmt(m.min)}</td>
                  <td className="num">{fmt(m["50pc"])}</td>
                  <td className="num">{fmt(m.max)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {r.case_rows.length > 0 && (
            <details className="evcase-wrap">
              <summary>
                Per case{" "}
                <span className="dim">
                  ({r.case_rows.length}
                  {worst.get(r) && ", worst first"})
                </span>
              </summary>
              <div className="evcase-scroll">
                <table className="evtable cases">
                  <thead>
                    <tr>
                      <th>case</th>
                      {r.case_metrics.map((m) => (
                        <th key={m} title={m}>
                          {shortMetric(m)}
                        </th>
                      ))}
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {(worst.get(r) ?? r.case_rows).map((c) => (
                      <tr
                        key={c.case}
                        className={onOpenCase ? "case-row" : undefined}
                        onClick={onOpenCase ? () => onOpenCase(r.run, c.case) : undefined}
                        onContextMenu={(e) => onCaseMenu(e, r.run, c.case)}
                        title={onOpenCase ? "Open this case's prediction" : c.case}
                      >
                        <td className="evcase" title={c.case}>
                          {c.case}
                        </td>
                        {r.case_metrics.map((m) => (
                          <td key={m} className="num">
                            {fmt(c.values[m])}
                          </td>
                        ))}
                        <td className="row-more">
                          <MoreButton label={`Actions on ${c.case}`} size={14} onOpen={(e) => onCaseMenu(e, r.run, c.case)} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      ))}
    </div>
  );
}

type ExpInfo = {
  checkpoints: string[];
  predictions: string[];
  jobs: { run?: string; kind?: string; status?: string }[];
  dataset?: string;
};
type Listing = { root: string; dirs: string[]; files: { name: string; size?: number }[] };


function fmtSize(b?: number): string {
  if (b == null) return "";
  if (b < 1024) return `${b} B`;
  if (b < 1048576) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1073741824) return `${(b / 1048576).toFixed(1)} MB`;
  return `${(b / 1073741824).toFixed(2)} GB`;
}

// One directory node, listed lazily on expand. `list` abstracts where it reads from: the jailed
// experiment workspace or the (read-only) dataset folder outside it.
function DirNode({
  list,
  rel,
  name,
  depth,
  sel,
  focusRel,
  refreshKey,
  onFile,
  onMenu,
}: {
  list: (rel: string) => Promise<Listing>;
  rel: string;
  name: string;
  depth: number;
  sel: string;
  focusRel: string;
  refreshKey: number;
  onFile: (rel: string, abs: string) => void;
  onMenu: (e: React.MouseEvent, rel: string, abs: string) => void;
}) {
  const [open, setOpen] = useState(depth === 0);
  const [ls, setLs] = useState<Listing | null>(null);

  // Re-lists on open, and again whenever refreshKey bumps (a running job wrote new files).
  useEffect(() => {
    if (!open) return;
    list(rel)
      .then(setLs)
      .catch(() => setLs({ root: "", dirs: [], files: [] }));
  }, [open, rel, list, refreshKey]);

  // Auto-expand along the path to the focused volume so it reveals itself in the tree.
  useEffect(() => {
    if (focusRel && !open && (rel === "" || focusRel === rel || focusRel.startsWith(rel + "/"))) setOpen(true);
  }, [focusRel, open, rel]);

  return (
    <div className="tnode">
      {depth > 0 && (
        <button className="trow dir" style={{ paddingLeft: depth * 14 }} onClick={() => setOpen((o) => !o)}>
          <span className="tarrow">{open ? "▾" : "▸"}</span> {name}
        </button>
      )}
      {open &&
        ls &&
        ls.dirs.map((d) => (
          <DirNode
            key={d}
            list={list}
            rel={rel ? `${rel}/${d}` : d}
            name={d}
            depth={depth + 1}
            sel={sel}
            focusRel={focusRel}
            refreshKey={refreshKey}
            onFile={onFile}
            onMenu={onMenu}
          />
        ))}
      {open &&
        ls &&
        ls.files.map((f) => {
          const frel = rel ? `${rel}/${f.name}` : f.name;
          const volume = VOLUME_FILE_RE.test(f.name);
          return (
            <button
              key={f.name}
              className={sel === frel || focusRel === frel ? "trow file on" : volume ? "trow file vol" : "trow file"}
              style={{ paddingLeft: (depth + 1) * 14 }}
              onClick={() => onFile(frel, `${ls.root}/${frel}`)}
              onContextMenu={(e) => onMenu(e, frel, `${ls.root}/${frel}`)}
              title={volume ? `${frel}: click to open (or fill the compare pane when Compare is on)` : frel}
            >
              <span className="tf-name">{f.name}</span>
              <span className="tf-size">{fmtSize(f.size)}</span>
              {/* For the pointer and for touch; the row's name stays its file, and its menu key opens the same menu. */}
              <span
                className="row-more"
                aria-hidden="true"
                onClick={(e) => {
                  e.stopPropagation();
                  onMenu(e, frel, `${ls.root}/${frel}`);
                }}
              >
                <DotsIcon size={14} />
              </span>
            </button>
          );
        })}
    </div>
  );
}

// The whole experiment folder (configs, dataset, checkpoints, predictions, statistics), as a lazy
// tree, with one adaptive content pane: YAML/text opens in the editor (atomic jailed save for .yml),
// a volume opens inline in NiiVue. No separate Viewer tab: the file's type decides how it's shown.
function ExperimentView({
  session,
  volumePath,
  volumeNonce,
  onVolumePathChange,
  refresh,
  dataset: picked,
  live,
  visible,
  focusDir,
  focusOpen,
  comparePath,
  onComparePathChange,
  focus,
  onAsk,
  onMenu,
}: {
  session: string;
  volumePath: string | null;
  volumeNonce?: number; // bumps each time the assistant points at a volume, the one on screen included
  onVolumePathChange: (p: string) => void;
  focus?: Focus | null; // a Scout observation to put the crosshair on
  refresh?: number;
  dataset?: string; // re-read the experiment when one is picked: it mounts the input tree and a chip
  live?: boolean;
  visible?: boolean; // the Workspace pane is on screen: keep its tree fresh even with no job running
  focusDir?: string; // a workspace dir to reveal/expand in the tree (from a run's "Browse files")
  focusOpen?: string; // what to auto-open there: "config" | "volume" | "metric" | "first"
  comparePath?: string | null;
  onComparePathChange?: (p: string) => void;
  onAsk?: (text: string) => void; // absent while the assistant works
  onMenu: (e: React.MouseEvent, items: MenuItem[]) => void;
}) {
  const [info, setInfo] = useState<ExpInfo | null>(null);
  const [refreshKey, setRefreshKey] = useState(0); // bumped to re-list open dirs (job writing files)
  const [sel, setSel] = useState("");
  const [doc, setDoc] = useState<{ name: string; content: string; editable: boolean } | null>(null);
  const [draft, setDraft] = useState("");
  const [dirty, setDirty] = useState(false);
  // The editor's text now, and which read it holds: a read or a save answers only if none came after.
  const editing = useRef({ draft: "", seq: 0 });
  editing.current.draft = draft;
  const [stale, setStale] = useState(false); // the open file changed on disk; saving over it was refused
  const [note, setNote] = useState("");
  const [treeKey, setTreeKey] = useState(0);
  const [showVolume, setShowVolume] = useState(false);
  const [viewerMounted, setViewerMounted] = useState(false);
  const [compareMode, setCompareMode] = useState(false); // when on, the viewer shows two panes
  const [compareTarget, setCompareTarget] = useState<PaneId>("b"); // the pane a tree volume fills
  const viewerRequested = showVolume && visible !== false;
  useEffect(() => {
    if (viewerRequested) setViewerMounted(true);
  }, [viewerRequested]);

  // The chat can ask for a comparison ("show me the sCT next to the real CT"): a second volume arriving
  // opens the compare pane by itself, rather than being loaded into a view nobody switched on.
  useEffect(() => {
    if (comparePath) {
      setCompareMode(true);
      setCompareTarget("b");
      setShowVolume(true);
    }
  }, [comparePath]);
  const [root, setRoot] = useState(""); // absolute workspace root, learned from the tree

  const dataset = info?.dataset || "";

  // List one directory of the workspace (jailed) or of the dataset folder (read-only, outside it).
  const wsList = useCallback(
    (rel: string): Promise<Listing> =>
      fetch(`/api/experiment/ls?session=${encodeURIComponent(session)}&path=${encodeURIComponent(rel)}`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error("ls failed"))))
        .then((d: Listing) => {
          if (d.root) setRoot(d.root);
          return d;
        }),
    [session],
  );
  const dsList = useCallback(
    (rel: string): Promise<Listing> =>
      fetch(`/api/browse?path=${encodeURIComponent(rel ? `${dataset}/${rel}` : dataset)}`)
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error("browse failed"))))
        .then((d: { dirs?: string[]; files?: string[] }) => ({
          root: dataset,
          dirs: d.dirs ?? [],
          files: (d.files ?? []).map((n) => ({ name: n })),
        })),
    [dataset],
  );

  // The focused volume, made relative to whichever tree it lives under, that tree auto-expands to it.
  const relTo = (base: string) =>
    base && volumePath && volumePath.startsWith(base + "/") ? volumePath.slice(base.length + 1) : "";
  const wsFocus = relTo(root);
  const dsFocus = relTo(dataset);

  useEffect(() => {
    setInfo(null);
    setSel("");
    setDoc(null);
    setDirty(false);
    setNote("");
    setShowVolume(false);
    setTreeKey((k) => k + 1); // fresh tree per task
    getJson(`/api/experiment?session=${encodeURIComponent(session)}`)
      .then(setInfo)
      .catch(() => setInfo(null));
  }, [session]);

  // Refresh the overview + re-list open dirs when a job milestone fires or a live tick elapses, so
  // new checkpoints / statistics / logs appear in the tree without collapsing it. Picking a dataset
  // counts: it is what mounts the input tree beside the workspace, and the overview names it.
  useEffect(() => {
    if (refresh === undefined && !picked) return;
    setRefreshKey((k) => k + 1);
    getJson(`/api/experiment?session=${encodeURIComponent(session)}`)
      .then(setInfo)
      .catch(() => {});
  }, [refresh, picked, session]);

  useEffect(() => {
    // Not only while a job runs: the agent writes configs and code between jobs (a turn's
    // write_session_file), and a tree that only refreshes on job life left those files invisible
    // for minutes. Listing a local directory every 4s while the pane is on screen costs nothing.
    if (!live && !visible) return;
    const id = setInterval(() => setRefreshKey((k) => k + 1), 4000);
    return () => clearInterval(id);
  }, [live, visible]);

  // A volume becoming focused (tree click routes through onVolumePathChange, or the agent loads one)
  // brings the inline viewer forward.
  useEffect(() => {
    if (volumePath) setShowVolume(true);
  }, [volumePath, volumeNonce]);

  // "Browse files" from a run tab: reveal the run's folder and auto-open its key artifact (a config in the
  // editor, a prediction volume in NiiVue, Metric_TRAIN.json in the editor) routed through openFile.
  useEffect(() => {
    if (!focusDir) return;
    let alive = true;
    const pick = (files: { name: string }[]) => {
      if (focusOpen === "config")
        return files.find((f) => /config.*\.ya?ml$/i.test(f.name)) ?? files.find((f) => /\.ya?ml$/i.test(f.name));
      if (focusOpen === "volume") return files.find((f) => VOLUME_FILE_RE.test(f.name));
      if (focusOpen === "metric")
        return files.find((f) => /metric_train\.json$/i.test(f.name)) ?? files.find((f) => /^metric_.*\.json$/i.test(f.name));
      return files[0];
    };
    const find = async (rel: string, depth = 0): Promise<{ rel: string; abs: string } | null> => {
      if (depth > 4) return null;
      const listing = await wsList(rel).catch(() => null);
      if (!listing) return null;
      const hit = pick(listing.files);
      if (hit) {
        const frel = rel ? `${rel}/${hit.name}` : hit.name;
        return { rel: frel, abs: `${listing.root}/${frel}` };
      }
      for (const sub of listing.dirs) {
        const found = await find(rel ? `${rel}/${sub}` : sub, depth + 1);
        if (found) return found;
      }
      return null;
    };
    find(focusDir).then((target) => alive && target && openFile(target.rel, target.abs));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusDir, focusOpen]);

  function load(rel: string) {
    setNote("");
    setStale(false);
    setDoc(null); // no save may target the file still shown while another one loads
    const seq = ++editing.current.seq;
    fetch(`/api/experiment/file?session=${encodeURIComponent(session)}&path=${encodeURIComponent(rel)}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error("unreadable file"))))
      .then((d) => {
        if (editing.current.seq !== seq) return; // another read was asked for meanwhile
        setDoc(d);
        setDraft(d.content);
        setDirty(false);
      })
      .catch((e) => setNote(String(e.message || e)));
  }

  function openFile(rel: string, abs: string) {
    if (VOLUME_FILE_RE.test(rel)) {
      setSel(rel);
      setDoc(null);
      setShowVolume(true); // re-selecting the same volume must still show it (prop wouldn't change)
      // Comparing, the click fills the target pane (the one last clicked); otherwise it opens the primary.
      if (compareMode && compareTarget === "b") onComparePathChange?.(abs);
      else onVolumePathChange(abs);
      return;
    }
    if (abs === `${dataset}/${rel}`) {
      // The server reads text from the experiment's folder alone, where the same name is another file.
      setShowVolume(false);
      setNote(`Only volumes open from the dataset: ${rel}`);
      return;
    }
    if (dirty && !window.confirm("Discard unsaved changes to this file?")) return;
    setSel(rel);
    setShowVolume(false);
    load(rel);
  }

  // What can be done to a file of the tree: what a click does, the pair for the viewer, what the assistant does.
  function fileMenu(e: React.MouseEvent, rel: string, abs: string) {
    onMenu(e, [
      { label: "Open", run: () => openFile(rel, abs) },
      ...(VOLUME_FILE_RE.test(rel)
        ? [
            {
              label: "Open beside the current volume",
              disabled: volumePath && volumePath !== abs ? undefined : "Open another volume first",
              run: () => {
                setShowVolume(true);
                onComparePathChange?.(abs); // the compare pane opens itself on its volume
              },
            },
            asks(onAsk, "Inspect with Scout", `Inspect this result with Scout: ${abs}`, SCOUT_HINT),
          ]
        : [asks(onAsk, "Ask the assistant about it", `Read ${abs} and tell me what it says about this experiment.`)]),
    ]);
  }

  // The agent and every workflow write configs too, so the save carries the text the editor opened and
  // the server refuses it when the file no longer holds it. Reload is then the only honest way forward.
  async function save() {
    if (!doc) return;
    setNote("saving…");
    const seq = editing.current.seq;
    const sent = draft;
    const r = await fetch("/api/config/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session, name: doc.name, content: sent, base: doc.content }),
    }).catch(() => null);
    if (editing.current.seq !== seq) return; // a file was (re)opened meanwhile
    if (r?.ok) {
      // Only the text sent is saved: an edit typed meanwhile stays unsaved.
      const clean = editing.current.draft === sent;
      setDoc((d) => (d ? { ...d, content: sent } : d));
      setDirty(!clean);
      setNote(clean ? "saved ✓" : "saved; newer edits are not");
      return;
    }
    const detail = r ? await r.json().then((e) => e.detail).catch(() => "") : "";
    setStale(r?.status === 409);
    setNote(detail || "save failed");
  }

  return (
    <div className="expview">
      {info && (
        <div className="exp-over">
          <span className="exp-chip" title={info.checkpoints.join("\n") || "no checkpoints"}>
            <b>{info.checkpoints.length}</b> checkpoint{info.checkpoints.length === 1 ? "" : "s"}
          </span>
          <span className="exp-chip" title={info.predictions.join("\n") || "no predictions"}>
            <b>{info.predictions.length}</b> prediction{info.predictions.length === 1 ? "" : "s"}
          </span>
          <span className="exp-chip" title={info.jobs.map((j) => `${j.kind} · ${j.run ?? "?"} · ${j.status}`).join("\n") || "no jobs"}>
            <b>{info.jobs.length}</b> job{info.jobs.length === 1 ? "" : "s"}
          </span>
          {info.jobs[0] && (
            <span className={`exp-chip st ${info.jobs[0].status}`}>
              latest: {info.jobs[0].kind} · {info.jobs[0].status}
            </span>
          )}
          {dataset && (
            <span className="exp-chip" title={dataset}>
              dataset: {dataset.split("/").pop()}
            </span>
          )}
        </div>
      )}
      <div className="cfg">
        <div className="tree" key={treeKey}>
          <div className="tree-mount-label">Workspace</div>
          <DirNode
            list={wsList}
            rel=""
            name=""
            depth={0}
            sel={sel}
            focusRel={focusDir || wsFocus}
            refreshKey={refreshKey}
            onFile={openFile}
            onMenu={fileMenu}
          />
          {dataset && (
            <>
              <div className="tree-mount-label">Dataset · input (read-only)</div>
              <DirNode
                list={dsList}
                rel=""
                name=""
                depth={0}
                sel={sel}
                focusRel={dsFocus}
                refreshKey={0}
                onFile={openFile}
                onMenu={fileMenu}
              />
            </>
          )}
        </div>
        <div className="cfg-content">
          {/* Load NiiVue on the first visible volume request, then keep it across selections. */}
          {(viewerRequested || viewerMounted) && (
            <div className={showVolume ? "exp-viewer" : "exp-viewer hidden"}>
              <Suspense fallback={<div className="v-failed">Loading the viewer…</div>}>
                <Viewer
                  path={volumePath}
                  focus={focus}
                  onPathChange={onVolumePathChange}
                  comparePath={comparePath}
                  onComparePathChange={onComparePathChange}
                  compareMode={compareMode}
                  onCompareModeChange={(on) => {
                    setCompareMode(on);
                    setCompareTarget("b"); // a fresh compare starts by filling its empty second pane
                    if (!on) onComparePathChange?.(""); // leaving compare drops the second volume
                  }}
                  compareTarget={compareTarget}
                  onCompareTargetChange={setCompareTarget}
                  scout={asks(
                    onAsk,
                    "Scout",
                    `Inspect with Scout what the viewer shows: ${[volumePath, compareMode && comparePath].filter(Boolean).join(" beside ")}`,
                    SCOUT_HINT,
                  )}
                />
              </Suspense>
            </div>
          )}
          {!showVolume && doc && (
            <div className="cfg-edit">
              <textarea
                className="cfg-body edit"
                value={draft}
                readOnly={!doc.editable}
                spellCheck={false}
                onChange={(e) => {
                  setDraft(e.target.value);
                  setDirty(true);
                  setNote("");
                }}
              />
              <div className="cfg-bar">
                <span className="cfg-note">
                  {note || (dirty ? "unsaved changes" : doc.editable ? doc.name : `${doc.name} · read-only`)}
                </span>
                {stale && (
                  <button
                    className="cfg-save"
                    onClick={() => (!dirty || window.confirm("Discard your edits and read the file again?")) && load(sel)}
                  >
                    Reload
                  </button>
                )}
                {doc.editable && (
                  <button className="cfg-save" onClick={save} disabled={!dirty}>
                    Save
                  </button>
                )}
              </div>
            </div>
          )}
          {!showVolume && !doc && (
            <div className="cfg-empty">
              {note || "Browse the experiment folder. YAML and text open here to read/edit, volumes open inline in NiiVue."}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// Validation reads orange, everything else blue, so a metric's train/val lines are told apart at a
// glance (the one comparison that matters on a training chart).
// The workflow order runs happen in: drives the sub-tab order (train first, evaluation last).
const KIND_ORDER: Record<string, number> = { train: 0, finetune: 1, prediction: 2, uncertainty: 3, evaluation: 4, transform: 5 };

// Delete removes `<root>/<run>` at the session root. An app run lives in its own trial subtree, where
// that path names a DIFFERENT run that happens to share its name, so it is not offered there.
const SESSION_ROOTS = ["Statistics", "Predictions", "Evaluations", "Uncertainties", "Transforms"];
const deletable = (base: string) => SESSION_ROOTS.includes(base.split("/")[0]);

const TRAIN = "var(--blue)";
const VALIDATION = "var(--working)";
function lineColor(label: string): string {
  return /valid/i.test(label) ? VALIDATION : TRAIN;
}

// The metric name a series key belongs to (its chart identity): the last token of the part after the line
// label, so "Training/UNetpp5:MAE" and "Validation/UNetpp5:MAE" share the "MAE" chart.
function chartId(key: string, lineLabel: string): string {
  return shortMetric(key.slice(lineLabel.length + 1)) || key;
}

type ChartLine = { key: string; label: string; points: Point[] };

// One metric for one phase, TensorBoard-style: a continuous curve, one point per line of the log (training
// blue, validation orange markers). Train and validation are separate cards, so each is clearly its own
// curve. Click → the full TB history (which overlays every tag matching the metric).
function MetricChart({
  id,
  lines,
  phase,
  stage,
  at,
  marks,
  onExpand,
}: {
  id: string;
  lines: ChartLine[];
  phase?: string;
  stage?: string;
  at?: number;
  marks?: { x: number; title: string }[]; // where a live change took effect, on this chart's own axis
  onExpand?: (metric: string) => void;
}) {
  const all = lines.flatMap((l) => l.points);
  if (all.length === 0) return null;
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => p.y);
  const xmin = Math.min(...xs);
  const xr = Math.max(...xs) - xmin || 1;
  const ymin = Math.min(...ys);
  const ymax = Math.max(...ys);
  const yr = ymax - ymin || 1;
  const alone = Math.max(...xs) === xmin; // one case measured: centre it rather than pin it to the left edge
  const px = (p: Point) => (alone ? W / 2 : ((p.x - xmin) / xr) * W).toFixed(1);
  const py = (p: Point) => (H - ((p.y - ymin) / yr) * H).toFixed(1);
  const gid = "grad_" + id.replace(/[^a-z0-9]/gi, "");
  // Evaluation and prediction advance one point per case, not per training iteration: label the axis so.
  const perCase = !(stage === "training" || stage === "validation");
  const xUnit = perCase ? "case" : "point";
  return (
    <div
      className={onExpand ? "mcard clickable" : "mcard"}
      onClick={onExpand ? () => onExpand(id) : undefined}
      title={onExpand ? "Click to zoom the curve" : undefined}
    >
      <div className="mcard-head">
        <span className="mk-wrap">
          <span className="mk" title={id}>
            {id}
          </span>
          {phase && <span className={`stage ${/valid/i.test(phase) ? "validation" : "training"}`}>{phase}</span>}
        </span>
        <span className="legend">
          {lines.map((l) => {
            const last = l.points[l.points.length - 1];
            return (
              <span key={l.key} className="leg" style={{ color: lineColor(l.label) }} title={l.label}>
                {last ? last.y.toFixed(4) : ": "}
              </span>
            );
          })}
        </span>
      </div>
      <div className="chart">
        <svg className="mspark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
          <defs>
            <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
              {/* a CSS property, not the attribute, which would not resolve the variable */}
              <stop offset="0%" style={{ stopColor: TRAIN }} stopOpacity="0.24" />
              <stop offset="100%" style={{ stopColor: TRAIN }} stopOpacity="0" />
            </linearGradient>
          </defs>
          <rect className="plot" x="0" y="0" width={W} height={H} />
          {[0.25, 0.5, 0.75].map((f) => (
            <line key={f} className="grid" x1="0" x2={W} y1={H * f} y2={H * f} />
          ))}
          {(marks ?? [])
            .filter((m) => !alone && m.x >= xmin && m.x <= xmin + xr)
            .map((m, i) => (
              <line key={i} className="mark" x1={px({ x: m.x, y: 0 })} x2={px({ x: m.x, y: 0 })} y1="0" y2={H} vectorEffect="non-scaling-stroke">
                <title>{m.title}</title>
              </line>
            ))}
          {lines.map((l) => {
            if (l.points.length === 0) return null;
            const pts = l.points.map((p) => `${px(p)},${py(p)}`).join(" ");
            const color = lineColor(l.label);
            // A case is not a step in a series. Which cases reach the log is decided by the progress
            // bar's own flushing (a four-case evaluation logs the first and the last), and cases have no
            // order anyway, so a line between them draws a trend across cases nobody measured. Per case:
            // markers only. The complete per-case values are in the evaluation table, from the metric file.
            const sparse = perCase || l.points.length <= 32; // dots when few; a dense curve stays a clean line
            const last = l.points[l.points.length - 1];
            return (
              <g key={l.key} style={{ color }}>
                {!perCase && color === TRAIN && (
                  <polyline className="area" points={`${pts} ${W},${H} 0,${H}`} fill={`url(#${gid})`} />
                )}
                {!perCase && (
                  <polyline className="line" points={pts} vectorEffect="non-scaling-stroke" style={{ stroke: color }} />
                )}
                {sparse && l.points.map((p, i) => <circle key={i} className="mk-dot" cx={px(p)} cy={py(p)} r="2.4" style={{ fill: color }} />)}
                <circle className="dot" cx={px(last)} cy={py(last)} r="3.2" vectorEffect="non-scaling-stroke" style={{ fill: color }} />
              </g>
            );
          })}
        </svg>
        {/* One point, or a metric that never moved: a scale needs two ends to mean anything, and three
            copies of the same number is not a scale. Keep the value alone. */}
        {ymax !== ymin && <span className="yhi">{yTick(ymax)}</span>}
        <span className="ymid">{yTick((ymax + ymin) / 2)}</span>
        {ymax !== ymin && <span className="ylo">{yTick(ymin)}</span>}
      </div>
      <div className="mcard-foot">
        <span className="mstep">
          {xUnit} {Math.max(...xs)}
        </span>
        {at ? <span className="mtime">{fmtClock(at)}</span> : null}
      </div>
    </div>
  );
}

// The tail of a run's console, scrolled to its end. A traceback's last line is the one that names the
// cause, and anchored at the top the box showed the framework's inner frames and clipped it.
function ConsoleTail({ lines, failed }: { lines: string[]; failed: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = box.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [lines]);
  return (
    <div className={failed ? "feed-log error" : "feed-log"} ref={box}>
      {lines.map((line, i) => (
        <div key={i} className="ln">
          {line}
        </div>
      ))}
    </div>
  );
}

// The bar of a job that runs and has not said how far it is: there from the first second, and moving.
function ProgressWait() {
  return (
    <div className="feed-prog-track">
      <div className="feed-prog-fill wait" />
    </div>
  );
}

// A run's current activity: the one thing TensorBoard has no notion of: which phase is running, its
// progress bar + it/s + ETA, and live host resources (GPU memory while training, a RAM trace while caching).
function LiveStrip({ live, active }: { live: LiveStatus; active: boolean }) {
  const p = live.progress;
  const res: string[] = [];
  if (live.memoryGpuGb != null) res.push(`GPU ${live.memoryGpuGb.toFixed(1)}G${live.memoryGpuPercent != null ? ` (${Math.round(live.memoryGpuPercent)}%)` : ""}`);
  if (live.memoryGb != null) res.push(`RAM ${live.memoryGb.toFixed(1)}G${live.memoryPercent != null ? ` (${Math.round(live.memoryPercent)}%)` : ""}`);
  if (live.cpuPercent != null) res.push(`CPU ${Math.round(live.cpuPercent)}%`);
  const metrics = Object.entries(live.metrics);
  return (
    <div className={active ? "live-strip on" : "live-strip"}>
      <div className="live-row">
        <span className="live-phase">{live.label}</span>
        <span className="live-time">{fmtClock(live.at)}</span>
        {p && (
          // Rate and ETA describe a run that is still moving. On a stopped one they are the last frame's
          // guess at a future that never happened; the counter still says where it got to.
          <span className="live-prog">
            {p.step}/{p.total}
            {active && ` · ${p.rate}${p.rate_unit} · ETA ${p.remaining}`}
          </span>
        )}
        {res.length > 0 && <span className="live-res">{res.join(" · ")}</span>}
      </div>
      {p ? (
        <div className="feed-prog-track">
          <div className="feed-prog-fill" style={{ width: `${p.percent}%` }} />
        </div>
      ) : (
        active && <ProgressWait />
      )}
      {metrics.length > 0 && (
        <div className="live-metrics">
          {metrics.map(([k, v]) => (
            <span key={k} className="live-metric" title={k}>
              <b>{shortMetric(k)}</b> {v.toFixed(4)}
            </span>
          ))}
        </div>
      )}
      {live.stage === "caching" && live.ram.length > 1 && (
        <div className="ram-trace">
          <svg className="ram-spark" viewBox={`0 0 ${W} 40`} preserveAspectRatio="none">
            <polyline className="line" points={ramPoints(live.ram)} vectorEffect="non-scaling-stroke" />
          </svg>
          <span className="ram-cap">RAM (GB)</span>
        </div>
      )}
    </div>
  );
}

function ramPoints(points: Point[]): string {
  const ys = points.map((p) => p.y);
  const xs = points.map((p) => p.x);
  const ymin = Math.min(...ys);
  const yr = Math.max(...ys) - ymin || 1;
  const xmin = Math.min(...xs);
  const xr = Math.max(...xs) - xmin || 1;
  return points
    .map((p) => `${(((p.x - xmin) / xr) * W).toFixed(1)},${(40 - ((p.y - ymin) / yr) * 40).toFixed(1)}`)
    .join(" ");
}

function StartingStrip() {
  return (
    <div className="live-strip on">
      <div className="live-row">
        <span className="live-phase">Starting</span>
      </div>
      <ProgressWait />
    </div>
  );
}

// One run's feed: its live strip, then its unified metric charts (one per metric, whole run).
function RunSection({
  run,
  showLabel,
  active,
  onExpand,
}: {
  run: RunFeed;
  showLabel: boolean;
  active: boolean;
  onExpand: (runKey: string, seriesKey: string) => void;
}) {
  // One card per (metric × phase): train and validation are separate curves, never merged. Same-metric
  // cards sit next to each other (training first), learning rate last.
  const cards = Object.entries(run.series)
    .map(([key, s]) => ({ key, id: chartId(key, s.label), label: s.label, points: s.points, stage: s.stage, at: s.at }))
    .sort((a, b) => {
      const lrA = a.id === "lr" ? 1 : 0;
      const lrB = b.id === "lr" ? 1 : 0;
      if (lrA !== lrB) return lrA - lrB;
      if (a.id !== b.id) return a.id.localeCompare(b.id);
      return (/valid/i.test(a.label) ? 1 : 0) - (/valid/i.test(b.label) ? 1 : 0);
    });
  const changed = run.controls.filter((c) => c.changes.length > 0);
  const marks = changed.map((c) => ({ x: c.x, title: `Iteration ${c.it}: ${controlText(c)}` }));
  return (
    <section className="run-sec">
      {showLabel && (
        <div className="run-sec-head">
          <span className="run-name">{run.run}</span>
          <span className={`cst ${run.status}`}>{run.status}</span>
        </div>
      )}
      {run.live ? <LiveStrip live={run.live} active={active} /> : active && <StartingStrip />}
      {changed.length > 0 && (
        <ol className="ctl-log" aria-label="Changes made while the run trained">
          {changed.map((c) => (
            <li key={c.revision}>
              <span className="ctl-it">iteration {c.it}</span>
              <span className="ctl-what">{controlText(c)}</span>
              {c.source && <span className="ctl-at">by {c.source}</span>}
              <span className="ctl-at">{fmtClock(c.at)}</span>
            </li>
          ))}
        </ol>
      )}
      {cards.length > 0 ? (
        <div className="chart-grid">
          {cards.map((c) => (
            <MetricChart
              key={c.key}
              id={c.id}
              phase={c.label}
              stage={c.stage}
              at={c.at}
              marks={c.stage === "training" || c.stage === "validation" ? marks : undefined}
              lines={[{ key: c.key, label: c.label, points: c.points }]}
              onExpand={() => onExpand(run.key, c.key)}
            />
          ))}
        </div>
      ) : (
        // A run that is over and has no curves has nothing coming: its outputs were deleted, or it died
        // before its first metric. Saying "waiting" there describes an arrival that will never happen.
        // One that finished without curves (a prediction, an app) left files, and the panel says where.
        !active &&
        (!run.live || run.status === "done") && (
          <div className="feed-sub">
            {run.status === "done" ? `This ${run.kind} draws no curves. Browse files opens what it wrote.` : "no metrics for this run"}
          </div>
        )
      )}
    </section>
  );
}

// A zoomable/pannable image viewer for the sample montages: wheel to zoom, drag to pan, double-click to
// reset. Montages are wide (5 slices side by side), so real inspection needs zoom, not just fit-to-screen.
function ImageLightbox({ src, onClose }: { src: string; onClose: () => void }) {
  useEscapeToClose(onClose);
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number } | null>(null);
  const zoom = (factor: number) => setScale((s) => Math.min(10, Math.max(1, s * factor)));
  const reset = () => {
    setScale(1);
    setPos({ x: 0, y: 0 });
  };
  return (
    <div className="lightbox zoomable" onClick={onClose}>
      <div className="lb-bar" onClick={(e) => e.stopPropagation()}>
        <button onClick={() => zoom(1 / 1.3)} title="Zoom out">
          −
        </button>
        <span className="lb-pct">{Math.round(scale * 100)}%</span>
        <button onClick={() => zoom(1.3)} title="Zoom in">
          +
        </button>
        <button onClick={reset} title="Reset">
          Reset
        </button>
        <button onClick={onClose} title="Close">
          ✕
        </button>
      </div>
      <div
        className="lb-stage"
        onClick={(e) => e.stopPropagation()}
        onDoubleClick={reset}
        onWheel={(e) => zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15)}
        onMouseDown={(e) => (drag.current = { x: e.clientX - pos.x, y: e.clientY - pos.y })}
        onMouseMove={(e) => drag.current && setPos({ x: e.clientX - drag.current.x, y: e.clientY - drag.current.y })}
        onMouseUp={() => (drag.current = null)}
        onMouseLeave={() => (drag.current = null)}
        style={{ cursor: scale > 1 ? "grab" : "zoom-in" }}
      >
        <img
          src={src}
          alt="sample"
          draggable={false}
          style={{ transform: `translate(${pos.x}px, ${pos.y}px) scale(${scale})` }}
        />
      </div>
    </div>
  );
}


type LbRow = { run_name: string; value: number; direction?: string };

// Rank the experiment's runs by their evaluation metrics, one ranked table per metric, via konfai-mcp's
// leaderboard (which reads the Metric_<SPLIT>.json files live). Appears once there are ≥2 runs.
// Pick any two ranked runs and see exactly what differs in their launch configs: model, losses, optimizer,
// augmentations, and any live interventions recorded during the run.
function LbDiff({ session, runs }: { session: string; runs: string[] }) {
  const [a, setA] = useState(runs[0] ?? "");
  const [b, setB] = useState(runs[1] ?? runs[0] ?? "");
  const [diff, setDiff] = useState<{ identical: boolean; text: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  async function run() {
    if (!a || !b || a === b) return;
    setLoading(true);
    setDiff(null);
    try {
      const d = await getJson(
        `/api/run/config_diff?session=${encodeURIComponent(session)}&run_a=${encodeURIComponent(a)}&run_b=${encodeURIComponent(b)}`,
      );
      setDiff(d.ok ? { identical: d.identical, text: d.diff } : { identical: false, text: d.detail || "diff failed" });
    } catch {
      setDiff({ identical: false, text: "diff failed" });
    } finally {
      setLoading(false);
      // The diff renders at the bottom of the leaderboard, usually below the fold: bring it in.
      requestAnimationFrame(() => box.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }));
    }
  }
  return (
    <div className="lb-diff" ref={box}>
      <div className="lb-diff-head">
        <span className="feed-label">Config diff</span>
        <select className="lb-sel" value={a} onChange={(e) => setA(e.target.value)}>
          {runs.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <span className="lb-vs">vs</span>
        <select className="lb-sel" value={b} onChange={(e) => setB(e.target.value)}>
          {runs.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <button className="v-btn" onClick={run} disabled={!a || !b || a === b || loading}>
          {loading ? "…" : "Diff"}
        </button>
      </div>
      {diff &&
        (diff.identical ? (
          <div className="empty">These two runs have identical configs.</div>
        ) : (
          <pre className="lb-diff-body">
            {diff.text.split("\n").map((ln, i) => (
              <div
                key={i}
                className={
                  ln.startsWith("+") ? "d-add" : ln.startsWith("-") ? "d-del" : ln.startsWith("@@") ? "d-hunk" : "d-ctx"
                }
              >
                {ln || " "}
              </div>
            ))}
          </pre>
        ))}
    </div>
  );
}

function Leaderboard({ session }: { session: string }) {
  const [splits, setSplits] = useState<string[]>(["TRAIN"]);
  const [split, setSplit] = useState("TRAIN");
  const [retry, setRetry] = useState(0);

  const { data, loading, error } = useJson<{ leaderboards?: Record<string, LbRow[]>; available_splits?: string[] }>(
    `/api/leaderboard?session=${encodeURIComponent(session)}&split=${encodeURIComponent(split)}`,
    [session, split, retry],
  );
  const boards = data?.leaderboards ?? {};
  const loaded = !loading;
  useEffect(() => {
    if (data && Array.isArray(data.available_splits) && data.available_splits.length) setSplits(data.available_splits);
  }, [data]);

  const metrics = Object.keys(boards).sort();
  const runNames = [...new Set(metrics.flatMap((m) => boards[m].map((r) => r.run_name)))];
  return (
    <div className="lb">
      <div className="lb-head">
        <span className="feed-label">Leaderboard · runs ranked by evaluation</span>
        {splits.length > 1 && (
          <span className="lb-splits">
            {splits.map((s) => (
              <button key={s} className={s === split ? "lb-split on" : "lb-split"} onClick={() => setSplit(s)}>
                {s}
              </button>
            ))}
          </span>
        )}
      </div>
      {error ? (
        <LoadError label="the leaderboard" error={error} onRetry={() => setRetry((n) => n + 1)} />
      ) : !loaded && metrics.length === 0 ? (
        // The board's own shape, greyed: a skeleton promises what is coming where "Loading…" promises nothing.
        <div className="lb-grid" aria-hidden="true">
          {[0, 1].map((k) => (
            <div key={k} className="lb-card sk-card">
              <div className="sk-line sk-w40" />
              <div className="sk-line sk-w90" />
              <div className="sk-line sk-w80" />
            </div>
          ))}
        </div>
      ) : metrics.length === 0 ? (
        <div className="empty">{`No ${split} evaluations yet: evaluate two or more runs to rank them here.`}</div>
      ) : (
        <div className="lb-grid">
          {metrics.map((m) => (
            <div key={m} className="lb-card">
              <div className="lb-metric">
                <span className="mk">{shortMetric(m)}</span>
                <span className="dir">{boards[m][0]?.direction === "max" ? "↑ higher is better" : "↓ lower is better"}</span>
              </div>
              <table className="evtable">
                <tbody>
                  {boards[m].map((row, i) => (
                    <tr key={row.run_name} className={i === 0 ? "lb-best" : undefined}>
                      <td className="lb-rank">{i + 1}</td>
                      <td className="lb-run" title={row.run_name}>
                        {row.run_name}
                      </td>
                      <td className="num strong">{fmt(row.value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      )}
      {runNames.length >= 2 && <LbDiff session={session} runs={runNames} />}
    </div>
  );
}

// Steer a running training without restarting it: its learning rate, its validation interval and its losses are
// paths of the run's config, which the trainer changes at its next iteration and records there.
const TUNABLE: Record<string, string> = { lr: "learning rate", it_validation: "validation every", epochs: "epochs" };
const tuned = (v: unknown) => (typeof v === "number" ? String(Number(v.toPrecision(4))) : v === null ? "?" : JSON.stringify(v));
const WEIGHT = "schedulers.Constant.value";

// The criterion a config path is about: its name, its target, and what of it the path sets ("" for all of it).
function criterionOf(path: string) {
  const found = /\.targets_criterions\.(.+?)\.criterions_loader\.([^.]+)\.?(.*)$/.exec(path);
  return found && { target: found[1], name: decodeURIComponent(found[2]), sets: found[3] };
}

function changeText({ key, from, to }: Control["changes"][number]): string {
  const criterion = criterionOf(key);
  if (!criterion) return `${TUNABLE[key.split(".").pop()!] ?? key} ${tuned(from)} → ${tuned(to)}`;
  const about = `${criterion.name} on ${criterion.target}`;
  if (criterion.sets) return `${about}: ${criterion.sets === WEIGHT ? "weight" : criterion.sets} ${tuned(from)} → ${tuned(to)}`;
  return `${about} ${to === null ? "removed" : from === null ? "added" : "replaced"}`;
}

// What the trainer did with one live request, in words.
function controlText(c: Control): string {
  if (c.refused) return `refused: ${c.refused}`;
  if (c.changes.length === 0) return "nothing to change";
  return c.changes.map(changeText).join(", ");
}

// The losses of a running training: weigh one, remove one, add one. Read again after each answer of the trainer.
function LiveLosses({ session, job, answers, onSet }: { session: string; job: string; answers: number; onSet: (set: Record<string, unknown>) => void }) {
  const url = `/api/job/settings?session=${encodeURIComponent(session)}&job=${encodeURIComponent(job)}`;
  const [retry, setRetry] = useState(0);
  const { data, error } = useJson<{ settings?: Record<string, any>; criteria?: string[] }>(url, [url, answers, retry]);
  const names = useId();
  const criteria = Object.entries(data?.settings ?? {}).flatMap(([path, block]) => {
    const criterion = criterionOf(path);
    return criterion ? [{ path, block, ...criterion }] : [];
  });
  if (error) return <LoadError label="the losses" error={error} onRetry={() => setRetry((n) => n + 1)} />;
  if (criteria.length === 0) return null;
  const places = [...new Map(criteria.map((c) => [c.path.slice(0, c.path.lastIndexOf(".")), c.target]))];
  return (
    <span className="tune-losses" role="group" aria-label="Losses">
      {criteria.map(({ path, block, name, target }) => {
        const weight = block?.schedulers?.Constant?.value;
        return (
          <span className="tune-loss" key={path}>
            <label title={path}>
              {name} <span className="ctl-at">{target}</span>
              {weight !== undefined && (
                <input
                  key={weight}
                  className="tune-in"
                  aria-label={`Weight of ${name} on ${target}`}
                  defaultValue={weight}
                  inputMode="decimal"
                  onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                  onBlur={(e) => {
                    const asked = e.currentTarget.value.trim();
                    if (asked && Number.isFinite(Number(asked)) && Number(asked) !== weight) onSet({ [`${path}.${WEIGHT}`]: Number(asked) });
                    else e.currentTarget.value = String(weight);
                  }}
                />
              )}
            </label>
            <button className="tune-x" aria-label={`Remove ${name} on ${target}`} title="Remove this loss" onClick={() => onSet({ [path]: null })}>
              ×
            </button>
          </span>
        );
      })}
      <form
        className="tune-loss"
        onSubmit={(e) => {
          e.preventDefault();
          const asked = new FormData(e.currentTarget);
          const name = String(asked.get("name")).trim().replace(/%/g, "%25").replace(/\./g, "%2E");
          if (name) onSet({ [`${asked.get("place") ?? places[0][0]}.${name}`]: {} });
          e.currentTarget.reset();
        }}
      >
        <input className="tune-in" name="name" list={names} aria-label="Loss to add" placeholder="add a loss" />
        <datalist id={names}>{data?.criteria?.map((name) => <option key={name} value={name} />)}</datalist>
        {places.length > 1 && (
          <select className="tune-in" name="place" aria-label="Where to add it">
            {places.map(([path, target]) => (
              <option key={path} value={path}>
                {target} · {path.split(".outputs_criterions.")[1].split(".targets_criterions.")[0]}
              </option>
            ))}
          </select>
        )}
        <button className="validate-job">Add</button>
      </form>
    </span>
  );
}

// Steering a training while it runs. A request is sent, then answered by the trainer at its next poll: the
// note says which of the two it is, and what the answer was, so a change is never taken for done before it is.
function TuneControls({ session, job, run, running }: { session: string; job: string; run: RunFeed; running: boolean }) {
  const [lr, setLr] = useState("");
  const [iv, setIv] = useState("");
  const [sent, setSent] = useState<number | null>(null); // the request whose answer the note waits for
  const [note, setNote] = useState("");
  const answer = sent === null ? undefined : run.controls.find((c) => c.revision === sent);
  const lrPoints = Object.entries(run.series).find(([key]) => key.endsWith(":lr"))?.[1].points ?? [];
  const lrNow = lrPoints[lrPoints.length - 1]?.y;
  const everyNow = run.controls.flatMap((c) => c.changes).filter((ch) => ch.key.endsWith("it_validation")).pop()?.to;
  async function send(request: { lr?: number; it_validation?: number; set_parameters?: Record<string, unknown>; stop_after_epoch?: boolean }) {
    setSent(null);
    setNote("Sending…");
    try {
      const d = await postJson("/api/job/tunables", { session, job, ...request }); // this job, not a later one
      if (!d.ok) return setNote(d.detail || "Not sent");
      setNote("");
      setSent(d.revision);
      setLr("");
      setIv("");
    } catch {
      setNote("Not sent");
    }
  }
  function apply() {
    const request: { lr?: number; it_validation?: number } = {};
    if (lr.trim() && Number(lr) > 0) request.lr = Number(lr);
    if (iv.trim() && Number(iv) >= 1) request.it_validation = Math.round(Number(iv));
    if (lr.trim() && request.lr === undefined) return setNote("The learning rate is a positive number");
    if (iv.trim() && request.it_validation === undefined) return setNote("The interval is a number of iterations");
    if (request.lr !== undefined || request.it_validation !== undefined) send(request);
  }
  const told =
    sent === null
      ? note
      : answer
        ? `${answer.changes.length ? `Applied at iteration ${answer.it}: ` : ""}${controlText(answer)}`
        : running
          ? "Sent. The trainer applies it at its next iteration…"
          : "Not applied: the run ended first";
  if (!running) return told ? <span className="tune-note" role="status">{told}</span> : null;
  return (
    <span className="tune-controls">
      <label className="tune-field">
        Learning rate
        <input className="tune-in" value={lr} onChange={(e) => setLr(e.target.value)} placeholder={lrNow === undefined ? "" : tuned(lrNow)} inputMode="decimal" />
      </label>
      <label className="tune-field">
        Validate every
        <input className="tune-in" value={iv} onChange={(e) => setIv(e.target.value)} placeholder={everyNow == null ? "iterations" : tuned(everyNow)} inputMode="numeric" />
      </label>
      <button className="validate-job" onClick={apply} disabled={!lr.trim() && !iv.trim()} title="Send to the running training">
        Apply
      </button>
      <button
        className="validate-job"
        onClick={() => window.confirm("End this training when the epoch under way ends?") && send({ stop_after_epoch: true })}
        title="Let the epoch under way finish, with its validation and its checkpoint, then end the run"
      >
        End after this epoch
      </button>
      <LiveLosses session={session} job={job} answers={run.controls.length} onSet={(set_parameters) => send({ set_parameters })} />
      {told && (
        <span className={answer?.refused ? "tune-note refused" : "tune-note"} role="status">
          {told}
        </span>
      )}
    </span>
  );
}

// The large right pane. EXPERIMENT = the workspace folder tree with an adaptive content pane
// (text/YAML editor or inline NiiVue for volumes). LIVE = a scrolling feed of what a run produces
// (metrics by stage, sample images, evaluation scores).
export default function RightPanel({
  session,
  volumePath,
  volumeNonce,
  onVolumePathChange,
  comparePath,
  onComparePathChange,
  stream,
  dataset,
  onReload,
  tabRequest,
  onAsk,
}: {
  session: string;
  volumePath: string | null;
  volumeNonce?: number;
  onVolumePathChange: (p: string) => void;
  comparePath: string | null;
  onComparePathChange: (p: string) => void;
  stream: JobStream;
  dataset?: string; // the experiment's dataset: picking one has to reach the overview and the tree

  onReload?: () => void; // reconnect the live stream (e.g. after deleting a run) so state rebuilds from disk
  tabRequest?: { tab: string; nonce: number } | null; // a phone's pane bar names the tab to show ("runs": the newest)
  onAsk?: (text: string) => void; // hand the assistant a request; absent while it works
}) {
  const [tab, setTab] = useState<string>("config"); // "config" (Workspace) or a run name
  // Run tabs closed by their ✕: a view choice, nothing on disk: they come back via the "+n closed"
  // chip, on reload, or by themselves when their run starts working again.
  const [hiddenTabs, setHiddenTabs] = useState<string[]>([]);
  const [subKey, setSubKey] = useState(""); // the selected kind (a run key) within the open run name
  const [browsePath, setBrowsePath] = useState(""); // a workspace dir to reveal in the tree (from a run tab)
  const [browseOpen, setBrowseOpen] = useState(""); // what to auto-open there: "config" | "volume" | "first"
  const [auto, setAuto] = useState(true);
  const [light, setLight] = useState<string | null>(null);
  const [hasEval, setHasEval] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [expand, setExpand] = useState<{ runKey: string; seriesKey: string } | null>(null); // curve-zoom modal
  const [validating, setValidating] = useState(false);
  const [note, setNote] = useState(""); // a refused action says why, instead of looking like a no-op
  // Where a Scout observation sits, in mm (LPS): the viewer puts its crosshair there once the volume is loaded.
  const [scoutFocus, setScoutFocus] = useState<Focus | null>(null);
  // What can be done to the run, phase, case or file under the pointer. Nothing to offer, no menu.
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const openMenu = (e: React.MouseEvent, items: MenuItem[]) => {
    const at = menuAt(e);
    if (items.length) setMenu({ ...at, items });
  };

  useEffect(() => {
    setHasEval(false);
    setStopping(false);
    setValidating(false);
    setNote(""); // a refusal belongs to the session it happened in
    setTab("config");
    // Closed tabs are a view choice on THIS experiment's runs: carried across, a same-named run in the
    // next experiment would arrive silently hidden, under a phantom "+n closed" chip.
    setHiddenTabs([]);
  }, [session]);

  // Two levels: the top tab is a run NAME (MR2CT_01…), and inside it a sub-tab per KIND (train / prediction
  // / evaluation). `sel` is the (name, kind) run whose feed is shown. The active run (latest job) drives
  // the Stop / Validate controls.
  const active = stream.runs.find((r) => r.key === stream.activeRun);
  const runNames: string[] = [];
  for (const r of stream.runs) if (!runNames.includes(r.run)) runNames.push(r.run);
  // Scout's tab comes with the experiment's first report. The list is read again when a job ends and when
  // the tab changes, so a report `konfai-scout inspect` wrote from a terminal brings the tab too.
  const hasScout = !!useJson<{ reports?: unknown[] }>(`/api/scout/reports?session=${encodeURIComponent(session)}`, [
    session,
    stream.doneNonce,
    tab,
  ]).data?.reports?.length;
  useEffect(() => {
    if (!tabRequest) return;
    const wanted =
      tabRequest.tab === "runs" ? stream.run || runNames[runNames.length - 1] || (runNames.length >= 2 ? "leaderboard" : "config") : tabRequest.tab;
    setAuto(false);
    setTab(wanted);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tabRequest?.nonce]);
  // Sub-tabs follow the workflow order (train, then prediction, then evaluation) the order you actually
  // ran them, not newest-first (and robust while a training is still writing its log).
  const kindsForName = stream.runs
    .filter((r) => r.run === tab)
    .sort((a, b) => (KIND_ORDER[a.kind] ?? 9) - (KIND_ORDER[b.kind] ?? 9)); // one per kind under the open name
  const sel = kindsForName.find((r) => r.key === subKey) ?? kindsForName[0];
  const isActiveSel = !!sel && sel.key === stream.activeRun;
  const running = isRunning(active?.status ?? stream.status);
  // The session's job itself: true while it starts up and while an isolated app run has not been
  // discovered yet, so Stop never depends on a run being found (or selected).
  const jobRunning = isRunning(stream.status);
  // A job LAUNCH re-arms the auto-follow: the user just asked for this run (through the agent or
  // a button), so bringing its tab forward is delivering, not stealing. A manual tab pick holds
  // again once this job is over.
  const wasRunning = useRef(false);
  useEffect(() => {
    if (jobRunning && !wasRunning.current) setAuto(true);
    // An inspection has no run tab: once it is over, the view that was on its console goes to its report.
    if (!jobRunning && wasRunning.current && stream.kind === "scout" && jobState(stream.status) === "done" && tab === stream.run)
      setTab("scout");
    wasRunning.current = jobRunning;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobRunning]);
  // A case's prediction sits beside its evaluation under the same (possibly isolated) root.
  function openCase(run: string, caseName: string) {
    const prefix = sel ? sel.base.replace(/Evaluations\/[^/]+$/, "") : ""; // "" at session root, "<app>/…/" when isolated
    setBrowsePath(`${prefix}Predictions/${run}/Dataset/${caseName}`);
    setBrowseOpen("volume");
    setAuto(false);
    setTab("config");
  }
  const stage = active?.live?.stage ?? "";
  // An app job carries two names: its own (`app_MR`) and the one its run takes from the log directory
  // (`ImpactSynth`). While the run is unknown, a synthetic tab under the job's name shows the console;
  // once the run is discovered AND live, it is the one to watch (progress bar, curves), and the
  // synthetic tab has nothing more to say.
  const handover = jobRunning && active && active.run !== stream.run && isRunning(active.status) ? active : null;

  // Once nothing is live any more, drop the transient "Stopping…"/"Validating…" labels: the Stop control
  // gives way to Delete, and a one-way flag must never outlive the run it described.
  useEffect(() => {
    if (!jobRunning) setStopping(false);
    if (!running) setValidating(false);
  }, [running, jobRunning]);

  async function stopJob() {
    setStopping(true);
    // A refusal ("no running job", a reaper that could not signal) is an answer, not a no-op: without
    // it the button sits on "Stopping…" over a run that never stops, explaining nothing.
    try {
      const d = await postJson("/api/job/cancel", { session });
      if (d && d.ok === false) {
        setStopping(false);
        setNote(d.detail || "the job could not be stopped");
      }
    } catch {
      setStopping(false);
      setNote("the job could not be stopped");
    }
  }

  async function deleteRun(runName: string, kind: string, what: string) {
    if (!window.confirm(`Delete ${what} of ${runName}? This removes its output folders on disk.`)) return;
    try {
      const d = await postJson("/api/run/delete", { session, run_name: runName, kind });
      if (d && d.ok === false) {
        setNote(d.detail || "the run could not be deleted");
        return;
      }
    } catch {
      setNote("the run could not be deleted");
      return;
    }
    setTab("config");
    onReload?.(); // reconnect so the run list rebuilds from disk (the deleted run drops out)
  }

  async function openTensorboard() {
    // Open synchronously (in the click) so it isn't popup-blocked, but WITHOUT `noopener`: that flag makes
    // window.open return null, so we could never navigate the tab to the resolved URL.
    const tab = window.open("about:blank", "_blank");
    try {
      const d = await getJson(`/api/tensorboard?session=${encodeURIComponent(session)}`);
      if (!tab) return;
      if (d.url) tab.location.href = d.url;
      else {
        tab.document.title = "TensorBoard";
        tab.document.body.style.cssText = "font:14px system-ui;padding:24px;color:#333";
        tab.document.body.textContent = d.detail || "TensorBoard is unavailable for this experiment.";
      }
    } catch {
      tab?.close();
    }
  }

  async function validateJob() {
    setValidating(true);
    try {
      await postJson("/api/job/validate", { session });
    } catch {
      /* the validation metrics stream into the feed when the pass runs */
    } finally {
      window.setTimeout(() => setValidating(false), 2500); // it runs at the next iteration boundary
    }
  }

  function show(t: string) {
    setAuto(false);
    setTab(t);
  }

  // Jump to the run's output folder in the Workspace tree and open its most useful artifact: a training →
  // its config, a prediction → the first predicted image, an evaluation → its Metric_TRAIN.json. `data`
  // names the folder when it is not the run's own (a transform chain's destination); it defaults to the
  // run's first one.
  // The workspace tree only serves paths inside the session: a chain that wrote to an absolute
  // destination of its own is named rather than offered, because opening it would answer nothing.
  function inWorkspace(path?: string): boolean {
    if (!path) return true;
    // Absolute in either spelling: POSIX, a home, a Windows drive, or a UNC share.
    if (/^([/~\\]|[A-Za-z]:)/.test(path)) return false;
    return !path.split(/[\\/]/).includes("..");
  }

  function browseRun(r: RunFeed, data: string = r.data) {
    // A transform's run dir holds a log, a plan and a config copy; its volumes land wherever each
    // Write: pointed, which the run records in outputs.json and the feed carries as `data`. Opening
    // the run dir would answer "what did it produce" with a YAML file.
    const [dir, open] = data
      ? [data, "volume"]
      : r.kind === "prediction"
        ? [`${r.base}/Dataset`, "volume"]
        : r.kind === "evaluation"
          ? [r.base, "metric"]
          : r.kind === "uncertainty"
            ? [r.base, "volume"]
            : [r.base, "config"];
    setBrowsePath(dir);
    setBrowseOpen(open);
    setAuto(false);
    setTab("config");
  }

  // A run starting (or its first metric) brings its name tab + kind forward, so the warm-up (caching) and
  // then the curves are visible without a manual switch.
  useEffect(() => {
    if (active && auto) {
      setTab(active.run);
      setSubKey(active.key);
    }
    // `auto` is a dependency: a launch re-arms it one render after the run became the active one, and a
    // prediction or an evaluation sends no first metric to bring its tab forward later.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stream.activeRun, stream.metricNonce, auto]);

  // The assistant pointing at a volume brings the Workspace pane forward, whatever tab was picked by hand:
  // it is an event of the conversation, not a refresh. Keyed on the nonce, not the path: re-showing the
  // same volume with a different companion ("the CT beside its segmentation") left the pane on the run
  // tab, so the reply said the two were open side by side over a progress bar.
  useEffect(() => {
    if (volumePath) setTab("config");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [volumePath, volumeNonce]);

  // A job that started but owns no run tab yet (an app job, whose run is named only once it writes):
  // open the feed regardless, so its console is watchable while it warms up.
  useEffect(() => {
    if (jobRunning && stream.run && !runNames.includes(stream.run)) setTab(stream.run);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobRunning, stream.run]);

  // The moment the job's real run comes alive, the view sitting on the synthetic tab follows it: the
  // user was already watching this job, so handing over to its run (progress bar included) is not
  // stealing focus, and staying would leave them on raw console lines for the whole prediction.
  useEffect(() => {
    if (handover && tab === stream.run) {
      setTab(handover.run);
      setSubKey(handover.key);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [handover?.key, tab]);

  // A closed tab whose run starts working again reopens itself: hiding is about clutter, and a
  // running job must stay reachable from the bar.
  useEffect(() => {
    if (jobRunning && stream.run) setHiddenTabs((h) => (h.includes(stream.run) ? h.filter((n) => n !== stream.run) : h));
  }, [jobRunning, stream.run]);

  return (
    <section className="rpanel">
      <div className="rtabs">
        {/* The experiment's views stay put (the leaderboard from two runs on, Scout from its first report); the
            runs, one tab each, scroll beside them. */}
        <div className="rtabs-views" role="group" aria-label="Views">
          {(
            [
              ["config", "Workspace", true, undefined],
              ["leaderboard", "Leaderboard", runNames.length >= 2, undefined],
              ["scout", "Scout", hasScout || tab === "scout", "KonfAI Scout's inspection reports"],
            ] as const
          ).map(
            ([id, label, shown, title]) =>
              shown && (
                <button key={id} className={tab === id ? "rtab on" : "rtab"} aria-pressed={tab === id} onClick={() => show(id)} title={title}>
                  {label}
                </button>
              ),
          )}
        </div>
        <div className="rtabs-runs" role="group" aria-label="Runs">
        {/* A job with no run of its own: an app fetching its bundle, or one that died during warm-up.
            It gets a tab of its own so it is reachable at all; it goes as soon as its real run comes
            alive under another name (the handover above follows it) or the job ends well. A job that
            DIED here keeps its tab: its console holds the only explanation of what went wrong, and
            dropping the tab on settle left the user in front of a bar with nothing to click. */}
        {stream.run &&
          !runNames.includes(stream.run) &&
          !handover &&
          (jobRunning || jobState(stream.status) === "err") && (
            <button
              className={tab === stream.run ? "rtab on" : "rtab"}
              onClick={() => show(stream.run)}
              title={`${stream.kind || "job"} · ${jobRunning ? "starting" : stream.status}`}
            >
              {stream.status && <StatusMark status={stream.status} />}
              {stream.run}
            </button>
          )}
        {runNames
          .filter((name) => !hiddenTabs.includes(name))
          .map((name) => {
            const mine = stream.runs.filter((r) => r.run === name);
            const newest = mine.find((r) => r.key === stream.activeRun) ?? mine[0]; // a run launched since the page opened is listed last
            const trained = mine.find((r) => r.kind === "train" || r.kind === "finetune");
            // The workflow the run is ready for next, then its removal.
            const items: MenuItem[] = [
              ...(trained ? [asks(onAsk, "Predict with it", `Run the prediction of ${name}.`)] : []),
              ...(trained && !isRunning(trained.status)
                ? [asks(onAsk, "Resume its training", `Resume the training of ${name}.`)]
                : []),
              ...(mine.some((r) => r.kind === "prediction")
                ? [asks(onAsk, "Evaluate its predictions", `Evaluate the predictions of ${name}.`)]
                : []),
              ...(newest && deletable(newest.base)
                ? [{ label: "Delete the whole run…", danger: true, run: () => deleteRun(name, "all", "the whole run (all outputs)") }]
                : []),
            ];
            return (
              <button
                key={name}
                className={tab === name ? "rtab on" : "rtab"}
                onClick={() => show(name)}
                onContextMenu={(e) => openMenu(e, items)}
                title={`${name}: ✕ closes the tab only; right-click for what can be done with the run`}
              >
                {newest && <StatusMark status={newest.status} />}
                {name}
                <span
                  className="rtab-close"
                  title="Close this tab (nothing is deleted)"
                  onClick={(e) => {
                    e.stopPropagation();
                    setHiddenTabs((h) => [...h, name]);
                    if (tab === name) show("config");
                  }}
                >
                  ×
                </span>
              </button>
            );
          })}
        {hiddenTabs.length > 0 && (
          <button className="rtab" onClick={() => setHiddenTabs([])} title="Reopen the closed run tabs">
            +{hiddenTabs.length} closed
          </button>
        )}
        </div>
        {/* The job-level Stop: bound to the session's job, not to a discovered run, so it is there while a
            job is still starting, and on every tab, run selected or not. */}
        {jobRunning && (
          <button
            className="stop-job"
            onClick={stopJob}
            disabled={stopping}
            title={`Stop the running job${stream.run ? ` (${stream.kind || "job"} · ${stream.run})` : ""}`}
          >
            {stopping ? "Stopping…" : "Stop job"}
          </button>
        )}
        {note && (
          <span className="rtab-note" onClick={() => setNote("")} title="Dismiss">
            {note}
          </span>
        )}
      </div>

      {/* Both panes stay mounted (hidden when inactive) so NiiVue keeps its volume and the workspace tree
          keeps its expansion/selection across tab switches. */}
      <div className={tab === "leaderboard" || tab === "scout" ? "rscroll feed" : "rscroll feed hidden"}>
        {tab === "leaderboard" && <Leaderboard session={session} />}
        {tab === "scout" && (
          <Suspense fallback={<div className="feed-sub">Loading Scout…</div>}>
            <Scout
              key={session}
              session={session}
              onGoTo={(image, mm) => {
                // the observation's case image in the viewer, the crosshair on the observation
                onVolumePathChange(image);
                setScoutFocus({ mm, nonce: Date.now(), path: image });
                show("config");
              }}
            />
          </Suspense>
        )}
      </div>

      <div className={tab !== "config" && tab !== "leaderboard" && tab !== "scout" ? "rscroll feed" : "rscroll feed hidden"}>
        {sel ? (
          <>
            <div className="feed-job-head">
              <div className="run-tabs">
                {kindsForName.map((r) => (
                  <button
                    key={r.key}
                    className={sel.key === r.key ? "run-tab on" : "run-tab"}
                    onClick={() => {
                      setAuto(false);
                      setSubKey(r.key);
                    }}
                    onContextMenu={(e) =>
                      openMenu(
                        e,
                        deletable(r.base)
                          ? [{ label: `Delete the ${r.kind} outputs…`, danger: true, run: () => deleteRun(r.run, r.kind, `the ${r.kind} outputs`) }]
                          : [],
                      )
                    }
                    title={`${r.kind} · ${r.status}`}
                  >
                    <StatusMark status={r.status} />
                    {r.kind}
                  </button>
                ))}
              </div>
              <span className="feed-job-actions">
                {sel.outputs.length > 1 ? (
                  // A transform with several chains wrote to several places: one Browse per destination,
                  // named by the group it wrote. A single chain keeps the one button every kind has.
                  sel.outputs.map((o) =>
                    inWorkspace(o.path) ? (
                      <button
                        key={`${o.group_dest}:${o.path}`}
                        className="tb-link"
                        onClick={() => browseRun(sel, o.path)}
                        title={`Open ${o.group_src || "?"} → ${o.group_dest} (${o.format || "?"}) in the Workspace tree`}
                      >
                        Browse {o.group_dest} ↦
                      </button>
                    ) : (
                      <span
                        key={`${o.group_dest}:${o.path}`}
                        className="tb-link tb-link-off"
                        title={`${o.path}: outside the session workspace, so the tree cannot open it`}
                      >
                        {o.group_dest} → {o.path}
                      </span>
                    ),
                  )
                ) : inWorkspace(sel.outputs.length === 1 ? sel.outputs[0].path : sel.data) ? (
                  <button className="tb-link" disabled={!sel.base} onClick={() => browseRun(sel)} title={`Open ${sel.kind} outputs in the Workspace tree`}>
                    Browse files ↦
                  </button>
                ) : (
                  <span
                    className="tb-link tb-link-off"
                    title={`${sel.outputs.length === 1 ? sel.outputs[0].path : sel.data}: outside the session workspace, so the tree cannot open it`}
                  >
                    Wrote {sel.outputs.length === 1 ? sel.outputs[0].path : sel.data} ↦
                  </span>
                )}
                <button className="tb-link" onClick={openTensorboard} title="Open the full TensorBoard for this experiment">
                  TensorBoard ↗
                </button>
                {isActiveSel && running && sel.kind === "train" && (
                  <button
                    className="validate-job"
                    onClick={validateJob}
                    disabled={validating || stage === "validation"}
                    title="Run a validation pass now"
                  >
                    {stage === "validation" ? "Validating…" : validating ? "Requested…" : "Validate now"}
                  </button>
                )}
                {isActiveSel && sel.kind === "train" && <TuneControls key={sel.key} session={session} job={stream.job} run={sel} running={running} />}
                {/* Stopping is session-scoped (it cancels the job), so it lives once in the panel header. */}
                {!running && deletable(sel.base) && (
                  <button
                    className="delete-run"
                    onClick={() => deleteRun(sel.run, sel.kind, `the ${sel.kind} outputs`)}
                    title={`Delete this ${sel.kind}'s outputs (the run disappears once its last kind is gone)`}
                  >
                    Delete {sel.kind}
                  </button>
                )}
              </span>
            </div>
            <FeedBoundary resetKey={sel.live?.at ?? stream.doneNonce}>
              <RunSection
                key={sel.key}
                run={sel}
                showLabel={false}
                active={running && isActiveSel}
                onExpand={(runKey, seriesKey) => setExpand({ runKey, seriesKey })}
              />
              {isActiveSel && stream.lines.length > 0 && (running || sel.status === "error") && (
                <ConsoleTail lines={stream.lines.slice(-16)} failed={sel.status === "error"} />
              )}
              {(sel.kind === "train" || sel.kind === "finetune") && (
                <Samples session={session} base={sel.base} refresh={stream.metricNonce + stream.doneNonce} onOpen={setLight} />
              )}
              {(sel.kind === "evaluation" || sel.kind === "uncertainty") && (
                <section className="feed-sec">
                  {hasEval && <div className="feed-label">Evaluation scores</div>}
                  <EvaluationView
                    session={session}
                    refresh={stream.doneNonce}
                    hideWhenEmpty
                    onHasData={setHasEval}
                    onOpenCase={openCase}
                    onCaseMenu={(e, run, caseName) =>
                      openMenu(e, [
                        { label: "Open its prediction", run: () => openCase(run, caseName) },
                        asks(
                          onAsk,
                          "Inspect with Scout",
                          `Inspect the prediction of case ${caseName} of run ${run} with Scout.`,
                          SCOUT_HINT,
                        ),
                      ])
                    }
                  />
                </section>
              )}
            </FeedBoundary>
          </>
        ) : jobRunning || stream.lines.length > 0 ? (
          // A job with no run of its own yet: fetching its bundle, warming up, or dead before its first
          // iteration. It reads as its run will: the bar first, its console under it, so the handover to
          // the run moves nothing.
          <>
            <div className="feed-job-head">
              <span className="feed-label">
                {stream.kind || "job"}
                {stream.run ? ` · ${stream.run}` : ""}
              </span>
              {!jobRunning && <span className="feed-note">{stream.status || "finished"}</span>}
            </div>
            {jobRunning && <StartingStrip />}
            {stream.lines.length > 0 && (
              <ConsoleTail lines={stream.lines.slice(-60)} failed={jobState(stream.status) === "err"} />
            )}
          </>
        ) : (
          <div className="feed-hint">Launch a job: its live curves, sample images and evaluation scores stream here.</div>
        )}
      </div>

      <div className={tab === "config" ? "rcfg" : "rcfg hidden"}>
        <ExperimentView
          session={session}
          volumePath={volumePath}
          volumeNonce={volumeNonce}
          onVolumePathChange={onVolumePathChange}
          focus={scoutFocus}
          comparePath={comparePath}
          onComparePathChange={onComparePathChange}
          refresh={stream.doneNonce}
          dataset={dataset}
          live={jobState(stream.status) === "run"}
          visible={tab === "config"}
          focusDir={browsePath}
          focusOpen={browseOpen}
          onAsk={onAsk}
          onMenu={openMenu}
        />
      </div>
      {menu && <Menu {...menu} onClose={() => setMenu(null)} />}

      {expand &&
        (() => {
          const r = stream.runs.find((x) => x.key === expand.runKey);
          const s = r?.series[expand.seriesKey];
          return r && s ? (
            <CurveZoom id={chartId(expand.seriesKey, s.label)} series={s} runName={r.run} onClose={() => setExpand(null)} />
          ) : null;
        })()}

      {light && <ImageLightbox src={light} onClose={() => setLight(null)} />}
    </section>
  );
}
