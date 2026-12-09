// SPDX-License-Identifier: Apache-2.0

import { Fragment, type FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { postJson } from "./api";
import Field from "./Field";
import { StepPath, ToStudio, plural, useTitle } from "./page";
import { useJson } from "./useJson";

type Step = "request" | "protocol" | "noise" | "rounds" | "report" | "test";
type Amount = { evaluations?: number; gpu_seconds?: number };
type Summary = {
  name: string;
  method?: string;
  family?: string;
  lever?: string;
  steps: Record<Step, boolean>;
  stage: Step | null;
  rounds: number;
  verdict?: string;
  stopped: boolean;
  spent?: Amount;
  budget?: Amount;
};
type Try = {
  label: string;
  alias: string;
  round?: number;
  set: string[];
  gpu_seconds?: number;
  // Against the baseline, in noise thresholds: under one, a difference is noise.
  main?: { gain: number; interval: [number, number]; p_better: number };
  datasets: Record<string, { measure?: string; delta?: number; p_better?: number; value?: number }>;
};
type Means = Record<string, number>;
type Page = Summary & {
  baseline?: string;
  history: string[]; // the incumbent after each round, the baseline first
  tries: Try[];
  noise: Record<string, { measure: string; threshold?: number }>;
  pairs: Record<string, number>;
  submission?: { verdict?: string; pick?: string; means?: Record<string, { pick?: Means; baseline?: Means }>; submissions_on_family?: number } | null;
  documents: Record<string, string>;
};

const STEPS: [Step, string][] = [
  ["request", "Request"],
  ["protocol", "Protocol"],
  ["noise", "Noise floor"],
  ["rounds", "Rounds"],
  ["report", "Report"],
  ["test", "Hidden test"],
];
const DOCUMENTS: [string, string][] = [
  ["request", "Request"],
  ["protocol", "Protocol"],
  ["report", "Report"],
  ["stopped", "Why it stopped"],
];

const num = (v: number | undefined, digits = 2) => (v === undefined || v === null ? "" : v.toFixed(digits));
const signed = (v: number, digits = 1) => `${v > 0 ? "+" : ""}${v.toFixed(digits)}`;
const hours = (seconds: number | undefined) => ((seconds ?? 0) / 3600).toFixed(1);
// "2026-11-22-<subject>" is a day and a subject; a study ("bench-brain.llm.0") is its name alone.
const dated = (name: string) => name.match(/^(\d{4}-\d{2}-\d{2})-(.+)$/);
// A request's "- **Question**: ..." item, up to the next one.
const question = (request?: string) => request?.match(/\*\*Question\*\*:\s*([\s\S]+?)(?=\n- \*\*|\n\n|$)/)?.[1];
const ALL = Infinity; // the rounds shown: every one, but while they are replayed
const PACE = 1500;

function mark(e: Summary): [string, string] {
  if (e.verdict) return e.verdict === "confirmed" ? ["Confirmed", "good"] : ["Not confirmed", "warn"];
  if (e.stopped) return ["Stopped", "warn"];
  if (e.stage === "report") return ["Reported", "quiet"];
  if (e.stage === "rounds") return [plural(e.rounds, "round"), "quiet"];
  return [STEPS.find(([step]) => step === e.stage)?.[1] ?? "Empty", "quiet"];
}

function Path({ page, seen }: { page: Page; seen: number }) {
  const detail: Record<Step, string> = {
    request: page.lever ? `Lever: ${page.lever}` : "The question, in plain words",
    protocol: "Fixed before the first run",
    noise: Object.keys(page.noise).length ? plural(Object.keys(page.noise).length, "dataset") : "How much a rerun moves",
    rounds: [plural(page.rounds, "round"), page.tries.length && plural(page.tries.length, "candidate")].filter(Boolean).join(", "),
    report: "What the rounds showed",
    test: page.submission?.verdict && seen === ALL ? mark(page)[0] : "Not read",
  };
  const state = (step: Step) => {
    if (seen !== ALL && step === "rounds") return "live";
    if (seen !== ALL && (step === "report" || step === "test")) return "todo";
    return page.steps[step] ? (step === page.stage && step !== "test" ? "at" : "done") : "todo";
  };
  const says = (step: Step) =>
    state(step) === "live" ? `Round ${Math.max(1, seen)} of ${page.rounds}` : page.steps[step] || step === "test" ? detail[step] : "Not written";
  return <StepPath big label="Where this experiment stands" steps={STEPS.map(([key, name]) => ({ key, name, state: state(key), detail: says(key) }))} />;
}

// What a run does at each step, for someone about to start one.
const AHEAD: Record<Step, string> = {
  request: "Your question, written out",
  protocol: "Fixed before the first run",
  noise: "How much a rerun alone moves the score",
  rounds: "Candidates, on the development cases",
  report: "What the rounds showed",
  test: "Read once, when you approve it",
};

function ticks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 4;
  const unit = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * unit).find((s) => s >= raw)!;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(Math.round(v / step) * step);
  return out;
}

// The lab's rule in one picture: every candidate's gain over the baseline with its interval, the band a rerun
// alone moves the score by, and the bar each round had to beat (the incumbent it started from).
type Shown = { page: Page; seen: number; picked: string; onPick: (label: string) => void };
const later = (t: Try, seen: number) => ((t.round ?? 0) > seen ? " later" : "");
const holder = (page: Page, seen: number) => page.history[Math.min(seen, page.history.length - 1)]; // the incumbent after the rounds shown

function Rounds({ page, seen, picked, onPick, onReplay }: Shown & { onReplay: () => void }) {
  const shown = page.tries.filter((t) => t.main);
  if (!shown.length) return null;
  const [W, H] = page.submission ? [620, 300] : [760, 264]; // beside the verdict, or alone across the page
  const L = 44, R = 12, T = 14, B = 30;
  const low = Math.min(-1.5, ...shown.map((t) => t.main!.interval[0]));
  const high = Math.max(1.5, ...shown.map((t) => t.main!.interval[1]));
  const lo = low - (high - low) * 0.07, hi = high + (high - low) * 0.07;
  const y = (v: number) => T + ((hi - v) / (hi - lo)) * (H - T - B);
  const slot = (W - L - R) / shown.length;
  const x = (i: number) => L + slot * (i + 0.5);
  const gainOf = (label?: string) => shown.find((t) => t.label === label)?.main!.gain ?? 0;
  const pick = holder(page, seen);
  const rounds = [...new Set(shown.map((t) => t.round ?? 0))];
  const span = (round: number) => {
    const at = shown.flatMap((t, i) => ((t.round ?? 0) === round ? [i] : []));
    return [L + slot * at[0], L + slot * (at[at.length - 1] + 1)];
  };
  const bar = rounds.filter((round) => round <= seen).flatMap((round) => span(round).map((px) => `${px},${y(gainOf(page.history[round - 1]))}`)).join(" ");
  return (
    <figure className="lab-chart">
      <div className="lab-chart-title">
        Gain over the baseline <small>in noise thresholds</small>
        <button onClick={onReplay}>{seen === ALL ? "Replay the rounds" : "Show them all"}</button>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Gain over the baseline of ${plural(shown.length, "candidate")}, in noise thresholds`}>
        {ticks(lo, hi).map((v) => (
          <g key={v}>
            <line className="lab-grid" x1={L} x2={W - R} y1={y(v)} y2={y(v)} />
            <text className="lab-tick" x={L - 8} y={y(v) + 3.5} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <rect className="lab-noise" x={L} width={W - L - R} y={y(1)} height={Math.max(2, y(-1) - y(1))} />
        <line className="lab-zero" x1={L} x2={W - R} y1={y(0)} y2={y(0)} />
        {rounds.map((round, i) => (
          <g key={round}>
            {i > 0 && <line className="lab-grid" x1={span(round)[0]} x2={span(round)[0]} y1={T} y2={H - B} />}
            <text className="lab-tick" x={(span(round)[0] + span(round)[1]) / 2} y={H - 9} textAnchor="middle">
              Round {round}
            </text>
          </g>
        ))}
        <polyline className="lab-bar" points={bar} />
        {shown.map((t, i) => (
          <g key={t.label} className={`lab-try${t.label === picked ? " on" : ""}${t.label === pick ? " pick" : ""}${later(t, seen)}`} onClick={() => onPick(t.label)}>
            <title>{`${t.alias}: ${signed(t.main!.gain)} thresholds (${num(t.main!.interval[0], 1)} to ${num(t.main!.interval[1], 1)})`}</title>
            <rect x={x(i) - slot / 2} y={T} width={slot} height={H - T - B} fill="transparent" />
            <line x1={x(i)} x2={x(i)} y1={y(t.main!.interval[0])} y2={y(t.main!.interval[1])} />
            <circle cx={x(i)} cy={y(t.main!.gain)} r={t.label === pick ? 6.5 : 5} />
          </g>
        ))}
      </svg>
      <figcaption>
        <span className="k try">Candidate, with its interval</span>
        <span className="k pick">The pick</span>
        <span className="k bar">The bar each round had to beat</span>
        <span className="k noise">Noise: under one threshold</span>
      </figcaption>
    </figure>
  );
}

function Tries({ page, seen, picked, onPick }: Shown) {
  const pick = holder(page, seen);
  return (
    <table className="evtable lab-tries">
      <thead>
        <tr>
          <th>Candidate</th>
          <th>Round</th>
          <th>Gain</th>
          <th>P(better)</th>
          <th>GPU</th>
        </tr>
      </thead>
      <tbody>
        {page.tries.map((t) => {
          const open = t.label === picked;
          const tookOver = t.round !== undefined && page.history[t.round] === t.label;
          return (
            <Fragment key={t.label}>
              <tr className={`case-row${open ? " on" : ""}${later(t, seen)}`}>
                <td>
                  <button className="lab-alias" aria-expanded={open} onClick={() => onPick(open ? "" : t.label)}>
                    {t.alias}
                  </button>
                  {t.label === pick ? <em className="lab-flag pick">Pick</em> : tookOver && <em className="lab-flag">Took over</em>}
                  <div className="lab-set">
                    {t.set.map((s) => (
                      <code key={s} title={s}>
                        {s.length > 44 ? `${s.slice(0, 43)}…` : s}
                      </code>
                    ))}
                  </div>
                </td>
                <td className="num">{t.round}</td>
                <td className="num strong">
                  {t.main ? signed(t.main.gain) : ""}
                  {t.main && <small>{` ${num(t.main.interval[0], 1)} to ${num(t.main.interval[1], 1)}`}</small>}
                </td>
                <td className="num">{num(t.main?.p_better, 3)}</td>
                <td className="num">{t.gpu_seconds ? `${Math.round(t.gpu_seconds / 60)} min` : ""}</td>
              </tr>
              {open && (
                <tr className="lab-detail">
                  <td colSpan={5}>
                    {Object.entries(t.datasets).map(([dataset, d]) => (
                      <div key={dataset} className="lab-ds">
                        <b>{dataset}</b>
                        <span>
                          {d.measure} {num(d.value, 3)}
                        </span>
                        {d.delta !== undefined && (
                          <span className={d.delta < 0 ? "worse" : "better"}>
                            {d.delta < 0 ? "worse" : "better"} by {num(Math.abs(d.delta), 3)}
                          </span>
                        )}
                        <span>P(better) {num(d.p_better, 3)}</span>
                      </div>
                    ))}
                    {!Object.keys(t.datasets).length && <span className="lab-quiet">No comparison recorded for this candidate.</span>}
                  </td>
                </tr>
              )}
            </Fragment>
          );
        })}
      </tbody>
    </table>
  );
}

function HiddenTest({ page }: { page: Page }) {
  const sub = page.submission;
  const [copied, setCopied] = useState(false);
  const command = `python lab/fidlab.py approve ${page.name}`;
  if (!sub) {
    // Nothing to read while the pick is still the baseline, or before the report says what the rounds showed.
    if (!page.steps.report || page.history[page.history.length - 1] === page.baseline) return null;
    return (
      <section className="lab-test">
        <h3>Hidden test not read</h3>
        <p>It is read once per family, after a person approves it on the runner's host:</p>
        <div className="lab-command">
          <code>{command}</code>
          <button onClick={() => navigator.clipboard?.writeText(command).then(() => setCopied(true))}>{copied ? "Copied" : "Copy"}</button>
        </div>
      </section>
    );
  }
  const confirmed = sub.verdict === "confirmed";
  const read = sub.submissions_on_family;
  return (
    <section className={confirmed ? "lab-test good" : "lab-test warn"}>
      <h3>{confirmed ? "Confirmed" : "Not confirmed"}</h3>
      <p>
        <code>{sub.pick}</code> against the baseline, on the cases no round ever read.
        {read ? ` This family's test has been read ${read === 1 ? "once" : `${read} times`}.` : ""}
      </p>
      <dl className="lab-means">
        {Object.entries(sub.means ?? {}).map(([dataset, m]) => {
          const measure = page.noise[dataset]?.measure ?? Object.keys(m.pick ?? {})[0];
          const values = [["Baseline", m.baseline?.[measure]], ["Pick", m.pick?.[measure]]] as const;
          const most = Math.max(...values.map(([, v]) => v ?? 0)) || 1;
          return (
            <Fragment key={dataset}>
              <dt>
                {dataset} <small>{[measure, measure && (/dice|ssim|psnr/i.test(measure) ? "higher is better" : "lower is better")].filter(Boolean).join(", ")}</small>
              </dt>
              {values.map(([who, v]) => (
                <dd key={who} className={who === "Pick" ? "pick" : ""}>
                  <span>{who}</span>
                  <i style={{ width: `${(100 * (v ?? 0)) / most}%` }} />
                  <b>{num(v, 3)}</b>
                </dd>
              ))}
            </Fragment>
          );
        })}
      </dl>
    </section>
  );
}

function Meter({ label, used, total, unit }: { label: string; used: number; total: number; unit: string }) {
  return (
    <div className="lab-meter">
      <span>{label}</span>
      <div className="feed-prog-track">
        <div className="feed-prog-fill" style={{ width: `${Math.min(100, (100 * used) / total)}%` }} />
      </div>
      <b>
        {used} of {total} {unit}
      </b>
    </div>
  );
}

function Experiment({ name, tick }: { name: string; tick: number }) {
  const { data: page, error } = useJson<Page>(`/api/fidlab/experiment?name=${encodeURIComponent(name)}`, [name, tick]);
  const [tab, setTab] = useState("rounds");
  const [picked, setPicked] = useState("");
  const [seen, setSeen] = useState(ALL);
  const run = useRef<HTMLDivElement>(null);
  const rounds = page?.rounds ?? 0;
  useEffect(() => {
    if (seen === ALL) return;
    const id = setTimeout(() => setSeen(seen < rounds ? seen + 1 : ALL), seen ? PACE : PACE / 2);
    return () => clearTimeout(id);
  }, [seen, rounds]);
  // The site's demonstration (?play) opens on the replay, once the chart is on the visitor's screen.
  useEffect(() => {
    if (!rounds || !run.current || !new URLSearchParams(location.search).has("play")) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const watch = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        watch.disconnect();
        setSeen(0);
      },
      { threshold: 0.4 },
    );
    watch.observe(run.current);
    return () => watch.disconnect();
  }, [rounds]);
  if (error) return <div className="zoo-empty" role="alert">{error}</div>;
  if (!page) return <div className="zoo-empty">Reading the experiment…</div>;
  const [, day, subject] = dated(page.name) ?? [];
  const asked = question(page.documents.request);
  const documents = DOCUMENTS.filter(([key]) => page.documents[key] && !(asked && page.documents[key].endsWith(asked))); // the question is already shown
  const shown = tab !== "rounds" && page.documents[tab] ? tab : "rounds";
  const [word, tone] = mark(page);
  const done = page.tries.filter((t) => (t.round ?? 0) <= seen);
  const spent = seen === ALL ? page.spent : { evaluations: done.length, gpu_seconds: done.reduce((s, t) => s + (t.gpu_seconds ?? 0), 0) };
  return (
    <>
      <header className="lab-head">
        <div>
          <h2>{subject ?? page.name}</h2>
          <p>
            {[day, page.method, page.family && `${page.family} family`].filter(Boolean).join(" · ")}
          </p>
        </div>
        {seen === ALL && <span className={`lab-mark ${tone}`}>{word}</span>}
      </header>
      {asked && (
        <blockquote className="lab-ask">
          <ReactMarkdown>{asked}</ReactMarkdown>
        </blockquote>
      )}
      <Path page={page} seen={seen} />
      <div className="scout-tabs lab-tabs" role="tablist">
        {documents.length > 0 &&
          [["rounds", "Rounds"], ...documents].map(([key, label]) => (
            <button key={key} role="tab" aria-selected={shown === key} className={shown === key ? "scout-tab on" : "scout-tab"} onClick={() => setTab(key)}>
              {label}
            </button>
          ))}
      </div>
      {shown !== "rounds" ? (
        <div className="text md lab-doc">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{page.documents[shown]}</ReactMarkdown>
        </div>
      ) : (
        <>
          {page.budget?.evaluations && (
            <div className="lab-meters">
              <Meter label="Evaluations" used={spent?.evaluations ?? 0} total={page.budget.evaluations} unit="" />
              {page.budget.gpu_seconds && (
                <Meter label="GPU time" used={+hours(spent?.gpu_seconds)} total={+hours(page.budget.gpu_seconds)} unit="h" />
              )}
            </div>
          )}
          <div ref={run} className={seen === ALL ? "lab-run" : "lab-run playing"}>
            <Rounds page={page} seen={seen} picked={picked} onPick={setPicked} onReplay={() => setSeen(seen === ALL ? 0 : ALL)} />
            <HiddenTest page={page} />
          </div>
          {page.tries.length ? (
            <Tries page={page} seen={seen} picked={picked} onPick={setPicked} />
          ) : (
            <div className="zoo-empty">
              {page.rounds ? "These rounds left no record of their candidates. The report holds their results." : "No round has run yet."}
            </div>
          )}
        </>
      )}
    </>
  );
}

// "Does ConvexAdam register lung CT better?" is kept as 2026-12-08-does-convexadam-register-lung.
const named = (goal: string) =>
  [new Date().toLocaleDateString("sv"), ...(goal.toLowerCase().match(/[a-z0-9]{4,}/g) ?? []).slice(0, 4)].join("-").slice(0, 80);

function NewRun({ fabro, onStarted }: { fabro: string; onStarted: () => void }) {
  const [given, setGiven] = useState<string>(); // the name the user wrote over the proposed one
  const [goal, setGoal] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ started: boolean; text: string } | null>(null);
  const name = given ?? named(goal);
  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setNote(null);
    try {
      const run = await postJson<{ run: string; experiment: string }>("/api/fidlab/runs", { experiment: name, goal });
      setNote({ started: true, text: `Run ${run.run} started on ${run.experiment}.` });
      onStarted();
    } catch (error) {
      setNote({ started: false, text: error instanceof Error ? error.message : String(error) });
    } finally {
      setBusy(false);
    }
  }
  return (
    <form className="welcome lab-new" onSubmit={start}>
      <Field />
      <div className="welcome-in">
        <h2 className="welcome-title">
          <label htmlFor="lab-goal">What should it find out?</label>
        </h2>
        <p className="welcome-sub">Ask in plain words. The lab tries candidates round after round and stops for your answer at each gate.</p>
        <div className="composer">
          <textarea
            id="lab-goal"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            rows={4}
            placeholder="Name the method, the kind of images, and what better means. For example: does ConvexAdam align lung CT better with IMPACT features than with MIND, without folding more?"
            autoFocus
            required
          />
          <div className="composer-bar">
            <label>
              Kept as
              <input aria-label="Experiment name" value={name} onChange={(e) => setGiven(e.target.value)} spellCheck={false} required />
            </label>
            <button className="zoo-use" disabled={busy || !goal.trim()}>
              {busy ? "Starting…" : "Start run"}
            </button>
          </div>
        </div>
        {note && (
          <p className={note.started ? "lab-note" : "lab-note err"} role="status">
            {note.text}{" "}
            {note.started && (
              <a href={fabro} target="_blank" rel="noreferrer">
                Answer its gates in Fabro
              </a>
            )}
          </p>
        )}
        <StepPath big label="What a run does" steps={STEPS.map(([key, name]) => ({ key, name, state: "", detail: AHEAD[key] }))} />
      </div>
    </form>
  );
}

// FidLab on its own page: the experiments its checkout records, one experiment's path from its request to its
// hidden test, and a new run started through Fabro.
export default function FidLab() {
  const [nonce, setNonce] = useState(0);
  const { data, error } = useJson<{ configured?: boolean; fabro?: string; experiments: Summary[] }>("/api/fidlab", [nonce]);
  const [picked, setPicked] = useState("");
  const [starting, setStarting] = useState(false);
  const experiments = data?.experiments ?? [];
  const name = picked || experiments[0]?.name || "";
  const unset = data?.configured === false; // the server was given no checkout: the page says how to give it one
  useTitle("FidLab");
  // A run writes its rounds for hours, outside this window: both lists are read again while it is open.
  useEffect(() => {
    const id = setInterval(() => setNonce((n) => n + 1), 10000);
    return () => clearInterval(id);
  }, []);
  return (
    <main className="alone">
      <div className={`zoo lab${unset ? " unset" : ""}${experiments.length === 1 ? " single" : ""}`}>
        <div className="zoo-head">
          <ToStudio />
          <span className="zoo-title">
            FidLab {experiments.length > 1 && <span className="zoo-count">{experiments.length}</span>}
          </span>
          <span className="lab-tag">Experiments on FidOpt's development cases</span>
          {!unset && (
            <button className="zoo-addbtn" aria-pressed={starting} onClick={() => setStarting(!starting)}>
              {starting ? "Back to the experiments" : "New run"}
            </button>
          )}
        </div>
        <div className="lab-body">
          <nav className="lab-list" aria-label="Experiments">
            {experiments.map((e) => {
              const [, day, subject] = dated(e.name) ?? [];
              const [word, tone] = mark(e);
              return (
                <button
                  key={e.name}
                  className={!starting && e.name === name ? "lab-item on" : "lab-item"}
                  onClick={() => {
                    setPicked(e.name);
                    setStarting(false);
                  }}
                >
                  <b>{subject ?? e.name}</b>
                  <small title={e.family}>{[day ?? "Study", e.family].filter(Boolean).join(" · ")}</small>
                  <span className={`lab-mark ${tone}`}>{word}</span>
                </button>
              );
            })}
          </nav>
          <section className="lab-page">
            {starting ? (
              <NewRun fabro={data?.fabro ?? ""} onStarted={() => setNonce((n) => n + 1)} />
            ) : name ? (
              <Experiment key={name} name={name} tick={nonce} />
            ) : unset ? (
              <div className="zoo-empty">
                FidLab is not connected to this server. Start it with <code>KONFAI_STUDIO_FIDLAB</code> set to your FidLab
                checkout, and its experiments open here.
              </div>
            ) : (
              <div className="zoo-empty" role={error ? "alert" : undefined}>
                {error ?? (data ? "This checkout holds no experiment yet. Start a run." : "Reading the experiments…")}
              </div>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}
