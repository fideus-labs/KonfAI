// SPDX-License-Identifier: Apache-2.0

import { memo, useEffect, useRef, useState, type CSSProperties } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import Field from "./Field";
import FolderBrowser from "./FolderBrowser";
import { ArrowIcon, FileIcon, FolderIcon, LinkIcon, SlidersIcon } from "./icons";
import { StepPath, plural } from "./page";
import { VOLUME_FILE_RE } from "./recorded.mjs";
import { failure, getJson, postJson } from "./api";
import { readSSE } from "./sse";
import { jobState } from "./status";

type Part =
  | { kind: "text"; text: string }
  | { kind: "error"; text: string }
  | { kind: "tool"; name: string; input: unknown; status: "running" | "done" | "error"; preview: string };

type Msg =
  | { id: number; role: "user"; text: string }
  | { id: number; role: "assistant"; parts: Part[] };

let nextId = 1;

// Chat transcripts persist per task so a page reload keeps the conversation (the agent, still running
// server-side, keeps its own context). Local, single-user: localStorage is enough.
const storeKey = (session: string) => `konfai-studio:chat:${session}`;

// Experiment ids are reused (a deleted experiment-1 frees the id), and the draft always reuses "__new__",
// so a fresh experiment must drop any stale chat left in localStorage under that key.
// A volume the assistant names by its absolute path, in inline code, opens in the viewer. One object for every
// render: a component made per render would remount each inline code at every token of a streamed answer.
const PATH_LINKS: Components = {
  code: ({ node: _node, children, ...rest }) => {
    const code = <code {...rest}>{children}</code>;
    return typeof children === "string" && children.startsWith("/") && VOLUME_FILE_RE.test(children) ? (
      <button className="path-link" title="Open in the viewer" data-path={children}>
        {code}
      </button>
    ) : (
      code
    );
  },
};

// The page renders on every event of a run's feed: an answer is parsed again only when its text changed.
const Markdown = memo(({ text }: { text: string }) => (
  <ReactMarkdown remarkPlugins={[remarkGfm]} components={PATH_LINKS}>
    {text}
  </ReactMarkdown>
));

export function clearChat(session: string): void {
  try {
    localStorage.removeItem(storeKey(session));
  } catch {
    /* localStorage unavailable: nothing persisted anyway */
  }
}

function loadMessages(session: string): Msg[] {
  try {
    const saved = JSON.parse(localStorage.getItem(storeKey(session)) || "[]") as Msg[];
    for (const m of saved) if (m.id >= nextId) nextId = m.id + 1; // keep new ids unique
    return saved;
  } catch {
    return [];
  }
}

// The next moves come from the server's workflow state machine (label + the full prompt the click sends).
type Move = { label: string; prompt: string };
type Choice = { id: string; label: string };
export type Brain = { id: string; label: string; detail?: string; available: boolean; models?: Choice[]; efforts?: Choice[] };
type Job = { run: string; kind: string; status: string };

// What the server knows of an experiment: its stage, and what its workspace already holds.
type Flow = {
  stage?: string;
  dataset?: string;
  groups?: string[];
  app?: string;
  checkpoints?: number;
  predictions?: number;
  metrics?: number;
  inspections?: number; // KonfAI Scout reports
  diagnosis?: { kind?: string }; // of the job that put the experiment in the failed stage
};

// A run stopped on purpose lands in the failed stage too: the diagnosis tells it from a failure.
const stopped = (flow: Flow) => flow.stage === "failed" && flow.diagnosis?.kind === "cancelled";

// An experiment's path, in the order the work is done. Each step is a fact about the workspace, not a
// stage of the conversation: an app run has predictions and no checkpoint, and says so.
const STEPS = ["data", "model", "predictions", "scores"] as const;
type Step = (typeof STEPS)[number];
const STEP_LABEL: Record<Step, string> = { data: "Data", model: "Model", predictions: "Predictions", scores: "Scores" };
// The step a job of each kind writes.
const JOB_STEP: Record<string, Step> = {
  train: "model",
  finetune: "model",
  prediction: "predictions",
  infer: "predictions",
  pipeline: "predictions",
  uncertainty: "predictions",
  evaluation: "scores",
  evaluate: "scores",
  scout: "scores",
  fidopt: "scores",
};

// The first few names: a folder of loose files has one group per file, hundreds of them.
const some = (names: string[], keep = 4) => names.slice(0, keep).join(", ") + (names.length > keep ? ` +${names.length - keep}` : "");

// What the experiment's job says of it: live while it runs, failed when it failed of itself.
const tone = (flow: Flow) => (flow.stage === "running" ? "live" : flow.stage === "failed" && !stopped(flow) ? "failed" : "");

function pathOf(flow: Flow, jobKind: string): { key: Step; name: string; state: "done" | "at" | "live" | "failed" | "todo"; detail: string }[] {
  const have: Record<Step, boolean> = {
    data: !!flow.dataset,
    model: (flow.checkpoints ?? 0) > 0 || !!flow.app,
    predictions: (flow.predictions ?? 0) > 0,
    scores: (flow.metrics ?? 0) + (flow.inspections ?? 0) > 0,
  };
  const detail: Record<Step, string> = {
    data: flow.dataset ? [datasetLabel(flow.dataset), some(flow.groups ?? [])].filter(Boolean).join(" · ") : "no dataset yet",
    // An app of this machine is named by its folder; a published one keeps its whole reference.
    model: flow.app ? (flow.app.startsWith("/") ? datasetLabel(flow.app) : flow.app) : flow.checkpoints ? plural(flow.checkpoints, "checkpoint") : "not trained yet",
    predictions: flow.predictions ? plural(flow.predictions, "run") : "none yet",
    scores:
      [flow.metrics && plural(flow.metrics, "evaluation"), flow.inspections && plural(flow.inspections, "inspection")]
        .filter(Boolean)
        .join(" · ") || "none yet",
  };
  const working = flow.stage === "running" || flow.stage === "failed";
  // Where the experiment is at: the step its job writes, else the first one missing past what it holds.
  // An experiment that only inspected a result holds scores and nothing before them, and is at no step.
  const reached = STEPS.reduce((last, s, i) => (have[s] ? i : last), -1);
  const at = working ? JOB_STEP[jobKind] : STEPS[reached + 1];
  return STEPS.map((step) => ({
    key: step,
    name: STEP_LABEL[step],
    state: step === at ? tone(flow) || "at" : have[step] ? "done" : "todo",
    detail: detail[step],
  }));
}


// What the assistant is asked once it has read the dataset, for the two ways that start from one.
const AGREE = "Run nothing before I agree.";
const REFINE_GOAL = `Then list the published apps that fit it and propose the one to refine on it: a fine-tuning, or for a registration the preset and what to tune in it, scored on the same cases before and after. ${AGREE}`;
const TRAIN_GOAL = `Then propose a training on it from scratch: the model, the losses and the validation split. ${AGREE}`;
const PREPARE_GOAL = `Then ask me what the prepared dataset should hold (spacing, crop, intensity range, format) and propose the TRANSFORM workflow that writes it. ${AGREE}`;

// The three ways to a result, by what each asks of the user first: a published model as it is, one refined
// on their own cases, a model trained on their dataset. The last two hand the assistant the dataset and a goal.
const WAYS = [
  ["No training", "Use a published model", "Segment, synthesise or register with a model that is already trained.", ""],
  ["A few cases", "Refine one on your data", "Fine-tune a published model on your cases, or tune a registration preset on your pairs.", REFINE_GOAL],
  ["A dataset", "Train your own", "Point to the folder. Studio reads it, writes the config, checks it and trains.", TRAIN_GOAL],
] as const;
const INSPECT_PROMPT = "I have a result to check with KonfAI Scout. Ask me for the files you need.";
const SCORE_PROMPT = "I have predictions and their references to compare. Ask me for the two folders, then propose the evaluation.";

// The languages offered for dictation, by the tag the browser's recognition takes; each is named in itself.
const MIC_LANGS = ["en-US", "fr-FR", "de-DE", "es-ES", "it-IT", "pt-PT", "nl-NL", "zh-CN", "ja-JP"];
const langName = (tag: string) => new Intl.DisplayNames([tag], { type: "language" }).of(tag.split("-")[0]) ?? tag;
const MIC_LANG_KEY = "konfai-studio:dictation-language";

// Why the browser's speech recognition stopped, in the user's terms. A dictation the user stops is no error.
const MIC_ERRORS: Record<string, string> = {
  aborted: "",
  "no-speech": "Nothing was heard. Check the microphone the browser uses, then try again.",
  "audio-capture": "No microphone was found.",
  "not-allowed": "The microphone is blocked for this page: allow it in the address bar, then try again.",
  "service-not-allowed": "The microphone is blocked for this page: allow it in the address bar, then try again.",
  network: "The browser's speech service did not answer. It needs a connection, and Chromium ships without one: use Chrome or Edge.",
};

// The workflow stage, said in the conversation's head so the user can see where the experiment stands.
const STAGE_LABEL: Record<string, string> = {
  dataset_inspection: "Reading the dataset",
  action_selection: "Choosing a route",
  app_selection: "Choosing an app",
  configuration: "Writing the config",
  running: "Running",
  failed: "Failed",
  completed: "Done",
  checkpoint_selection: "Choosing a checkpoint",
  prediction: "Predictions ready",
  evaluation: "Scores ready",
  result_review: "Reviewing the result",
};

function deviceLabel(device: string): string {
  if (device === "cpu") return "CPU";
  if (device === "auto") return "Auto";
  const gs = device.split(",").filter(Boolean);
  return `GPU ${gs.join(",")}`;
}

// Recent-dataset chip label. KonfAI datasets conventionally END in a directory named "Dataset",
// so the basename alone made every chip read the same; the parent is what tells them apart.
function datasetLabel(path: string): string {
  const segs = path.split("/").filter(Boolean);
  const last = segs[segs.length - 1] || path;
  return last === "Dataset" && segs.length > 1 ? `${segs[segs.length - 2]}/${last}` : last;
}

// Compute-device picker for the composer: Auto / CPU are exclusive; GPUs multi-select (DDP).
function DevicePicker({ device, gpus, onDevice }: { device: string; gpus: number[]; onDevice: (v: string) => void }) {
  const [open, setOpen] = useState(false);
  const selected = new Set(device.split(",").filter((p) => /^\d+$/.test(p)).map(Number));
  const toggleGpu = (idx: number) => {
    const next = new Set(selected);
    if (next.has(idx)) next.delete(idx);
    else next.add(idx);
    onDevice(next.size ? [...next].sort((a, b) => a - b).join(",") : "auto");
  };
  return (
    <div className="cbar-dev">
      <button
        type="button"
        className="cbar-sel"
        title="Which device(s) this experiment's jobs run on"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="cbar-k">Device</span>
        {deviceLabel(device)}
      </button>
      {open && (
        <>
          <div className="attach-back" onClick={() => setOpen(false)} />
          <div className="dev-pop">
            <button className={device === "auto" ? "dev-opt on" : "dev-opt"} onClick={() => { onDevice("auto"); setOpen(false); }}>
              Auto
            </button>
            <button className={device === "cpu" ? "dev-opt on" : "dev-opt"} onClick={() => { onDevice("cpu"); setOpen(false); }}>
              CPU
            </button>
            {gpus.length > 0 && <div className="dev-sep">GPUs · multi-select</div>}
            {gpus.map((idx) => (
              <button key={idx} className={selected.has(idx) ? "dev-opt on" : "dev-opt"} onClick={() => toggleGpu(idx)}>
                <span className="dev-check">{selected.has(idx) ? "✓" : ""}</span> GPU {idx}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

// What each backend needs before it can answer. Claude Code authenticates through its own CLI, so it
// asks for nothing; the other two are plugged in here rather than through the environment Studio was
// started with, which meant restarting the server to change a key.
const LLM_FIELDS: Record<string, { name: string; label: string; placeholder: string; secret?: boolean }[]> = {
  anthropic: [{ name: "anthropic_api_key", label: "API key", placeholder: "sk-ant-…", secret: true }],
  openai: [
    { name: "base_url", label: "Server URL", placeholder: "http://localhost:8000/v1" },
    { name: "local_api_key", label: "API key", placeholder: "optional", secret: true },
  ],
};

// Plug in the selected backend: type its credentials, save, and the answer says whether it is usable.
function LlmConnect({
  brain,
  available,
  detail,
  onConnect,
}: {
  brain: string;
  available: boolean;
  detail: string; // what this backend still needs, e.g. "pip install openai": credentials are not always it
  onConnect: (fields: Record<string, string>) => Promise<boolean>;
}) {
  const [open, setOpen] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [note, setNote] = useState("");
  const fields = LLM_FIELDS[brain] ?? [];
  if (fields.length === 0) return null;

  async function save() {
    setNote("saving…");
    try {
      setNote((await onConnect(values)) ? "connected ✓" : "saved: the backend still reports unavailable");
    } catch {
      setNote("could not save");
    }
  }

  return (
    <div className="cbar-dev">
      <button
        type="button"
        className={available ? "cbar-sel" : "cbar-sel warn"}
        title={available ? "Change this backend's credentials" : detail || "This backend cannot answer yet"}
        onClick={() => setOpen((o) => !o)}
      >
        {available ? "⚙" : "Connect…"}
      </button>
      {open && (
        <>
          <div className="attach-back" onClick={() => setOpen(false)} />
          <div className="dev-pop llm-pop">
            {!available && detail && <div className="llm-note">{detail}</div>}
            {fields.map((f) => (
              <label key={f.name} className="llm-field">
                <span>{f.label}</span>
                <input
                  type={f.secret ? "password" : "text"}
                  placeholder={f.placeholder}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((v) => ({ ...v, [f.name]: e.target.value }))}
                  onKeyDown={(e) => e.key === "Enter" && save()}
                />
              </label>
            ))}
            <button className="dev-opt" onClick={save}>
              Save and connect
            </button>
            {note && <div className="llm-note">{note}</div>}
          </div>
        </>
      )}
    </div>
  );
}

const attachPrompt = (ref: string) =>
  `I'm attaching the file at ${ref} as context for this experiment. Read it and tell me what it contains and how it applies to my task. If it's a research paper, reproduce its method as a KonfAI experiment: author the config and explain your choices, validate it, but don't launch training until I confirm.`;

export default function Chat({
  session,
  title,
  active,
  inject,
  recentFiles = [],
  onVolume,
  onOpenPath,
  onTitle,
  onAttach,
  draft = "",
  onSubmit,
  onBusy,
  onPickDataset,
  datasetRecent,
  onChooseDataset,
  onOpenZoo,
  llm,
  runStatus,
  device,
  gpus,
  onDevice,
}: {
  session: string;
  title?: string; // the experiment's name; a draft has none yet
  active: boolean;
  inject?: { text: string; nonce: number };
  recentFiles?: string[];
  onVolume?: (path: string, compare?: string | null) => void;
  onOpenPath?: (path: string) => void; // the user clicked a volume's path in the conversation
  onTitle?: (title: string) => void;
  onAttach?: (ref: string) => void;
  draft?: string; // what the composer holds when it opens
  onSubmit?: (text: string) => boolean; // intercept the send (a draft materialises into a task)
  onBusy?: (busy: boolean) => void; // report "the agent is working" up to the rail
  onPickDataset?: (goal?: string) => void; // open the dataset browser, on what the user wants from the dataset
  datasetRecent?: string[];
  onChooseDataset?: (path: string) => void; // pick a recent dataset directly
  onOpenZoo?: () => void; // open the App Zoo window
  llm?: {
    brains: Brain[];
    brain: string;
    model: string;
    modelText: string;
    effort: string;
    onBrain: (id: string) => void;
    onModel: (id: string) => void;
    onEffort: (id: string) => void;
    onModelText: (s: string) => void;
    onConnect: (fields: Record<string, string>) => Promise<boolean>;
  };
  runStatus?: string; // the latest job's status: a run starting or ending moves the experiment on
  device?: string; // 'auto' | 'cpu' | GPU indices '0'/'0,1'
  gpus?: number[]; // available GPU indices
  onDevice?: (val: string) => void;
}) {
  const [messages, setMessages] = useState<Msg[]>(() => loadMessages(session));
  const [input, setInput] = useState(draft);
  const [busy, setBusy] = useState(false);
  const [flow, setFlow] = useState<Flow>({});
  const [jobs, setJobs] = useState<Job[]>([]); // newest first; the first one's kind is the step a running job writes
  const [nextPrompts, setNextPrompts] = useState<Move[]>([]); // the workflow's next moves: button + full prompt
  const [attaching, setAttaching] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false); // a narrow composer: the assistant, its model, its effort and the device in one popover
  const [attachText, setAttachText] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const [listening, setListening] = useState(false);
  const [micNote, setMicNote] = useState(""); // why dictation did not start, or stopped
  // The language dictation listens for. The browser's own is only a first guess: a French speaker with an
  // English browser was transcribed as English.
  const [micLang, setMicLang] = useState(() => localStorage.getItem(MIC_LANG_KEY) || navigator.language || "en-US");
  const [dragOver, setDragOver] = useState(false);
  const logRef = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const recRef = useRef<any>(null);
  const ctrlRef = useRef<AbortController | null>(null);
  const busyRef = useRef(false); // the truth `send` reads: its own closure's `busy` is a render behind
  const queued = useRef<string[]>([]); // typed while the agent worked; sent in order once it is free

  // Abort an in-flight turn if this task is unmounted (e.g. the experiment is deleted mid-response),
  // so the read loop stops and stops writing back into the parent's state for a dead session.
  useEffect(() => () => ctrlRef.current?.abort(), []);

  // The transcript in localStorage is per device: an experiment driven in another browser shows empty
  // here. The server records every turn it streams: more turns than this browser has seen means its
  // copy wins; otherwise the local one is at least as complete and richer.
  useEffect(() => {
    let stale = false;
    getJson(`/api/chat/history?session=${encodeURIComponent(session)}`)
      .then((d) => {
        if (stale) return;
        const server = (d.messages ?? []) as ({ role: "user"; text?: string } | { role: "assistant"; parts?: Part[] })[];
        setMessages((local) => {
          const turns = (list: { role: string }[]) => list.filter((m) => m.role === "user").length;
          if (busyRef.current || turns(server) <= turns(local)) return local; // a turn in flight owns the list
          return server.map((m) =>
            m.role === "user"
              ? { id: nextId++, role: "user" as const, text: m.text ?? "" }
              : { id: nextId++, role: "assistant" as const, parts: m.parts ?? [] },
          );
        });
      })
      .catch(() => {}); // offline or old server: the local copy stands
    return () => {
      stale = true;
    };
  }, [session]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [messages]);

  useEffect(() => {
    onBusy?.(busy);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [busy]);

  useEffect(() => {
    try {
      localStorage.setItem(storeKey(session), JSON.stringify(messages.slice(-200)));
    } catch {
      /* quota / private mode: degrade silently */
    }
  }, [session, messages]);

  // On (re)load the workflow state lives server-side, so the next moves come back with it instead of the
  // bar resetting to the generic starters. Re-read on a job starting or ending too: that is the experiment
  // moving stage without a turn, and the bar would otherwise offer the previous stage's actions.
  useEffect(() => {
    if (!active) return; // every experiment's chat is mounted
    let cancelled = false;
    getJson<{ workflow?: Flow; moves?: Move[]; jobs?: Job[] }>(`/api/experiment?session=${encodeURIComponent(session)}`)
      .then((d) => {
        if (cancelled) return;
        setFlow(d.workflow ?? {});
        setJobs(d.jobs ?? []);
        if (d.moves?.length) setNextPrompts(d.moves);
      })
      .catch(() => {
        /* a task with no workspace yet: the starters cover it */
      });
    return () => {
      cancelled = true;
    };
  }, [active, session, runStatus]);

  // A dataset chosen for this task injects an "inspect it" message into the conversation.
  useEffect(() => {
    if (inject && inject.nonce > 0) send(inject.text);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inject?.nonce]);

  function patchAssistant(id: number, fn: (parts: Part[]) => Part[]) {
    setMessages((prev) =>
      prev.map((m) => (m.id === id && m.role === "assistant" ? { ...m, parts: fn(m.parts) } : m)),
    );
  }

  // Stop asks the AGENT to stop, it does not just hang up on it: aborting the fetch leaves its tools
  // firing until the next message rebuilds the agent.
  function stop() {
    postJson("/api/chat/interrupt", { session }).catch(() => {
      /* a backend without the channel: the turn ends on its own */
    });
  }

  // `shown` marks a message already in the transcript: one queued while the agent was working, and sent
  // for real once it finished.
  async function send(override?: string, shown = false) {
    const text = (override ?? input).trim();
    if (!text) return;
    if (busyRef.current) {
      // Typing while it works is a correction ("not that checkpoint", "stop after this one"), so the
      // turn is cut short and the correction goes in as the next one. A tool already in flight still
      // finishes; if the backend cannot interrupt, this simply waits for the turn to end.
      queued.current.push(text);
      if (override === undefined) setInput("");
      setMessages((prev) => [...prev, { id: nextId++, role: "user", text }]);
      postJson("/api/chat/interrupt", { session }).catch(() => {
        /* nothing to interrupt, or a backend without the channel: the queue covers it */
      });
      return;
    }
    if (onSubmit?.(text)) return; // a draft: the parent creates the task and re-sends there, or fails and the text stays
    if (override === undefined) setInput("");
    busyRef.current = true;
    setBusy(true);
    setNextPrompts([]); // superseded by this turn's own moves
    if (!shown) setMessages((prev) => [...prev, { id: nextId++, role: "user", text }]);
    const aid = nextId++;
    setMessages((prev) => [...prev, { id: aid, role: "assistant", parts: [] }]);

    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session }),
        signal: ctrl.signal,
      });
      // A refusal (401, 422...) is not a stream: its reason is shown and the message comes back to resend.
      if (!resp.ok) throw await failure(resp);
      for await (const ev of readSSE(resp)) handleEvent(aid, ev);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) {
        patchAssistant(aid, (p) => [...p, { kind: "error", text: String(e) }]);
        setInput((v) => v || text);
      }
    } finally {
      // The answer was done before its stream ended (the title came last): the next turn may be under way.
      if (ctrlRef.current === ctrl) {
        busyRef.current = false;
        setBusy(false);
        const next = queued.current.shift();
        if (next !== undefined) void send(next, true); // whatever was typed while this turn ran
      }
    }
  }

  function handleEvent(aid: number, ev: Record<string, unknown>) {
    const type = ev.type as string;
    if (type === "text") {
      patchAssistant(aid, (parts) => {
        const last = parts[parts.length - 1];
        if (last && last.kind === "text") {
          return [...parts.slice(0, -1), { kind: "text", text: last.text + (ev.text as string) }];
        }
        return [...parts, { kind: "text", text: ev.text as string }];
      });
    } else if (type === "tool_call") {
      const name = ev.name as string;
      patchAssistant(aid, (parts) => [...parts, { kind: "tool", name, input: ev.input, status: "running", preview: "" }]);
    } else if (type === "tool_result") {
      patchAssistant(aid, (parts) => {
        const copy = [...parts];
        for (let i = copy.length - 1; i >= 0; i--) {
          const p = copy[i];
          if (p.kind === "tool" && p.name === ev.name && p.status === "running") {
            copy[i] = { ...p, status: ev.ok ? "done" : "error", preview: ev.preview as string };
            break;
          }
        }
        return copy;
      });
    } else if (type === "volume") {
      onVolume?.(ev.path as string, (ev.compare as string | null) ?? null);
    } else if (type === "done") {
      // The agent has finished; what still comes down this stream (the title) is a side call nobody is
      // waiting on. Both flags clear together: releasing only the visible one left the composer open
      // while `send` still believed a turn was running, so a message typed here was queued behind the
      // side call AND fired an interrupt at an agent that had already stopped.
      busyRef.current = false;
      setBusy(false);
    } else if (type === "state") {
      setFlow(ev as Flow);
    } else if (type === "next_prompts") {
      setNextPrompts((ev.prompts as Move[]) ?? []);
    } else if (type === "title") {
      onTitle?.(ev.title as string);
    } else if (type === "error") {
      patchAssistant(aid, (parts) => [...parts, { kind: "error", text: ev.message as string }]);
    }
  }

  function attach(ref: string) {
    const value = ref.trim();
    setAttaching(false);
    setBrowsing(false);
    setAttachText("");
    if (!value) return;
    onAttach?.(value);
    send(attachPrompt(value));
  }

  // Accept anything dropped and route it to the LLM. A local folder becomes a dataset; a local file
  // (paper, config) is attached; a URL / arXiv id goes through the read-and-reproduce flow; any other
  // text (a link, a note, a snippet) is dropped into the composer so it rides the next message.
  async function stat(path: string): Promise<{ exists: boolean; is_dir: boolean }> {
    try {
      return await getJson<{ exists: boolean; is_dir: boolean }>(`/api/stat?path=${encodeURIComponent(path)}`);
    } catch {
      return { exists: false, is_dir: false };
    }
  }

  async function onDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragOver(false);
    // getData must be read synchronously, before any await
    const raw = (e.dataTransfer.getData("text/uri-list") || e.dataTransfer.getData("text/plain") || "").trim();
    if (!raw) return;
    let first = raw.split(/\r?\n/).find((l) => l && !l.startsWith("#")) ?? "";

    if (first.startsWith("file://")) first = decodeURIComponent(first.replace(/^file:\/\/(localhost)?/, ""));
    const looksLocal = first.startsWith("/") || /^[A-Za-z]:[\\/]/.test(first);
    if (looksLocal) {
      const d = await stat(first);
      if (d.exists && d.is_dir) return onChooseDataset?.(first);
      if (d.exists) return attach(first);
    }
    if (/^https?:\/\//i.test(first) || /arxiv\.org|^\d{4}\.\d{4,5}(v\d+)?$/i.test(first)) return attach(first);

    setInput((v) => (v ? `${v}\n${raw}` : raw));
  }

  // Voice dictation via the browser's Web Speech API: no dependency, nothing leaves the device beyond the
  // browser's own speech service. Where it cannot work the microphone stays clickable and says why: a
  // greyed button explains nothing.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const SpeechRecognition = (typeof window !== "undefined" && ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition)) || null;
  const micBlocked = !SpeechRecognition
    ? "Dictation uses the browser's speech recognition, which this browser does not have. Open Studio in Chrome or Edge to dictate."
    : !window.isSecureContext
      ? // Over plain http on a LAN address the API is present and the permission denied without a prompt.
        "The browser allows the microphone on https or localhost only. Open Studio as localhost (an SSH tunnel does) to dictate."
      : "";

  function toggleDictation() {
    if (listening) {
      recRef.current?.stop();
      return;
    }
    setMicNote(micBlocked);
    if (micBlocked) return;
    try {
      const rec = new SpeechRecognition();
      rec.lang = micLang;
      rec.interimResults = true;
      rec.continuous = true;
      const base = input ? input.trim() + " " : "";
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onresult = (e: any) => {
        let text = "";
        for (let i = 0; i < e.results.length; i++) text += e.results[i][0].transcript;
        setInput(base + text);
      };
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onerror = (e: any) => {
        setListening(false);
        setMicNote(MIC_ERRORS[e?.error] ?? `Dictation stopped: ${e?.error ?? "unknown error"}.`);
      };
      rec.onend = () => setListening(false);
      recRef.current = rec;
      setListening(true);
      rec.start();
    } catch {
      setListening(false);
      setMicNote("Dictation could not start in this browser.");
    }
  }

  const lastId = messages[messages.length - 1]?.id;

  const stage = flow.stage ?? "";
  // An experiment has started once its workspace holds anything: a dataset, a model, a result, a job.
  const jobKind = jobs[0]?.kind ?? "";
  const started = !!(flow.dataset || flow.app || flow.checkpoints || flow.predictions || flow.metrics || jobKind);
  // The path is the road from data to scores. An experiment that only inspected a result is not on it.
  const onPath = !!(flow.dataset || flow.app || flow.checkpoints || flow.predictions);
  // What is chosen in the composer, said on the one pill a narrow composer keeps: the assistant, then only
  // what departs from its defaults.
  const brainNow = llm?.brains.find((b) => b.id === llm.brain);
  const chosen = [
    brainNow?.label,
    brainNow?.models?.find((m) => m.id && m.id === llm?.model)?.label ?? llm?.model,
    brainNow?.efforts?.find((e) => e.id && e.id === llm?.effort)?.label,
    device && device !== "auto" && deviceLabel(device),
  ].filter(Boolean);

  return (
    <section className={active ? "pane chat" : "pane chat hidden"}>
      {title && (
        <header className="chat-head">
          <span className="chat-title" title={title}>
            {title}
          </span>
          {stage && STAGE_LABEL[stage] && (
            <span className={`chat-stage ${tone(flow)}`}>
              {stopped(flow) ? "Stopped" : STAGE_LABEL[stage]}
            </span>
          )}
          {onPath && messages.length > 0 && <StepPath steps={pathOf(flow, jobKind)} />}
        </header>
      )}
      <div className="log" ref={logRef}>
        {messages.length === 0 && !started && (
          <div className="welcome">
            <Field />
            <div className="welcome-in">
              <h1 className="welcome-title" style={{ "--i": 0 } as CSSProperties}>
                Imaging models, in plain words
              </h1>
              <p className="welcome-sub" style={{ "--i": 1 } as CSSProperties}>
                Say what you want. Studio writes the config, runs it on this machine and shows you the result.
              </p>
              <div className="routes" style={{ "--i": 2 } as CSSProperties}>
                {WAYS.map(([need, title, text, goal]) => (
                  <button key={title} className="route" onClick={() => (goal ? onPickDataset?.(goal) : onOpenZoo?.())}>
                    <span className="route-from">{need}</span>
                    <b>{title}</b>
                    <span className="route-text">{text}</span>
                    <ArrowIcon className="route-go" />
                  </button>
                ))}
              </div>
              <div className="welcome-recent" style={{ "--i": 3 } as CSSProperties}>
                <span className="welcome-recent-lead">Also</span>
                <button className="chip-prompt" onClick={() => send(INSPECT_PROMPT)}>
                  Inspect a result
                </button>
                <button className="chip-prompt" onClick={() => onPickDataset?.(PREPARE_GOAL)}>
                  Prepare a dataset
                </button>
                <button className="chip-prompt" onClick={() => send(SCORE_PROMPT)}>
                  Score predictions
                </button>
              </div>
              {datasetRecent && datasetRecent.length > 0 && (
                <div className="welcome-recent" style={{ "--i": 4 } as CSSProperties}>
                  <span className="welcome-recent-lead">Recent datasets</span>
                  {datasetRecent.slice(0, 4).map((d) => (
                    <button key={d} className="welcome-recent-item" onClick={() => onChooseDataset?.(d)} title={d}>
                      {datasetLabel(d)}
                    </button>
                  ))}
                </div>
              )}
              <div className="welcome-or" style={{ "--i": 5 } as CSSProperties}>
                or describe the task below
              </div>
            </div>
          </div>
        )}
        {messages.length === 0 && started && (
          // An experiment driven from elsewhere (the MCP server, a terminal) holds work and no conversation:
          // it opens on what it holds and what can come next, not on the invitation to start one.
          <div className="overview welcome-in">
            {onPath && (
              <>
                <div className="eyebrow" style={{ "--i": 0 } as CSSProperties}>
                  Where this experiment stands
                </div>
                <StepPath steps={pathOf(flow, jobKind)} big />
              </>
            )}
            {jobs.length > 0 && (
              <>
                <div className="eyebrow" style={{ "--i": 1 } as CSSProperties}>
                  Latest jobs
                </div>
                <ul className="jobs" style={{ "--i": 1 } as CSSProperties}>
                  {jobs.slice(0, 4).map((j) => (
                    <li key={`${j.kind}:${j.run}`}>
                      <i className={`st-${jobState(j.status)}`} />
                      <b title={j.run}>{j.run}</b>
                      <span>{j.kind}</span>
                      <span className="jobs-status">{j.status}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
            {nextPrompts.length > 0 && (
              <>
                <div className="eyebrow" style={{ "--i": 2 } as CSSProperties}>
                  What can come next
                </div>
                <div className="routes moves" style={{ "--i": 3 } as CSSProperties}>
                  {nextPrompts.map((m) => (
                    <button key={m.label} className="route" disabled={busy} title={m.prompt} onClick={() => send(m.prompt)}>
                      <b>{m.label}</b>
                      <ArrowIcon className="route-go" />
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>
        )}
        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="u">
              {m.text}
            </div>
          ) : (
            <div key={m.id} className="a">
              <div className="who">KonfAI</div>
              {m.parts.length === 0 && busy && m.id === lastId ? (
                <div className="thinking" aria-label="waiting for the model">
                  <i />
                  <i />
                  <i />
                </div>
              ) : (
                m.parts.map((p, i) =>
                  p.kind === "text" ? (
                    <div
                      key={i}
                      className="text md"
                      onClick={(e) => {
                        const path = (e.target as HTMLElement).closest<HTMLElement>(".path-link")?.dataset.path;
                        if (path) onOpenPath?.(path);
                      }}
                    >
                      <Markdown text={p.text} />
                    </div>
                  ) : p.kind === "error" ? (
                    <div key={i} className="err">
                      ⚠ {p.text}
                    </div>
                  ) : (
                    <details key={i} className={`tool ${p.status}`} open={p.status === "error" || undefined}>
                      <summary className="th">
                        <span className="d" />
                        <span className="nm">{p.name}</span>
                        <span className="gist">{JSON.stringify(p.input ?? {}).slice(1, -1)}</span>
                        <span className="st">{p.status === "running" ? "running…" : p.status}</span>
                      </summary>
                      <pre>{p.preview || JSON.stringify(p.input)}</pre>
                    </details>
                  ),
                )
              )}
            </div>
          ),
        )}
      </div>
      {!busy &&
        // The assistant writes these at the end of its own reply, so they arrive with it: the button shows the label,
        // the click sends the prompt. `done` releases the composer before the server has sent them, and an empty bar
        // for that instant beats wrong buttons. Before the first message the start page already offers the ways in.
        messages.length > 0 &&
        nextPrompts.length > 0 && (
          <div className="suggest">
            <span className="suggest-lead">Next</span>
            {nextPrompts.map((c) => (
              <button key={c.label} className="chip-prompt" title={c.prompt} onClick={() => send(c.prompt)}>
                {c.label}
              </button>
            ))}
          </div>
        )}
      <div
        className={dragOver ? "composer drag" : "composer"}
        onDragOver={(e) => {
          e.preventDefault();
          if (!dragOver) setDragOver(true);
        }}
        onDragLeave={(e) => {
          if (e.currentTarget === e.target) setDragOver(false);
        }}
        onDrop={onDrop}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send();
            }
          }}
          aria-label="Message to the assistant"
          placeholder="Describe a task…"
        />
        {dragOver && <div className="drag-hint">Drop anything: a dataset, a paper, a link or notes</div>}
        {micNote && (
          <div className="llm-note" role="status">
            {micNote}
          </div>
        )}
        <div className="composer-bar">
          <button
            className="cbtn"
            onClick={() => setAttaching((a) => !a)}
            title="Attach a dataset, a file or a link"
            aria-label="Attach"
            aria-expanded={attaching}
          >
            +
          </button>
          <div className={settingsOpen ? "cbar-settings open" : "cbar-settings"}>
          {llm && (
            <div className="cbar-llm">
              <select
                className="cbar-sel"
                value={llm.brain}
                onChange={(e) => llm.onBrain(e.target.value)}
                title="Which model runs the assistant"
                aria-label="Assistant"
              >
                {/* An unavailable backend stays selectable: selecting it is how its Connect…
                    control is reached to add the missing credentials. */}
                {llm.brains.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.label}
                    {b.available ? "" : ": unavailable"}
                  </option>
                ))}
              </select>
              {(brainNow?.models ?? []).length > 0 ? (
                <select className="cbar-sel" value={llm.model} onChange={(e) => llm.onModel(e.target.value)} title="Model" aria-label="Model">
                  {(brainNow?.models ?? []).map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  className="cbar-sel cbar-model-free"
                  value={llm.modelText}
                  placeholder="model…"
                  aria-label="Model"
                  onChange={(e) => llm.onModelText(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && llm.onModel(llm.modelText.trim())}
                  onBlur={() => llm.modelText.trim() !== llm.model && llm.onModel(llm.modelText.trim())}
                />
              )}
              <select
                className="cbar-sel"
                value={llm.effort}
                onChange={(e) => llm.onEffort(e.target.value)}
                title="How hard the model works on a turn: more effort checks more and takes longer"
                aria-label="Effort"
              >
                {(brainNow?.efforts ?? []).map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.label}
                  </option>
                ))}
              </select>
              <LlmConnect
                brain={llm.brain}
                available={brainNow?.available ?? false}
                detail={brainNow?.detail ?? ""}
                onConnect={llm.onConnect}
              />
            </div>
          )}
          {onDevice && <DevicePicker device={device ?? "auto"} gpus={gpus ?? []} onDevice={onDevice} />}
          {SpeechRecognition && (
            <select
              className="cbar-sel"
              value={micLang}
              onChange={(e) => {
                setMicLang(e.target.value);
                localStorage.setItem(MIC_LANG_KEY, e.target.value);
              }}
              title="The language dictation listens for"
              aria-label="Dictation language"
            >
              {(MIC_LANGS.includes(micLang) ? [] : [micLang]).concat(MIC_LANGS).map((tag) => (
                <option key={tag} value={tag}>
                  Dictation: {langName(tag)}
                </option>
              ))}
            </select>
          )}
          </div>
          {settingsOpen && <div className="cbar-settings-back" onClick={() => setSettingsOpen(false)} />}
          <button
            className={settingsOpen ? "cbar-sel cbar-gear on" : "cbar-sel cbar-gear"}
            onClick={() => setSettingsOpen((o) => !o)}
            aria-label="Assistant settings: model, effort and device"
            aria-expanded={settingsOpen}
            title="Model, effort and device"
          >
            <SlidersIcon />
            <span>{chosen.join(" · ")}</span>
          </button>
          <span className="cbar-spacer" />
          <span className="cbar-hint" aria-hidden="true">
            <kbd>↵</kbd> send <kbd>⇧↵</kbd> new line
          </span>
          {
            <button
              className={listening ? "cbtn mic on" : "cbtn mic"}
              onClick={toggleDictation}
              title={micBlocked || (listening ? "Stop dictation" : "Dictate")}
              aria-label="Dictate"
              aria-pressed={listening}
            >
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <rect x="9" y="3" width="6" height="11" rx="3" />
                <path d="M5 11a7 7 0 0 0 14 0" />
                <line x1="12" y1="18" x2="12" y2="21" />
              </svg>
            </button>
          }
          {busy ? (
            <button className="csend stop" onClick={stop} title="Stop this response" aria-label="Stop">
              <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">
                <rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" />
              </svg>
            </button>
          ) : (
            <button
              className={input.trim() ? "csend ready" : "csend"}
              onClick={() => send()}
              title="Send"
              aria-label="Send"
            >
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
                <path
                  d="M12 19V5M12 5l-6 6M12 5l6 6"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>
          )}
        </div>
        {attaching && <div className="attach-back" onClick={() => setAttaching(false)} />}
        {attaching && (
          <div className="attach-pop" role="menu" aria-label="Attach">
            {onPickDataset && (
              <button
                className="attach-item"
                role="menuitem"
                onClick={() => {
                  setAttaching(false);
                  onPickDataset();
                }}
              >
                <FolderIcon />
                <b>Dataset folder</b>
                <small>The cases to train, run or score on</small>
              </button>
            )}
            <button
              className="attach-item"
              role="menuitem"
              onClick={() => {
                setAttaching(false);
                setBrowsing(true);
              }}
            >
              <FileIcon />
              <b>File</b>
              <small>A paper, a config or notes to read</small>
            </button>
            <label className="attach-paste">
              <LinkIcon />
              <input
                autoFocus
                value={attachText}
                onChange={(e) => setAttachText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") attach(attachText);
                  if (e.key === "Escape") setAttaching(false);
                }}
                placeholder="Paste a path or a link, then Enter"
                aria-label="Path or link to attach"
              />
            </label>
            {recentFiles.length > 0 && <div className="attach-head">Recent</div>}
            {recentFiles.map((r) => (
              <button key={r} className="attach-recent" role="menuitem" onClick={() => attach(r)} title={r}>
                {r}
              </button>
            ))}
          </div>
        )}
        {browsing && (
          <FolderBrowser
            start=""
            onPickFile={(p) => attach(p)}
            onClose={() => setBrowsing(false)}
            title="Choose a file to attach"
          />
        )}
      </div>
    </section>
  );
}
