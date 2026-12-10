// SPDX-License-Identifier: Apache-2.0

import { type CSSProperties, useRef, useState } from "react";

// What an app's folder says of it: "How it appears" in the docs (usage/packaging-apps). Nothing here knows an app.
export type StudioApp = {
  ref: string;
  source?: string;
  repo?: string;
  app_name?: string;
  display_name?: string;
  short_description?: string;
  task?: string;
  preview?: string; // a picture of its result, and of the scan it came from
  preview_input?: string;
  repo_card?: { title?: string; short_description?: string };
};

const HUES = ["teal", "amber", "violet", "steel", "coral", "sage"];
const nameOf = (app: StudioApp) => app.app_name || app.ref;
const taskOf = (app: StudioApp) => app.task || "app";
const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1);

// The apps of one repository in one card, as the site's gallery draws it: the picture of the one picked under a plane
// of light, what it does, and what to do with it.
function Card({
  apps,
  hue,
  onUse,
  onDeploy,
  onRemove,
}: {
  apps: StudioApp[];
  hue: string;
  onUse: (ref: string) => void;
  onDeploy: (app: StudioApp) => void;
  onRemove?: () => void;
}) {
  const first = apps[0];
  const [picked, setPicked] = useState(first.ref);
  const [ratio, setRatio] = useState(1.4);
  const [lost, setLost] = useState(""); // a picture that does not load
  const [plane, setPlane] = useState<number>(); // where the user holds it
  const app = apps.find((a) => a.ref === picked) ?? first; // a search may leave the picked one out
  const shown = app.preview ? app : first;
  const owner = app.source === "hf" ? app.repo!.split("/")[0] : app.source;
  const title = app.repo_card?.title || app.repo?.split("/").pop() || nameOf(app);
  const pictured = shown.preview && shown.preview !== lost;
  const wide = pictured && ratio > 2; // a whole body
  const look = ["scan", pictured && shown.preview_input && "both", wide && "couch", plane != null && "held"];
  const style = {
    "--r": ratio,
    "--n": Math.max(6, nameOf(app).length),
    ...(plane != null && { "--x": `${plane}%` }),
  } as CSSProperties;
  return (
    <article
      className={wide ? "zoo-tile wide" : "zoo-tile"}
      style={{ "--k-hue": `var(--k-${hue})`, "--k-hue-ink": `var(--k-${hue}-ink)` } as CSSProperties}
    >
      <div className={look.filter(Boolean).join(" ")} style={style}>
        {pictured ? (
          <i>
            <img
              src={shown.preview}
              alt={`A result of ${title}`}
              onLoad={(e) => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
              onError={() => setLost(shown.preview!)}
            />
            <img src={shown.preview_input || shown.preview} alt="" />
            <input
              type="range"
              aria-label="Move the plane of light"
              value={plane ?? 56}
              onChange={(e) => setPlane(+e.target.value)}
            />
          </i>
        ) : (
          <i className="word" aria-hidden="true">
            <span>{nameOf(app)}</span>
            <span>{nameOf(app)}</span>
          </i>
        )}
      </div>
      <div className="zoo-kind">{[capital(taskOf(app)), owner].filter(Boolean).join(" · ")}</div>
      <h3>{title}</h3>
      {app.repo_card?.short_description && <p>{app.repo_card.short_description}</p>}
      <div className="zoo-picks" role="group" aria-label={`${title}: choose an app`}>
        {apps.map((a) => (
          <button key={a.ref} aria-pressed={a === app} onClick={() => setPicked(a.ref)}>
            {nameOf(a)}
          </button>
        ))}
      </div>
      {app.short_description && <p>{app.short_description}</p>}
      <div className="zoo-actions">
        <button className="zoo-use" onClick={() => onUse(app.ref)} title={app.ref}>
          Use →
        </button>
        <button className="zoo-deploy" onClick={() => onDeploy(app)} title="Run it in this tab: the images stay here">
          Deploy
        </button>
        {onRemove && (
          <button className="zoo-remove" onClick={onRemove}>
            Remove
          </button>
        )}
      </div>
    </article>
  );
}

// The KonfAI Apps window: the gallery of the site on the user's own catalogue. Pick an app to start an experiment with
// it, add or remove a source.
export default function AppZoo({
  apps,
  added,
  loading,
  error,
  onRetry,
  onUse,
  onAdd,
  onRemove,
  onDeploy,
  onClose,
}: {
  apps: StudioApp[];
  added: string[]; // the sources the user added
  loading?: boolean;
  error?: string;
  onRetry: () => void;
  onUse: (ref: string) => void;
  onAdd: (ref: string) => void;
  onRemove: (ref: string) => void;
  onDeploy: (app: StudioApp) => void;
  onClose: () => void;
}) {
  const [q, setQ] = useState("");
  const [task, setTask] = useState("");
  const source = useRef<HTMLInputElement>(null);
  const query = q.trim().toLowerCase();
  const tasks = [...new Set(apps.map(taskOf))].sort();
  const cards = new Map<string, StudioApp[]>(); // by repository
  for (const a of apps) cards.set(a.repo || a.ref, [...(cards.get(a.repo || a.ref) ?? []), a]);
  const found = [...cards].flatMap(([repo, all], n) => {
    const left = all
      .filter(
        (a) =>
          (!task || taskOf(a) === task) &&
          [a.ref, a.repo_card?.title, a.short_description, taskOf(a)].join(" ").toLowerCase().includes(query),
      )
      .sort((a, b) => +!!b.preview - +!!a.preview); // the app with a picture speaks for its repository
    return left.length ? [{ repo, apps: left, hue: HUES[n % HUES.length] }] : [];
  });
  // every added source is removable from the tile, two of one repository included; its card offers the first
  const shows = (ref: string, repo: string) => ref === repo || (cards.get(repo) ?? []).some((a) => a.ref === ref);
  const ownOf = (repo: string) => added.find((ref) => shows(ref, repo));
  const silent = (ref: string) => ![...cards.keys()].some((repo) => shows(ref, repo));

  return (
    <div className="modal-back" onClick={onClose}>
      <div className="zoo gallery" onClick={(e) => e.stopPropagation()}>
        <div className="zoo-head">
          <span className="zoo-title">
            KonfAI Apps <span className="zoo-count">{apps.length}</span>
          </span>
          <input
            className="zoo-search"
            aria-label="Search apps"
            placeholder="Search apps…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          {tasks.length > 1 && (
            <div className="zoo-picks" role="group" aria-label="Show">
              {["", ...tasks].map((t) => (
                <button key={t} aria-pressed={t === task} onClick={() => setTask(t)}>
                  {t ? capital(t) : "All"}
                </button>
              ))}
            </div>
          )}
          <button className="zoo-addbtn" onClick={() => source.current?.focus()}>
            + Add source
          </button>
          <button className="zoo-close" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>
        <div className="zoo-body">
          {loading && apps.length === 0 && (
            <div className="zoo-loading">
              <span className="zoo-spin" /> Loading apps…
            </div>
          )}
          {!loading && error && (
            <div className="zoo-empty" role="alert">
              {apps.length ? "Showing the last catalogue read: " : "Could not read the app sources: "}
              {error} <button onClick={onRetry}>Retry</button>
            </div>
          )}
          {apps.length > 0 && found.length === 0 && <div className="zoo-empty">No apps match “{q}”.</div>}
          <div className="zoo-grid">
            {found.map(({ repo, apps: left, hue }) => {
              const own = ownOf(repo);
              return (
                <Card
                  key={repo}
                  apps={left}
                  hue={hue}
                  onUse={onUse}
                  onDeploy={onDeploy}
                  onRemove={own ? () => onRemove(own) : undefined}
                />
              );
            })}
            <form
              className="zoo-tile yours"
              onSubmit={(e) => {
                e.preventDefault();
                const ref = source.current!.value.trim();
                if (ref) onAdd(ref);
                e.currentTarget.reset();
              }}
            >
              <h3>Yours</h3>
              <p>A Hugging Face repository or a folder of this machine. Its card comes from its own files.</p>
              <input ref={source} aria-label="App source" placeholder="owner/repository or /path/to/app" />
              <button className="zoo-use">Add</button>
              <small>Its apps run their own code and install their requirements here. Add a source you trust.</small>
              {added.map((ref) => (
                <p key={ref} className="zoo-source">
                  <code>{ref}</code>
                  {silent(ref) && " shows no app"}
                  <button type="button" className="zoo-remove" onClick={() => onRemove(ref)}>
                    Remove
                  </button>
                </p>
              ))}
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
