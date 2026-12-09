// SPDX-License-Identifier: Apache-2.0

import { useEffect } from "react";

// What Scout's page and FidLab's share: the tab's title while they are shown, and the way back to Studio.
export function useTitle(title: string) {
  useEffect(() => {
    const before = document.title;
    document.title = title;
    return () => void (document.title = before);
  }, [title]);
}

export function ToStudio() {
  return (
    <a className="to-studio" href={location.pathname} data-page>
      ← Studio
    </a>
  );
}

export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

// The steps of a path, each with its state ("done", "at", "live", "todo", ...); a small path keeps its details as tooltips.
export function StepPath({ label, steps, big }: { label: string; steps: { key: string; name: string; state: string; detail: string }[]; big?: boolean }) {
  return (
    <ol className={big ? "path big" : "path"} aria-label={label}>
      {steps.map(({ key, name, state, detail }) => (
        <li key={key} className={`step ${state}`} title={big ? undefined : `${name}: ${detail}`}>
          <i />
          <b>{name}</b>
          {big && <span>{detail}</span>}
        </li>
      ))}
    </ol>
  );
}
