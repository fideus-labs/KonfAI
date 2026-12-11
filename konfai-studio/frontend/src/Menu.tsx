// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef } from "react";
import { DotsIcon } from "./icons";

// One thing that can be done to what the pointer is on. `disabled` is the reason it cannot be done now.
export type MenuItem = { label: string; run: () => void; title?: string; disabled?: string; danger?: boolean };

// Where a menu opens for this event: at the pointer, or under the element when the keyboard asked for it.
export function menuAt(e: React.MouseEvent): { x: number; y: number } {
  e.preventDefault();
  const box = e.currentTarget.getBoundingClientRect();
  return { x: e.clientX || box.left, y: e.clientY || box.bottom };
}

// The menu a row's right click opens, as a button: for a finger and for whoever never right-clicks.
export function MoreButton({
  label,
  onOpen,
  size,
  ...rest
}: { label: string; onOpen: (e: React.MouseEvent) => void; size?: number } & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      aria-label={label}
      aria-haspopup="menu"
      {...rest}
      onClick={(e) => {
        e.stopPropagation();
        onOpen(e);
      }}
    >
      <DotsIcon size={size} />
    </button>
  );
}

// A request the assistant carries out. It goes into the conversation, so the experiment's record keeps it;
// `onAsk` is absent while the assistant works, because a message sent then cuts its turn short.
export const asks = (onAsk: ((text: string) => void) | undefined, label: string, text: string, title?: string): MenuItem => ({
  label,
  title,
  disabled: onAsk ? undefined : "The assistant is working: its turn has to end first",
  run: () => onAsk?.(text),
});

// Close a modal or a menu on Escape.
export function useEscapeToClose(onClose: () => void) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
}

export function Menu({ x, y, items, onClose }: { x: number; y: number; items: MenuItem[]; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useEscapeToClose(onClose);
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null; // the focus goes back where it was
    box.current?.querySelector<HTMLButtonElement>("button:not(:disabled)")?.focus();
    return () => opener?.focus();
  }, []);
  return (
    <>
      <div
        className="menu-back"
        onClick={onClose}
        onContextMenu={(e) => {
          e.preventDefault();
          onClose();
        }}
      />
      <div
        ref={box}
        className="ctx-menu"
        role="menu"
        // kept inside the window: the right panel's rows sit against its edge
        style={{ left: Math.min(x, window.innerWidth - 230), top: Math.min(y, window.innerHeight - 38 * items.length - 20) }}
      >
        {items.map((item) => (
          <button
            key={item.label}
            role="menuitem"
            className={item.danger ? "danger" : undefined}
            disabled={!!item.disabled}
            title={item.disabled || item.title}
            onClick={() => {
              onClose();
              item.run();
            }}
          >
            {item.label}
          </button>
        ))}
      </div>
    </>
  );
}
