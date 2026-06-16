import { useEffect, useRef } from "react";
import { streamUrl } from "./api";

// Subscribe to a helpdesk SSE endpoint. The backend tags each event with an
// `event:` field equal to its `type`; EventSource fires per-named-event, so we
// register one listener per type and parse the JSON `data`. The connection is
// torn down (and EventSource auto-reconnect stopped) on unmount or path change.
export function useSSE(
  path: string | null,
  handlers: Record<string, (data: unknown) => void>,
): void {
  // Keep the latest handlers without resubscribing on every render.
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    if (!path) return;
    const es = new EventSource(streamUrl(path));
    const types = Object.keys(handlersRef.current);
    const listeners: Array<[string, (e: Event) => void]> = [];
    for (const type of types) {
      const fn = (e: Event) => {
        const me = e as globalThis.MessageEvent;
        try {
          handlersRef.current[type]?.(JSON.parse(me.data));
        } catch {
          /* partial/non-JSON frame — ignore */
        }
      };
      es.addEventListener(type, fn);
      listeners.push([type, fn]);
    }
    return () => {
      for (const [type, fn] of listeners) es.removeEventListener(type, fn);
      es.close();
    };
  }, [path]);
}
