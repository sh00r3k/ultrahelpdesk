import { useCallback, useEffect, useRef, useState } from "react";
import { Clock, LifeBuoy, Plus } from "lucide-react";
import { api, Message, Ticket, TicketStatus } from "./api";
import { useSSE } from "./useSSE";
import type { MessageEvent_, StatusEvent } from "./api";
import { Button } from "./components/ui/Button";

// Tiny, safe Markdown → HTML for assistant replies (the LLM answers in light
// Markdown). HTML is escaped FIRST, then only a whitelist of inline/block forms
// is re-introduced (bold, inline code, links, `-`/`*` bullet lists, paragraphs),
// so there is no XSS surface. Heavy enough deps (react-markdown) aren't worth the
// bundle weight for this.
function mdToHtml(src: string): string {
  const esc = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s: string) =>
    s
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(
        /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>',
      );
  const out: string[] = [];
  let inList = false;
  for (const ln of esc(src).split(/\r?\n/)) {
    const li = ln.match(/^\s*[-*]\s+(.*)$/);
    if (li) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push("<li>" + inline(li[1]) + "</li>");
      continue;
    }
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
    if (ln.trim() !== "") out.push("<p>" + inline(ln) + "</p>");
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

// USER WIDGET — a self-contained support-chat panel. Full-page layout with the
// same Tailwind theme tokens / spacing used across the app. The data wiring:
//   * endpoints are the helpdesk REST surface (api.ts);
//   * live updates use the helpdesk SSE thread (no polling) — the per-ticket
//     stream replays the full thread snapshot on (re)connect, so switching
//     between tickets just re-points the stream (we clear messages first);
//   * there is no bot auto-answer / escalation concept (draft_only reality), so
//     no "call an operator" control is shown.
export function Widget() {
  const [tickets, setTickets] = useState<Ticket[]>([]);
  // `ticket === null` is the "new ticket" composer — no thread selected.
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [showHistory, setShowHistory] = useState(false);
  const endRef = useRef<HTMLDivElement | null>(null);

  // On mount: load the user's tickets and land on the most-recent ACTIVE one
  // (anything not `closed`). If there is no active ticket, we stay on the empty
  // "new ticket" composer instead of resurfacing an old closed thread.
  const load = useCallback(async () => {
    try {
      const list = await api.myTickets();
      setTickets(list);
      const active =
        [...list].filter(isActive).sort(byRecent)[0] ?? null;
      // Only auto-select on the first load (when nothing is open yet).
      setTicket((prev) => prev ?? active);
    } catch (e) {
      setErr((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Live thread for the SELECTED ticket: the snapshot replay reconciles by id;
  // new operator messages + status changes stream in without polling. Status
  // events carry their own ticket_id, so the list stays in sync too.
  useSSE(ticket ? `/tickets/${ticket.id}/stream` : null, {
    message: (d) => {
      const m = (d as MessageEvent_).message;
      setMessages((prev) =>
        prev.some((x) => x.id === m.id) ? prev : [...prev, m],
      );
    },
    status: (d) => {
      const ev = d as StatusEvent;
      setTicket((prev) =>
        prev && prev.id === ev.ticket_id ? { ...prev, status: ev.status } : prev,
      );
      setTickets((prev) =>
        prev.map((t) =>
          t.id === ev.ticket_id ? { ...t, status: ev.status } : t,
        ),
      );
    },
  });

  // Open a thread from the history list. Clear messages so the new stream's
  // snapshot replay doesn't merge with the previous ticket's turns.
  const openThread = (t: Ticket) => {
    if (t.id === ticket?.id) return;
    setErr("");
    setMessages([]);
    setShowHistory(false);
    setTicket(t);
  };

  // Start a brand-new ticket: drop the thread + composer back to empty.
  const newTicket = () => {
    setErr("");
    setMessages([]);
    setText("");
    setShowHistory(false);
    setTicket(null);
  };

  // Merge a ticket into the local list (after open/reply/status), most-recent
  // first, replacing any stale copy.
  const upsert = (t: Ticket) =>
    setTickets((prev) => [t, ...prev.filter((x) => x.id !== t.id)]);

  const send = async () => {
    const body = text.trim();
    if (!body) return;
    setBusy(true);
    setErr("");
    try {
      // A `closed` ticket is terminal — the backend rejects new messages on it.
      // So when the active ticket is closed (or there is none), sending OPENS a
      // fresh ticket instead of erroring. For open/pending/resolved we post to
      // the existing thread (a reply to a `resolved` ticket reopens it).
      const view =
        ticket && ticket.status !== "closed"
          ? await api.postMessage(ticket.id, body)
          : await api.openTicket(body.slice(0, 60), body);
      setTicket(view.ticket);
      setMessages(view.messages);
      upsert(view.ticket);
      setText("");
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto scrollbar-thin">
      <div className="mx-auto w-full max-w-2xl px-4 py-6">
        <div className="mb-1 flex items-center gap-2 text-lg font-semibold text-content">
          <LifeBuoy className="h-5 w-5 text-accent" /> Support
        </div>
        <p className="mb-4 text-sm text-content/60">
          Tell us what you need help with. The assistant can answer common
          questions and pass more complex requests to our support team.
        </p>

        {/* Toolbar: new ticket + history toggle */}
        <div className="mb-3 flex items-center gap-2">
          <Button
            onClick={newTicket}
            disabled={ticket === null}
            className="inline-flex items-center gap-1.5 text-sm"
          >
            <Plus className="h-4 w-4" /> New ticket
          </Button>
          {tickets.length > 0 && (
            <button
              type="button"
              onClick={() => setShowHistory((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-content/15 px-3 py-1.5 text-sm text-content/70 transition hover:border-accent/40 hover:text-content"
            >
              <Clock className="h-4 w-4" /> History ({tickets.length})
            </button>
          )}
        </div>

        {/* History list — every past/active ticket, click to open its thread */}
        {showHistory && tickets.length > 0 && (
          <ul className="mb-4 flex flex-col gap-1 rounded-xl border border-content/10 bg-surface-elevated/30 p-1">
            {[...tickets].sort(byRecent).map((t) => (
              <li key={t.id}>
                <button
                  type="button"
                  onClick={() => openThread(t)}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-sm transition hover:bg-surface-elevated/70 ${
                    t.id === ticket?.id
                      ? "bg-surface-elevated/70 text-content"
                      : "text-content/80"
                  }`}
                >
                  <span className="min-w-0 flex-1 truncate">
                    {t.subject || "No subject"}
                  </span>
                  <span className="shrink-0 text-[11px] text-content/50">
                    {new Date(t.updated_at).toLocaleDateString("en")}
                  </span>
                  <StatusPill status={t.status} />
                </button>
              </li>
            ))}
          </ul>
        )}

        {ticket ? (
          <div className="mb-3 inline-flex items-center gap-2 rounded-lg border border-content/10 bg-surface-elevated/40 px-3 py-1 text-xs text-content/70">
            {ticket.subject || "Support ticket"} <StatusPill status={ticket.status} />
          </div>
        ) : (
          <div className="mb-3 text-xs text-content/60">
            Describe your issue below to start a ticket.
          </div>
        )}

        {messages.length > 0 && (
          <div className="mb-4 flex flex-col gap-3">
            {messages.map((m) => {
              const mine = !m.is_ai && m.author_role === "user";
              const who = m.is_ai ? "🤖 Assistant" : mine ? "You" : "Support";
              return (
                <div
                  key={m.id}
                  className={`max-w-[85%] rounded-xl px-3 py-2 text-sm ${
                    mine
                      ? "self-end bg-accent/15 text-content"
                      : m.is_ai
                        ? "self-start bg-surface-elevated/60 text-content"
                        : "self-start border border-accent/30 bg-surface-elevated text-content"
                  }`}
                >
                  {m.is_ai ? (
                    <div
                      className="space-y-1 [&_a]:text-accent [&_a]:underline [&_code]:rounded [&_code]:bg-surface/60 [&_code]:px-1 [&_li]:ml-4 [&_li]:list-disc [&_ul]:my-1"
                      dangerouslySetInnerHTML={{ __html: mdToHtml(m.body) }}
                    />
                  ) : (
                    <div className="whitespace-pre-wrap">{m.body}</div>
                  )}
                  <div className="mt-1 text-[11px] text-content/50">
                    {who} · {new Date(m.created_at).toLocaleString("en")}
                  </div>
                </div>
              );
            })}
            <div ref={endRef} />
          </div>
        )}

        {ticket && ticket.status === "closed" && (
          <div className="mb-2 text-xs text-content/60">
            This ticket is closed. Send a message to open a new one.
          </div>
        )}

        {err && <div className="mb-3 text-sm text-error">{err}</div>}

        <textarea
          className="w-full resize-y rounded-xl border border-content/15 bg-surface px-3 py-2 text-sm text-content outline-none placeholder:text-content/40 focus:border-accent/50"
          rows={4}
          placeholder="Your message…"
          value={text}
          maxLength={4000}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") void send();
          }}
        />
        <div className="mt-2 flex items-center gap-3">
          <Button onClick={() => void send()} disabled={busy || !text.trim()}>
            {busy ? "…" : "Send"}
          </Button>
          <span className="text-xs text-content/50">
            Press Ctrl/⌘+Enter to send.
          </span>
        </div>
      </div>
    </div>
  );
}

// A ticket is "active" while it isn't terminally closed; closed threads live in
// history only and never auto-resurface.
function isActive(t: Ticket): boolean {
  return t.status !== "closed";
}

// Most-recently-touched first.
function byRecent(a: Ticket, b: Ticket): number {
  return +new Date(b.updated_at) - +new Date(a.updated_at);
}

const STATUS_LABEL: Record<TicketStatus, string> = {
  open: "In progress",
  pending_human: "Waiting for an agent",
  resolved: "Resolved",
  closed: "Closed",
};

function StatusPill({ status }: { status: TicketStatus }) {
  const active = status === "open" || status === "pending_human";
  return (
    <span
      className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] ${
        active
          ? "bg-accent/15 text-accent"
          : "bg-content/10 text-content/60"
      }`}
    >
      {STATUS_LABEL[status]}
    </span>
  );
}
