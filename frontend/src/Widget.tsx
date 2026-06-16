import { useCallback, useEffect, useRef, useState } from "react";
import { LifeBuoy } from "lucide-react";
import { api, Message, Ticket } from "./api";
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
//   * live updates use the helpdesk SSE thread (no polling);
//   * there is no bot auto-answer / escalation concept (draft_only reality), so
//     no "call an operator" control is shown.
export function Widget() {
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  // On mount: pick the most recent open ticket (if any) so a returning user
  // lands back in their live conversation. The SSE stream replays the full
  // thread snapshot on connect, so we don't fetch messages here.
  const load = useCallback(async () => {
    try {
      const list = await api.myTickets();
      const active =
        list.find((t) => t.status === "open" || t.status === "pending_human") ??
        list[0] ??
        null;
      if (active) setTicket((prev) => prev ?? active);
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

  // Live thread: the snapshot replay reconciles by id; new operator messages +
  // status changes stream in without polling.
  useSSE(ticket ? `/tickets/${ticket.id}/stream` : null, {
    message: (d) => {
      const m = (d as MessageEvent_).message;
      setMessages((prev) =>
        prev.some((x) => x.id === m.id) ? prev : [...prev, m],
      );
    },
    status: (d) => {
      const s = (d as StatusEvent).status;
      setTicket((prev) => (prev ? { ...prev, status: s } : prev));
    },
  });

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
          <LifeBuoy className="h-5 w-5 text-accent" /> Помощь
        </div>
        <p className="mb-4 text-sm text-content/60">
          Опиши вопрос — ответим здесь же. Частые вопросы решает ассистент
          мгновенно; сложные передаём оператору.
        </p>

        {ticket && (
          <div className="mb-3 inline-flex items-center gap-2 rounded-lg border border-content/10 bg-surface-elevated/40 px-3 py-1 text-xs text-content/70">
            Обращение · {isOpen(ticket.status) ? "в работе" : "закрыто"}
            {ticket.status === "pending_human" && " · ожидает оператора"}
          </div>
        )}

        {messages.length > 0 && (
          <div className="mb-4 flex flex-col gap-3">
            {messages.map((m) => {
              const mine = !m.is_ai && m.author_role === "user";
              const who = m.is_ai ? "🤖 Ассистент" : mine ? "Вы" : "Поддержка";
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
                    {who} · {new Date(m.created_at).toLocaleString("ru-RU")}
                  </div>
                </div>
              );
            })}
            <div ref={endRef} />
          </div>
        )}

        {ticket && ticket.status === "closed" && (
          <div className="mb-2 text-xs text-content/60">
            Это обращение закрыто. Отправьте сообщение — откроем новое.
          </div>
        )}

        {err && <div className="mb-3 text-sm text-error">{err}</div>}

        <textarea
          className="w-full resize-y rounded-xl border border-content/15 bg-surface px-3 py-2 text-sm text-content outline-none placeholder:text-content/40 focus:border-accent/50"
          rows={4}
          placeholder="Ваше сообщение…"
          value={text}
          maxLength={4000}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") void send();
          }}
        />
        <div className="mt-2 flex items-center gap-3">
          <Button onClick={() => void send()} disabled={busy || !text.trim()}>
            {busy ? "…" : "Отправить"}
          </Button>
          <span className="text-xs text-content/50">
            Ctrl/⌘+Enter — отправить.
          </span>
        </div>
      </div>
    </div>
  );
}

// Helpdesk statuses -> a binary "в работе"/"закрыто" pill.
function isOpen(s: Ticket["status"]): boolean {
  return s === "open" || s === "pending_human";
}
