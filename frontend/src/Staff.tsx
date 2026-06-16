import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ClipboardPlus,
  CheckCircle2,
  Headset,
  Send,
  Sparkles,
} from "lucide-react";
import { api, Message, StaffTicketView, Ticket, TicketStatus } from "./api";
import { useSSE } from "./useSSE";
import type {
  DraftReadyEvent,
  MessageEvent_,
  StatusEvent,
  TicketNewEvent,
} from "./api";

// STAFF CONSOLE — operator view:
// a status filter, a left ticket list, a right thread pane that surfaces the AI
// triage (intent / category / urgency) + the AI DRAFT with Use(Insert)/Edit/Send
// + Close. draft_only: the AI never answers; the operator reviews and sends.
// Realtime: GET /staff/stream pushes ticket_new (a fresh ticket) and draft_ready
// (the AI draft is ready to review) deltas.

type StatusFilter = "open" | "closed" | "all";
const STATUS_TABS: { key: StatusFilter; label: string }[] = [
  { key: "open", label: "Открытые" },
  { key: "closed", label: "Закрытые" },
  { key: "all", label: "Все" },
];

// Live triage overlay keyed by ticket id (from draft_ready, before a refetch).
type TriagePatch = Pick<
  Ticket,
  "draft" | "intent" | "urgency" | "external_category"
> & {
  classified: true;
};

export function Staff() {
  const [status, setStatus] = useState<StatusFilter>("open");
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [err, setErr] = useState("");
  const patches = useRef<Record<string, TriagePatch>>({});

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setTickets(await api.listTickets(status));
      setErr("");
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [status]);

  useEffect(() => {
    void load();
  }, [load]);

  // Realtime operator feed: prepend new tickets; merge draft-ready triage.
  useSSE("/staff/stream", {
    ticket_new: (d) => {
      const t = (d as TicketNewEvent).ticket;
      setTickets((prev) =>
        prev.some((x) => x.id === t.id) ? prev : [t, ...prev],
      );
    },
    draft_ready: (d) => {
      const e = d as DraftReadyEvent;
      patches.current[e.ticket_id] = {
        draft: e.draft,
        intent: e.intent,
        urgency: e.urgency,
        external_category: e.category,
        classified: true,
      };
      setTickets((prev) =>
        prev.map((t) =>
          t.id === e.ticket_id ? { ...t, ...patches.current[e.ticket_id] } : t,
        ),
      );
    },
  });

  // Autoselect the first ticket when nothing is chosen.
  useEffect(() => {
    if (!selectedId && tickets.length) setSelectedId(tickets[0].id);
  }, [tickets, selectedId]);

  return (
    <div className="flex h-full flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2 text-lg font-semibold text-content">
          <Headset className="h-5 w-5 text-accent" /> Help Desk
        </div>
        <div className="flex gap-1">
          {STATUS_TABS.map((s) => (
            <button
              key={s.key}
              onClick={() => setStatus(s.key)}
              className={`rounded-lg px-3 py-1.5 text-xs transition-colors ${
                status === s.key
                  ? "bg-accent/15 text-content"
                  : "text-content/60 hover:bg-surface-elevated/40"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {err && <div className="mb-2 text-sm text-error">{err}</div>}

      <div className="grid min-h-0 flex-1 grid-cols-[320px_1fr] gap-3">
        <div className="min-h-0 overflow-y-auto rounded-xl border border-content/10 bg-surface-elevated/30 p-2 scrollbar-thin">
          {loading && (
            <div className="p-2 text-sm text-content/50">Загрузка…</div>
          )}
          {!loading && tickets.length === 0 && (
            <div className="p-2 text-sm text-content/50">Нет тикетов</div>
          )}
          {tickets.map((t) => (
            <TicketCard
              key={t.id}
              t={t}
              active={t.id === selectedId}
              onClick={() => setSelectedId(t.id)}
            />
          ))}
        </div>

        <div className="min-h-0 overflow-hidden rounded-xl border border-content/10 bg-surface-elevated/30">
          {selectedId ? (
            <ChatPanel
              key={selectedId}
              ticketId={selectedId}
              onChanged={load}
            />
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-content/40">
              Выберите обращение слева
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function UrgencyDot({ u }: { u: string | null }) {
  const color =
    u === "high"
      ? "bg-error"
      : u === "medium"
        ? "bg-accent-secondary"
        : "bg-content/30";
  return (
    <span
      className={`inline-block h-2 w-2 rounded-full ${color}`}
      title={`Срочность: ${u ?? "—"}`}
    />
  );
}

function Chip({
  children,
  tone = "muted",
}: {
  children: React.ReactNode;
  tone?: "muted" | "accent" | "error";
}) {
  const cls =
    tone === "accent"
      ? "border-accent/40 bg-accent/10 text-content"
      : tone === "error"
        ? "border-error/40 bg-error/10 text-error"
        : "border-content/15 bg-surface-elevated/60 text-content/70";
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] ${cls}`}
    >
      {children}
    </span>
  );
}

function TicketCard({
  t,
  active,
  onClick,
}: {
  t: Ticket;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={`mb-2 w-full rounded-lg border p-2 text-left transition-colors ${
        active
          ? "border-accent/50 bg-accent/10"
          : "border-content/10 bg-surface hover:border-accent/30"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 truncate text-sm text-content">
          <UrgencyDot u={t.urgency} />{" "}
          {t.subject || t.opened_by.slice(0, 8) + "…"}
        </span>
        <span className="shrink-0 text-[11px] text-content/40">
          {shortStatus(t.status)}
        </span>
      </div>
      <div className="mt-1 truncate text-xs text-content/50">
        {t.intent || t.draft || "—"}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-1">
        {t.external_category && <Chip>{t.external_category}</Chip>}
        {t.status === "pending_human" && (
          <Chip tone="error">нужен оператор</Chip>
        )}
      </div>
    </button>
  );
}

function ChatPanel({
  ticketId,
  onChanged,
}: {
  ticketId: string;
  onChanged: () => void;
}) {
  const [view, setView] = useState<StaffTicketView | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    try {
      setView(await api.ticketThread(ticketId));
      setErr("");
    } catch (e) {
      setErr((e as Error).message);
    }
  }, [ticketId]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [view?.messages]);

  // Live thread for the open ticket: append operator/user messages + status, and
  // refresh triage on draft_ready (the draft lives on the ticket channel's peers,
  // so a targeted refetch keeps the draft pane current).
  useSSE(`/tickets/${ticketId}/stream`, {
    message: (d) => {
      const m = (d as MessageEvent_).message;
      setView((prev) =>
        prev && !prev.messages.some((x) => x.id === m.id)
          ? { ...prev, messages: [...prev.messages, m] }
          : prev,
      );
    },
    status: (d) => {
      const s = (d as StatusEvent).status;
      setView((prev) =>
        prev ? { ...prev, ticket: { ...prev.ticket, status: s } } : prev,
      );
    },
  });

  const messages = useMemo(() => view?.messages ?? [], [view]);
  const draft = view?.draft?.trim();

  const send = async () => {
    const body = text.trim();
    if (!body) return;
    setBusy(true);
    setErr("");
    try {
      const res = await api.reply(ticketId, body);
      setView((prev) =>
        prev ? { ...prev, ticket: res.ticket, messages: res.messages } : prev,
      );
      setText("");
      onChanged();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const close = async () => {
    setBusy(true);
    setErr("");
    try {
      await api.close(ticketId);
      await load();
      onChanged();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (!view) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-content/40">
        {err || "Загрузка…"}
      </div>
    );
  }

  const { ticket } = view;
  const canClose = ticket.status === "resolved";

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between gap-2 border-b border-content/10 px-4 py-3">
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold text-content">
            {ticket.subject || ticket.opened_by.slice(0, 8) + "…"}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-content/60">
            {view.category && <Chip>{view.category}</Chip>}
            {view.urgency && (
              <Chip tone={view.urgency === "high" ? "error" : "muted"}>
                {view.urgency}
              </Chip>
            )}
            <Chip>{shortStatus(ticket.status)}</Chip>
          </div>
        </div>
        <button
          onClick={() => void close()}
          disabled={busy || !canClose}
          title={canClose ? "Закрыть" : "Закрыть можно только решённый тикет"}
          className="inline-flex items-center gap-1 rounded-lg border border-content/20 px-3 py-1.5 text-xs text-content transition-colors hover:border-accent/50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <CheckCircle2 className="h-4 w-4" /> Закрыть
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3 scrollbar-thin">
        {messages.length === 0 ? (
          <div className="text-sm text-content/40">Нет сообщений</div>
        ) : (
          <div className="flex flex-col gap-3">
            {messages.map((m) => (
              <Bubble key={m.id} m={m} />
            ))}
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="border-t border-content/10 px-4 py-3">
        {(draft || view.intent) && (
          <div className="mb-2 rounded-xl border border-accent/30 bg-accent/5 p-3 text-sm">
            <div className="mb-1 flex items-center gap-1.5 text-xs font-semibold text-accent">
              <Sparkles className="h-4 w-4" /> ИИ-триаж (черновик — не
              отправлен)
            </div>
            {view.intent && (
              <div className="mb-1 text-content">
                <span className="font-semibold">Суть:</span> {view.intent}
              </div>
            )}
            {draft && (
              <div className="text-content">
                <span className="font-semibold">Черновик ответа:</span> {draft}
              </div>
            )}
            {draft && (
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  onClick={() => setText(draft)}
                  className="inline-flex items-center gap-1 rounded-lg border border-accent/40 px-3 py-1 text-xs text-content transition-colors hover:bg-accent/10"
                >
                  <ClipboardPlus className="h-3.5 w-3.5" /> Вставить черновик
                </button>
              </div>
            )}
          </div>
        )}
        {err && <div className="mb-2 text-sm text-error">{err}</div>}
        <textarea
          className="w-full resize-y rounded-xl border border-content/15 bg-surface px-3 py-2 text-sm text-content outline-none placeholder:text-content/40 focus:border-accent/50"
          rows={3}
          placeholder="Ответ пользователю… (Enter — отправить, Shift+Enter — перенос)"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void send();
            }
          }}
        />
        <div className="mt-2 flex justify-end">
          <button
            onClick={() => void send()}
            disabled={busy || !text.trim()}
            className="uhd-btn-primary inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-4 w-4" /> Отправить
          </button>
        </div>
      </div>
    </div>
  );
}

function Bubble({ m }: { m: Message }) {
  const time = new Date(m.created_at).toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
  const isUser = m.author_role === "user";
  const who = isUser ? "Клиент" : m.is_ai ? "ИИ (черновик)" : "Оператор";
  return (
    <div
      className={`max-w-[85%] rounded-xl px-3 py-2 text-sm ${
        isUser
          ? "self-start bg-surface-elevated/70 text-content"
          : "self-end bg-accent/15 text-content"
      }`}
    >
      <div className="whitespace-pre-wrap">{m.body}</div>
      <div className="mt-1 text-[11px] text-content/50">
        {who} · {time}
      </div>
    </div>
  );
}

function shortStatus(s: TicketStatus): string {
  switch (s) {
    case "open":
      return "открыт";
    case "pending_human":
      return "ожидает";
    case "resolved":
      return "решён";
    case "closed":
      return "закрыт";
  }
}
