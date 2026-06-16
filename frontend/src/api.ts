// Thin client for the ultrahelpdesk REST + SSE surface (api.py).
//
// AUTH: the host page injects two globals before the bundle loads:
//   window.ULTRAHELPDESK_BASEURL  — helpdesk origin (e.g. https://helpdesk.example.com)
//   window.ULTRAHELPDESK_TOKEN    — host-minted HS256 JWT (role:user | manager)
// REST sends it as `Authorization: Bearer`; SSE (EventSource can't set headers)
// sends it as `?access_token=` — exactly what api.py's _sse_token_principal reads.

declare global {
  interface Window {
    ULTRAHELPDESK_BASEURL?: string;
    ULTRAHELPDESK_TOKEN?: string;
  }
}

// embed.js loads the widget in an iframe and passes base+token via the URL hash
// (#uhd_base=…&uhd_token=…) so no globals need to be re-injected into the frame.
// The hash is never sent to a server and is cleared after we read it.
function fromHash(): { base?: string; token?: string } {
  const h = window.location.hash.replace(/^#/, "");
  if (!h) return {};
  const p = new URLSearchParams(h);
  const base = p.get("uhd_base") ?? undefined;
  const token = p.get("uhd_token") ?? undefined;
  if (token) {
    // Drop the token from the visible URL once consumed.
    history.replaceState(
      null,
      "",
      window.location.pathname + window.location.search,
    );
  }
  return { base, token };
}

const _hash = fromHash();
// The hash base is the host-supplied origin verbatim (e.g. https://host/helpdesk,
// sub-path included). Inside the embed iframe `window.ULTRAHELPDESK_BASEURL` is
// unset and `location.origin` drops the sub-path — so the hash must take
// precedence; the global and origin are only same-page / dev fallbacks.
export const BASE = (
  _hash.base ||
  window.ULTRAHELPDESK_BASEURL ||
  location.origin
).replace(/\/+$/, "");
export const TOKEN = window.ULTRAHELPDESK_TOKEN || _hash.token || "";

// --- backend shapes (schemas.py) -----------------------------------------

export type Role = "user" | "manager";
export type TicketStatus = "open" | "pending_human" | "resolved" | "closed";

export interface Ticket {
  id: string;
  tenant_id: string;
  subject: string;
  status: TicketStatus;
  opened_by: string;
  created_at: string;
  updated_at: string;
  source: string | null;
  external_id: string | null;
  external_status: string | null;
  external_category: string | null;
  rating: number | null;
  intent: string | null;
  urgency: string | null;
  classified: boolean;
  draft: string | null;
}

export interface Message {
  id: string;
  ticket_id: string;
  author_role: Role;
  author_sub: string;
  body: string;
  is_ai: boolean;
  created_at: string;
}

export interface TicketView {
  ticket: Ticket;
  messages: Message[];
}

// GET /tickets/{id} — the staff console read shape (thread + triage + draft).
export interface StaffTicketView extends TicketView {
  draft: string | null;
  intent: string | null;
  urgency: string | null;
  category: string | null;
}

// --- REST helper ----------------------------------------------------------

async function req<T>(
  method: string,
  path: string,
  body?: unknown,
): Promise<T> {
  if (!BASE || !TOKEN) {
    throw new Error(
      "ultrahelpdesk: missing ULTRAHELPDESK_BASEURL / ULTRAHELPDESK_TOKEN",
    );
  }
  const res = await fetch(BASE + path, {
    method,
    headers: {
      Authorization: `Bearer ${TOKEN}`,
      "Content-Type": "application/json",
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const detail = await res
      .json()
      .then((b: { detail?: unknown }) =>
        typeof b.detail === "string" ? b.detail : null,
      )
      .catch(() => null);
    throw new Error(detail ?? `helpdesk ${res.status}`);
  }
  return res.status === 204 ? (null as T) : ((await res.json()) as T);
}

export const api = {
  // user
  myTickets: () => req<Ticket[]>("GET", "/tickets/mine"),
  openTicket: (subject: string, body: string) =>
    req<TicketView>("POST", "/tickets", { subject, body }),
  postMessage: (id: string, body: string) =>
    req<TicketView>("POST", `/tickets/${id}/messages`, { body }),
  // manager
  listTickets: (status?: TicketStatus | "all") =>
    req<Ticket[]>(
      "GET",
      status && status !== "all" ? `/tickets?status=${status}` : "/tickets",
    ),
  ticketThread: (id: string) => req<StaffTicketView>("GET", `/tickets/${id}`),
  reply: (id: string, body: string) =>
    req<TicketView>("POST", `/tickets/${id}/reply`, { body }),
  close: (id: string) => req<Ticket>("POST", `/tickets/${id}/close`),
};

// --- SSE ------------------------------------------------------------------

// EventSource URL carrying the token as a query param (no custom headers in SSE).
export function streamUrl(path: string): string {
  const sep = path.includes("?") ? "&" : "?";
  return `${BASE}${path}${sep}access_token=${encodeURIComponent(TOKEN)}`;
}

// SSE event payloads (events.py builders). The `type` mirrors the SSE event name.
export interface MessageEvent_ {
  type: "message";
  tenant: string;
  ticket_id: string;
  message: Message;
}
export interface StatusEvent {
  type: "status";
  tenant: string;
  ticket_id: string;
  status: TicketStatus;
}
export interface TicketNewEvent {
  type: "ticket_new";
  tenant: string;
  ticket: Ticket;
}
export interface DraftReadyEvent {
  type: "draft_ready";
  tenant: string;
  ticket_id: string;
  draft: string | null;
  intent: string | null;
  urgency: string | null;
  category: string | null;
}
