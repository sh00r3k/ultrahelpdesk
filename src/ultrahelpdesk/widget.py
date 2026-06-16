"""Embeddable support widget — the frontend half of the integration.

`/widget/embed.js` is the single embed loader. A product sets two globals before
the script tag (the host mints the helpdesk user token server-side; it is a
per-tenant HS256 token, role=user):

    <script>
      window.ULTRAHELPDESK_BASEURL = "https://helpdesk.example.com";
      window.ULTRAHELPDESK_TOKEN   = "<host-minted helpdesk user JWT>";
      // optional: where to mount (id of a host element). Default: <body>.
      window.ULTRAHELPDESK_MOUNT   = "support-root";
    </script>
    <script src="https://helpdesk.example.com/widget/embed.js"></script>

The loader mounts the BUILT React widget FULL-SIZE (an iframe at 100% width/height
of its container) — NOT a floating corner bubble. It is the faithful full-page
SupportTab, dropped straight into the host's support page. base+token are handed
over via the URL hash so nothing leaks to a server log. If the React bundle is not
built, GET /widget/ returns the demo page; the loader still works (the iframe just
shows the demo). The widget calls only the user endpoints (POST /tickets, GET
/tickets/mine, POST /tickets/{id}/messages) + the live SSE thread. Embedding is
OPTIONAL — products with their own UI can push tickets via the webhook and skip
the widget.

Stored as a Python string (no TS build step for the loader itself). Kept here so
api.py is a thin shell.
"""

from __future__ import annotations

EMBED_JS = r"""/* ultrahelpdesk embed loader — mounts the full-page React widget in an iframe.
   ONE behavior only: a full-size iframe of the built React widget. No floating
   bubble, no vanilla chat fallback. */
(function () {
  "use strict";
  var BASE = (window.ULTRAHELPDESK_BASEURL || "").replace(/\/+$/, "");
  var TOKEN = window.ULTRAHELPDESK_TOKEN || "";
  if (!BASE || !TOKEN) {
    console.error("[ultrahelpdesk] set window.ULTRAHELPDESK_BASEURL and ULTRAHELPDESK_TOKEN before embed.js");
    return;
  }

  // Full-page embed: a single iframe of the built React widget filling 100% of
  // its host container (the host's support page area). base+token ride in the
  // iframe URL hash (#uhd_base=…&uhd_token=…); api.ts reads + clears it. A hash is
  // never transmitted to the server, so the token stays client-side. The host may
  // name a mount element via window.ULTRAHELPDESK_MOUNT (element id); otherwise we
  // fill <body>.
  var hash = "#uhd_base=" + encodeURIComponent(BASE) + "&uhd_token=" + encodeURIComponent(TOKEN);
  var frameSrc = BASE + "/widget/" + hash;

  var mount = (window.ULTRAHELPDESK_MOUNT && document.getElementById(window.ULTRAHELPDESK_MOUNT)) || document.body;

  var st = document.createElement("style");
  st.textContent = ""
    + ".uhd-frame{display:block;width:100%;height:100%;min-height:480px;border:0;background:#0b0d10}";
  document.head.appendChild(st);

  var frame = document.createElement("iframe");
  frame.className = "uhd-frame"; frame.title = "Поддержка";
  frame.src = frameSrc;
  mount.appendChild(frame);
})();
"""


def demo_page() -> str:
    """A tiny demo/health page that loads the widget against the same origin.

    The token is left blank; a real host injects a minted helpdesk user token.
    """
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>ultrahelpdesk widget</title>"
        "</head><body style='font:15px system-ui;padding:40px'>"
        "<h1>ultrahelpdesk widget</h1>"
        "<p>Embed on any product:</p>"
        "<pre>&lt;script&gt;\n"
        '  window.ULTRAHELPDESK_BASEURL = "https://helpdesk.example.com";\n'
        '  window.ULTRAHELPDESK_TOKEN   = "&lt;host-minted user JWT&gt;";\n'
        "&lt;/script&gt;\n"
        '&lt;script src="/widget/embed.js"&gt;&lt;/script&gt;</pre>'
        "<p>Status: <b>ok</b>. With a token set, the loader mounts the full-page "
        "support widget (an iframe) into its container.</p>"
        "<script>window.ULTRAHELPDESK_BASEURL=location.origin;"
        "window.ULTRAHELPDESK_TOKEN=window.ULTRAHELPDESK_TOKEN||'';</script>"
        "</body></html>"
    )
