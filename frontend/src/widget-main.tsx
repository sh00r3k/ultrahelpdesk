import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Widget } from "./Widget";
import "./index.css";

// Full-page mount. The widget root is `flex-1 overflow-y-auto`, so it needs a
// full-height flex-column parent to fill the viewport, which we provide here.
// No corner bubble — the whole page IS the support panel.
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <div className="flex h-full flex-col bg-surface text-content">
      <Widget />
    </div>
  </StrictMode>,
);
