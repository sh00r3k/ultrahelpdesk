import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Staff } from "./Staff";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Staff />
  </StrictMode>,
);
