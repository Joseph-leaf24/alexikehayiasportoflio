/** Entry point: mounts the app into #root. */
import { createRoot } from "react-dom/client";
import App from "./App.tsx";
// Self-hosted pixel fonts: Press Start 2P (display), Silkscreen (labels), Pixelify Sans (body)
import "@fontsource/press-start-2p";
import "@fontsource/silkscreen/400.css";
import "@fontsource/silkscreen/700.css";
import "@fontsource-variable/pixelify-sans";
import "./index.css";
import { getQuality } from "./lib/device";

// Resolve the render budget before the first paint, so <html data-tier> is already set
getQuality();

createRoot(document.getElementById("root")!).render(<App />);
