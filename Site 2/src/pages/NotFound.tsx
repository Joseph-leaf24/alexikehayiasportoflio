import { useEffect } from "react";
import { useLocation } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { sceneState, ui } from "@/lib/store";
import { TLink } from "@/components/chrome/Transition";
import ScrambleText from "@/components/fx/ScrambleText";
import Reveal from "@/components/fx/Reveal";

/** 404 page: the squad ends up lost in the caves ("Mission failed"). */
const NotFound = () => {
  const location = useLocation();

  useEffect(() => {
    sceneState.override = "lost";
    ui.set({ sectionIndex: "404", sectionLabel: "Lost" });
    const prevTitle = document.title;
    document.title = "Page not found — Alexi Kehayias";
    return () => {
      sceneState.override = null;
      document.title = prevTitle;
    };
  }, []);

  return (
    <section className="notfound container-x">
      <span className="mono-label">[ Error 404 ]</span>
      <h1 className="display-xl">
        <ScrambleText text="Mission failed" trigger="mount" duration={1200} />
      </h1>
      <Reveal as="p" className="notfound__text">
        Oops! Page not found
      </Reveal>
      <Reveal as="p" className="mono-label notfound__path" delay={120}>
        {location.pathname}
      </Reveal>
      <Reveal delay={240}>
        <TLink to="/" className="btn-px btn-px--solid">
          <ArrowLeft className="h-4 w-4" />
          <ScrambleText text="Return to Home" trigger="none" hover />
        </TLink>
      </Reveal>
    </section>
  );
};

export default NotFound;
