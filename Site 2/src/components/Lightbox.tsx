import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { ArrowUpRight, ChevronLeft, ChevronRight, X } from "lucide-react";
import { setScrollLocked } from "@/lib/smoothScroll";
import { hasModifier, trapTab } from "@/lib/keys";
import { pad } from "@/lib/utils";

interface Props {
  images: string[];
  index: number;
  title: string;
  /** What each image shows, in the same order */
  captions?: string[];
  onClose: () => void;
  onIndex: (i: number) => void;
}

/**
 * Full-screen gallery viewer, portalled to <body>. A modal dialog: it locks page scroll, traps Tab
 * focus and hands focus back on exit. Esc or the backdrop closes it; ←/→ and the side buttons cycle.
 */
export default function Lightbox({ images, index, title, captions, onClose, onIndex }: Props) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const count = images.length;
  const prev = () => onIndex((index - 1 + count) % count);
  const next = () => onIndex((index + 1) % count);

  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null;
    setScrollLocked(true);
    closeRef.current?.focus();
    return () => {
      setScrollLocked(false);
      previouslyFocused?.focus?.();
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Alt+← is the browser's Back, not "previous image"
      if (hasModifier(e)) return;
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight" && count > 1) onIndex((index + 1) % count);
      else if (e.key === "ArrowLeft" && count > 1) onIndex((index - 1 + count) % count);
      // aria-modal: Tab / Shift+Tab stay inside the dialog
      else trapTab(e, dialogRef.current);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, count, onClose, onIndex]);

  return createPortal(
    <div
      ref={dialogRef}
      className="lightbox"
      role="dialog"
      aria-modal="true"
      aria-label={`${title} — image viewer`}
      onClick={onClose}
    >
      <div className="lightbox__top" onClick={(e) => e.stopPropagation()}>
        <span>
          {pad(index + 1)} / {pad(count)}
        </span>
        <span className="lightbox__title">{title}</span>
        <button
          ref={closeRef}
          type="button"
          className="btn-px btn-px--sm"
          onClick={onClose}
          aria-label="Close image viewer"
        >
          <X className="h-4 w-4" /> Close
        </button>
      </div>

      <img
        key={index}
        src={images[index]}
        alt={captions?.[index] ?? `${title} — image ${index + 1} of ${count}`}
        className="lightbox__img"
        onClick={(e) => e.stopPropagation()}
      />

      <div className="lightbox__foot" onClick={(e) => e.stopPropagation()}>
        <span>{captions?.[index] ?? ""}</span>
        {/* Small text in a screenshot can be read in the full-size file */}
        <a href={images[index]} target="_blank" rel="noopener noreferrer">
          Full size <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
        </a>
      </div>

      {count > 1 ? (
        <>
          <button
            type="button"
            className="lightbox__nav lightbox__nav--prev"
            onClick={(e) => {
              e.stopPropagation();
              prev();
            }}
            aria-label="Previous image"
          >
            <ChevronLeft className="h-6 w-6" />
          </button>
          <button
            type="button"
            className="lightbox__nav lightbox__nav--next"
            onClick={(e) => {
              e.stopPropagation();
              next();
            }}
            aria-label="Next image"
          >
            <ChevronRight className="h-6 w-6" />
          </button>
        </>
      ) : null}
    </div>,
    document.body
  );
}
