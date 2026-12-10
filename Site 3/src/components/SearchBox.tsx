import { useEffect, useId, useRef, useState } from "react";
import type { Result, Search } from "../map/search";
import { resultDetail, resultLabel } from "../map/ui";

interface Props {
  search: Pick<Search, "query">;
  onPick: (r: Result) => void;
}

export default function SearchBox({ search, onPick }: Props) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<Result[]>([]);
  const [active, setActive] = useState(0);
  const [open, setOpen] = useState(false);
  const listId = useId();
  const seq = useRef(0);

  useEffect(() => {
    const n = ++seq.current;
    if (!q.trim()) {
      setResults([]);
      return;
    }
    const t = setTimeout(() => {
      search
        .query(q)
        .then((r) => {
          if (n !== seq.current) return;
          setResults(r);
          setActive(0);
        })
        .catch(() => n === seq.current && setResults([]));
    }, 120);
    return () => clearTimeout(t);
  }, [q, search]);

  const pick = (r: Result) => {
    onPick(r);
    setQ(resultLabel(r));
    setOpen(false);
  };

  const showList = open && results.length > 0;

  return (
    <div className="search">
      <input
        type="search"
        value={q}
        placeholder="Search a city, town or village…"
        aria-label="Search places"
        role="combobox"
        aria-expanded={showList}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={showList ? `${listId}-${active}` : undefined}
        onChange={(e) => {
          setQ(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            setActive((a) => Math.min(results.length - 1, a + 1));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setActive((a) => Math.max(0, a - 1));
          } else if (e.key === "Enter" && results[active]) {
            e.preventDefault();
            pick(results[active]);
          } else if (e.key === "Escape") setOpen(false);
        }}
      />
      {showList && (
        <ul id={listId} role="listbox" className="results">
          {results.map((r, i) => (
            <li
              key={r.type === "country" ? `c${r.id}` : `${r.place.name}${r.place.x}${r.place.y}`}
              id={`${listId}-${i}`}
              role="option"
              aria-selected={i === active}
              className={i === active ? "active" : undefined}
              onMouseDown={(e) => {
                e.preventDefault();
                pick(r);
              }}
              onMouseEnter={() => setActive(i)}
            >
              <span className="name">{resultLabel(r)}</span>
              <span className="detail">{resultDetail(r)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
