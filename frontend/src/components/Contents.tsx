"use client";

import { useEffect, useState } from "react";

/** The list of chapters, marking the one being read. */
export function Contents({ chapters }: { chapters: readonly (readonly [string, string])[] }) {
  const [current, setCurrent] = useState("");

  useEffect(() => {
    const update = () => {
      const line = window.innerHeight * 0.3;
      const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
      const passed = chapters.filter(
        ([id]) => (document.getElementById(id)?.getBoundingClientRect().top ?? Infinity) < line,
      );
      setCurrent((atEnd ? chapters : passed).at(-1)?.[0] ?? "");
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [chapters]);

  return (
    <nav className="contents" aria-label="Contents">
      <ol>
        {chapters.map(([id, title]) => (
          <li key={id}>
            <a href={`#${id}`} aria-current={current === id ? "true" : undefined}>
              {title}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
