import React, { useRef, useState } from "react";
import { CircleHelp } from "lucide-react";

interface HelpTooltipProps {
  text: string;
}

export const HelpTooltip: React.FC<HelpTooltipProps> = ({ text }) => {
  const [coords, setCoords] = useState<{ x: number; y: number; above: boolean } | null>(
    null
  );
  const btnRef = useRef<HTMLSpanElement>(null);

  const handleEnter = () => {
    const el = btnRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const above = rect.top > 130;
    const x = Math.min(
      window.innerWidth - 150,
      Math.max(150, rect.left + rect.width / 2)
    );
    const y = above ? rect.top - 8 : rect.bottom + 8;
    setCoords({ x, y, above });
  };

  return (
    <span
      ref={btnRef}
      onMouseEnter={handleEnter}
      onMouseLeave={() => setCoords(null)}
      className="inline-flex cursor-help items-center text-slate-400 transition hover:text-cyan-500 dark:text-slate-500 dark:hover:text-cyan-400"
    >
      <CircleHelp className="h-3.5 w-3.5" />
      {coords && (
        <div
          style={{
            position: "fixed",
            left: coords.x,
            top: coords.y,
            transform: coords.above
              ? "translate(-50%, -100%)"
              : "translate(-50%, 0)",
          }}
          className="pointer-events-none z-[100] w-64 rounded-xl border border-slate-700/80 bg-slate-900/95 px-3 py-2 text-[11px] font-normal leading-relaxed text-slate-100 shadow-2xl backdrop-blur-md"
        >
          {text}
        </div>
      )}
    </span>
  );
};
