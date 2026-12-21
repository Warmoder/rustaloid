import React from "react";

interface VuMeterProps {
  label: string;
  db: number;
  gateDb?: number;
  badgeText?: string;
  badgeActive?: boolean;
}

function dbToPercent(db: number): number {
  const clamped = Math.max(-80, Math.min(0, db));
  return ((clamped + 80) / 80) * 100;
}

export const VuMeter: React.FC<VuMeterProps> = ({
  label,
  db,
  gateDb,
  badgeText,
  badgeActive,
}) => {
  const pct = dbToPercent(db);
  const gatePct = gateDb !== undefined ? dbToPercent(gateDb) : null;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <div className="flex items-center gap-2">
          <span className="font-medium text-slate-600 dark:text-slate-300">
            {label}
          </span>
          {badgeText && (
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                badgeActive
                  ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                  : "bg-slate-200 text-slate-500 dark:bg-slate-800 dark:text-slate-400"
              }`}
            >
              {badgeText}
            </span>
          )}
        </div>
        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
          {db <= -79.5 ? "-∞ dB" : `${db.toFixed(1)} dB`}
        </span>
      </div>

      <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-200/80 dark:bg-slate-800/90">
        <div
          className="h-full rounded-full bg-gradient-to-r from-cyan-500 via-violet-500 to-rose-500 transition-[width] duration-75"
          style={{ width: `${pct}%` }}
        />
        {gatePct !== null && (
          <div
            className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-amber-400 shadow-[0_0_6px_rgba(251,191,36,0.9)]"
            style={{ left: `${gatePct}%` }}
            title={`Noise Gate: ${gateDb} dB`}
          />
        )}
      </div>
    </div>
  );
};
