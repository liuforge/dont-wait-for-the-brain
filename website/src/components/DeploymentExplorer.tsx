import { useState } from "react";

// Appendix G of the paper (Table VIII): on-time tasks per hour and planner calls per attempt,
// estimated from the simulated episodes with zero reset time; point estimates.
type Row = { label: string; react: number; ours: number; callsReact: number; callsOurs: number; ratio: number };
const DATA: Record<string, { note: string; rows: Row[] }> = {
  "Oracle plan content": {
    note: "Simulator plan text and coordinates, oracle completion timing; 1 VLA seed.",
    rows: [
      { label: "0.3 s", react: 161, ours: 158, callsReact: 4.5, callsOurs: 1.9 , ratio: 0.98 },
      { label: "1 s", react: 144, ours: 156, callsReact: 4.5, callsOurs: 1.9 , ratio: 1.09 },
      { label: "3 s", react: 105, ours: 148, callsReact: 4.5, callsOurs: 1.9 , ratio: 1.41 },
      { label: "6 s", react: 65, ours: 123, callsReact: 4.5, callsOurs: 1.9 , ratio: 1.89 },
      { label: "20 s", react: 12, ours: 57, callsReact: 4.4, callsOurs: 1.9 , ratio: 4.62 },
    ],
  },
  "8B planner": {
    note: "Zero-shot Qwen3-VL-8B planner with injected latency, oracle completion timing; 2 VLA seeds.",
    rows: [
      { label: "6 s", react: 37.3, ours: 67.1, callsReact: 3.8, callsOurs: 2.6 , ratio: 1.80 },
      { label: "20 s", react: 5.6, ours: 37.0, callsReact: 3.7, callsOurs: 1.8 , ratio: 6.65 },
    ],
  },
  "Measured computation": {
    note: "All components learned; measured planner and grounder time charged as simulated time; 1 VLA seed.",
    rows: [
      { label: "8B local, 1.4 s", react: 18.8, ours: 20.7, callsReact: 3.9, callsOurs: 3.3 , ratio: 1.10 },
      { label: "8B-Thinking, 17.6 s", react: 2.0, ours: 7.1, callsReact: 3.9, callsOurs: 2.5 , ratio: 3.53 },
    ],
  },
};

const C = { base: "#A0A0A0", ours: "#00897B", lat: "#C8761A" };

export function DeploymentExplorer() {
  const keys = Object.keys(DATA);
  const [setting, setSetting] = useState(keys[0]);
  const [hover, setHover] = useState<string | null>(null);
  const { note, rows } = DATA[setting];
  const max = Math.max(...rows.flatMap((r) => [r.react, r.ours]));

  return (
    <div className="not-prose my-8 rounded-xl border border-zinc-200 p-4 sm:p-6">
      <div className="mb-4 flex flex-wrap gap-2 text-sm" role="tablist">
        {keys.map((k) => (
          <button
            key={k}
            role="tab"
            aria-selected={k === setting}
            onClick={() => setSetting(k)}
            className={`rounded-full px-3 py-1 font-medium transition-colors ${
              k === setting ? "bg-[#00897B] text-white" : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200"
            }`}
          >
            {k}
          </button>
        ))}
      </div>
      <div className="mb-2 flex gap-5 text-xs text-zinc-600">
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-3 w-5 rounded-sm" style={{ background: C.base }} />Reactive</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-3 w-5 rounded-sm" style={{ background: C.ours }} />PR-deadline (65 s deadline)</span>
      </div>
      <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-3 gap-y-2 text-sm">
        <div className="text-xs text-zinc-500">Latency</div>
        <div className="text-xs text-zinc-500">On-time tasks per hour</div>
        <div className="text-right text-xs text-zinc-500">Ratio</div>
        {rows.map((r) => (
          <Row key={r.label} r={r} max={max} setHover={setHover} />
        ))}
      </div>
      <div className="mt-3 min-h-5 text-xs text-zinc-700">{hover ?? "Hover a bar for planner calls per attempt."}</div>
      <p className="mt-2 text-xs text-zinc-500">
        {note} Estimate from the simulated episodes: each attempt ends at success, failure or the 65 s deadline and the next
        starts with zero reset time; ratios are point estimates without intervals (paper, Appendix G).
      </p>
    </div>
  );
}

function Row({ r, max, setHover }: { r: Row; max: number; setHover: (s: string | null) => void }) {
  const bar = (v: number, color: string, who: string, calls: number) => (
    <div
      className="flex items-center gap-2"
      onMouseEnter={() => setHover(`${who} at ${r.label}: ${v} on-time tasks/h, ${calls} planner calls per attempt`)}
      onMouseLeave={() => setHover(null)}
    >
      <div className="h-3.5 rounded-r" style={{ width: `${Math.max(0.5, (100 * v) / max) * 0.82}%`, background: color }} />
      <span className="text-xs tabular-nums text-zinc-700">{v}</span>
    </div>
  );
  return (
    <>
      <div className="font-medium whitespace-nowrap" style={{ color: C.lat }}>{r.label}</div>
      <div className="flex flex-col gap-1 py-1">
        {bar(r.react, C.base, "Reactive", r.callsReact)}
        {bar(r.ours, C.ours, "PR-deadline", r.callsOurs)}
      </div>
      <div className="text-right font-semibold tabular-nums" style={{ color: r.ratio >= 1 ? C.ours : "#5E5E5E" }}>
        {r.ratio.toFixed(2)}×
      </div>
    </>
  );
}
