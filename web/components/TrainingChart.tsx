import type { CurvePoint } from "@/lib/types";
import styles from "./CompareTab.module.css";

const W = 560;
const H = 240;
const PAD = { left: 44, right: 16, top: 12, bottom: 32 };

const SERIES: Array<{ key: "rope" | "learned"; label: string; color: string; dash?: string }> = [
  { key: "rope", label: "RoPE", color: "var(--accent)" },
  { key: "learned", label: "Learned positions", color: "var(--attn)", dash: "6 4" },
];

interface TrainingChartProps {
  curves: Partial<Record<"learned" | "rope", CurvePoint[]>>;
}

function niceTicks(min: number, max: number, count: number): number[] {
  const step = (max - min) / (count - 1);
  return Array.from({ length: count }, (_, i) => min + i * step);
}

export default function TrainingChart({ curves }: Readonly<TrainingChartProps>) {
  const present = SERIES.filter((s) => (curves[s.key]?.length ?? 0) > 0);
  if (present.length === 0) {
    return (
      <div className={styles.chartEmpty}>
        <span className={styles.missing}>
          –<span className={styles.missingNote}>not trained yet</span>
        </span>
        <span className={styles.chartEmptyNote}>The validation-loss curves appear here once the main runs finish.</span>
      </div>
    );
  }

  const points = present.flatMap((s) => curves[s.key] ?? []);
  const maxTokens = Math.max(...points.map((p) => p.tokens));
  // Clip the first steps' very high loss so the interesting part of the curve is visible.
  const losses = points.map((p) => p.val_loss).sort((a, b) => a - b);
  const yMin = Math.floor((losses[0] ?? 0) * 10) / 10;
  const yMax = Math.min(losses[losses.length - 1] ?? 1, (losses[0] ?? 0) + 2.5);
  const x = (t: number) => PAD.left + (t / maxTokens) * (W - PAD.left - PAD.right);
  const y = (l: number) => PAD.top + (1 - (Math.min(l, yMax) - yMin) / (yMax - yMin || 1)) * (H - PAD.top - PAD.bottom);

  return (
    <figure className={styles.chartFigure}>
      <svg viewBox={`0 0 ${W} ${H}`} className={styles.chartSvg} role="img" aria-labelledby="training-chart-title">
        <title id="training-chart-title">Validation loss against training tokens for both main runs</title>
        {niceTicks(yMin, yMax, 5).map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} stroke="var(--border)" />
            <text x={PAD.left - 8} y={y(v) + 4} textAnchor="end" className={styles.axisText}>
              {v.toFixed(1)}
            </text>
          </g>
        ))}
        {niceTicks(0, maxTokens, 5).map((t) => (
          <text key={t} x={x(t)} y={H - 10} textAnchor="middle" className={styles.axisText}>
            {(t / 1e9).toFixed(t === 0 ? 0 : 1)}B
          </text>
        ))}
        {present.map((s) => (
          <polyline
            key={s.key}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dash}
            points={(curves[s.key] ?? []).map((p) => `${x(p.tokens).toFixed(1)},${y(p.val_loss).toFixed(1)}`).join(" ")}
          />
        ))}
      </svg>
      <figcaption className={styles.legend}>
        {SERIES.map((s) => {
          const last = curves[s.key]?.at(-1);
          return (
            <span key={s.key}>
              <svg width="22" height="8" aria-hidden="true">
                <line x1="0" x2="22" y1="4" y2="4" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} />
              </svg>
              {s.label}
              {last ? ` · ${last.val_loss.toFixed(3)}` : " · not trained yet"}
            </span>
          );
        })}
        <span>x: training tokens · y: validation loss</span>
      </figcaption>
    </figure>
  );
}
