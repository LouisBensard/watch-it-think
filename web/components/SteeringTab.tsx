"use client";

import { api } from "@/lib/api";
import { cx } from "@/lib/format";
import type { SteerResponse } from "@/lib/types";
import { useApi, useDebounced } from "@/lib/useApi";
import { ErrorNotice, Skeleton } from "./Feedback";
import styles from "./SteeringTab.module.css";
import ui from "./ui.module.css";

export const STEER_PROMPT = "This morning I";
export const PRESETS = ["aviation radio", "cooking", "sports commentary", "legal contracts", "the ocean", "outer space"];
const SEED = 0;

export interface SteerSettings {
  toward: string;
  away: string;
  layer: number;
  strength: number;
}

interface SteeringTabProps {
  model: string;
  /** Layer pills for this model (1-indexed). */
  layers: number[];
  settings: SteerSettings;
  onChange: (settings: SteerSettings) => void;
}

function strengthLabel(s: SteerSettings): string {
  if (s.strength > 0) return `+${s.strength} toward ${s.toward}`;
  if (s.strength < 0) return `${s.strength} toward ${s.away}`;
  return "0 · no steering";
}

export default function SteeringTab({ model, layers, settings, onChange }: Readonly<SteeringTabProps>) {
  // Strength and layer re-run after 300 ms; typed concepts wait a little longer.
  const strength = useDebounced(settings.strength, 300);
  const layer = useDebounced(settings.layer, 300);
  const toward = useDebounced(settings.toward.trim(), 700);
  const away = useDebounced(settings.away.trim(), 700);
  const ready = toward !== "" && away !== "" && toward.toLowerCase() !== away.toLowerCase();
  const key = ready ? `steer|${model}|${toward}|${away}|${layer}|${strength}` : null;
  const result = useApi<SteerResponse>(key, (signal) =>
    api.steer({ model, prompt: STEER_PROMPT, toward, away, layer, strength, seed: SEED }, signal),
  );
  const set = (patch: Partial<SteerSettings>) => onChange({ ...settings, ...patch });
  // While a new strength loads, keep showing the last texts, dimmed.
  const shown = result.data ?? result.previous;
  const stale = result.data === null && shown !== null;
  const label = strengthLabel(settings);

  return (
    <section className={styles.layout} aria-label="Activation steering">
      <div className={cx(ui.card, styles.controls)}>
        <p className={styles.intro}>
          Build a direction from two sets of example prompts, then add it to the model&apos;s activations while it
          generates.
        </p>
        <div className={styles.fields}>
          <label className={styles.field}>
            <span className={ui.label}>Toward</span>
            <input
              className={styles.input}
              type="text"
              list="steer-presets"
              value={settings.toward}
              maxLength={80}
              onChange={(e) => set({ toward: e.target.value })}
            />
          </label>
          <label className={styles.field}>
            <span className={ui.label}>Away from</span>
            <input
              className={styles.input}
              type="text"
              list="steer-presets"
              value={settings.away}
              maxLength={80}
              onChange={(e) => set({ away: e.target.value })}
            />
          </label>
          <datalist id="steer-presets">
            {PRESETS.map((p) => (
              <option key={p} value={p} />
            ))}
          </datalist>
        </div>
        <div className={styles.group} role="group" aria-labelledby="inject-label">
          <span className={ui.label} id="inject-label">
            Inject at layer
          </span>
          <div className={styles.pills}>
            {layers.map((n) => (
              <button
                key={n}
                type="button"
                className={cx(ui.pill, ui.mono, styles.layerPill)}
                aria-pressed={n === settings.layer}
                onClick={() => set({ layer: n })}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
        <label className={styles.slider}>
          <span className={styles.sliderHead}>
            <span className={styles.muted}>Strength</span>
            <span className={cx(ui.mono, styles.strong)}>{label}</span>
          </span>
          <input
            type="range"
            min={-8}
            max={8}
            step={1}
            value={settings.strength}
            aria-valuetext={label}
            onChange={(e) => set({ strength: Number(e.target.value) })}
          />
          <span className={styles.ends} aria-hidden="true">
            <span>← {settings.away || "away"}</span>
            <span>{settings.toward || "toward"} →</span>
          </span>
        </label>
        <div className={cx(ui.mono, styles.formula)}>
          d = mean(h | toward) − mean(h | away) at layer {settings.layer}
          <br />h ← h + (strength / 8) × 2 × d, every token
          <br />both texts decoded greedily, so only the push differs
        </div>
      </div>

      <div className={styles.outputs}>
        {!ready ? (
          <div className={cx(ui.card, styles.output)}>
            <p className={ui.empty}>Pick two different concepts to build a direction.</p>
          </div>
        ) : result.error ? (
          <div className={cx(ui.card, styles.output)}>
            <ErrorNotice error={result.error} onRetry={result.retry} />
          </div>
        ) : (
          <>
            <div className={cx(ui.card, styles.output, stale && styles.stale)} aria-busy={result.loading}>
              <div className={ui.caps}>Baseline · strength 0</div>
              <TextOut text={shown?.baseline} />
            </div>
            <div className={cx(ui.card, styles.output, styles.steered, stale && styles.stale)} aria-busy={result.loading}>
              <div className={cx(ui.caps, styles.steeredLabel)}>Steered · {label}</div>
              <TextOut text={shown?.steered} steered />
            </div>
          </>
        )}
      </div>
    </section>
  );
}

function TextOut({ text, steered = false }: Readonly<{ text: string | undefined; steered?: boolean }>) {
  if (text === undefined) {
    return (
      <div className={styles.textSkeleton} aria-busy="true">
        <Skeleton height={16} />
        <Skeleton height={16} />
        <Skeleton width="60%" height={16} />
      </div>
    );
  }
  return (
    <p className={cx(ui.mono, styles.text)}>
      <span className={styles.prompt}>{STEER_PROMPT}</span>
      <span className={steered ? styles.steeredText : styles.baselineText}>{text}</span>
    </p>
  );
}
