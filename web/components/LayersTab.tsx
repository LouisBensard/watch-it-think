"use client";

import { api } from "@/lib/api";
import { cx, pct, plain } from "@/lib/format";
import type { LensResponse } from "@/lib/types";
import { useApi } from "@/lib/useApi";
import { ErrorNotice, Skeleton } from "./Feedback";
import styles from "./LayersTab.module.css";
import ui from "./ui.module.css";

const CHART_HEIGHT = 124;

interface LayersTabProps {
  model: string;
  nLayer: number;
  tokenIds: number[];
  position: number;
  /** The next token was sampled: follow the model's own top guess instead of it. */
  followModel: boolean;
  /** While tokens stream in, send only the needed prefix so each new token doesn't refetch. */
  streaming: boolean;
  layer: number;
  onLayerChange: (layer: number) => void;
}

export default function LayersTab(props: Readonly<LayersTabProps>) {
  const { model, nLayer: N_LAYERS, tokenIds, position, followModel, streaming, layer, onLayerChange } = props;
  // Once streaming ends, the whole sequence is sent: the server runs one forward pass for
  // it and answers every later token click from cache.
  const ids = streaming ? tokenIds.slice(0, position + 2) : tokenIds;
  const targetIsAnswer = followModel || position + 1 >= tokenIds.length;
  const key = `lens|${model}|${position}|${followModel}|${ids.join(",")}`;
  const lens = useApi<LensResponse>(key, (signal) => api.lens(model, ids, position, followModel, signal));

  return (
    <section className={styles.layout} aria-label="Logit lens">
      <div className={cx(ui.card, styles.left)}>
        <p className={styles.intro}>
          What would the model say if it had to answer at each layer? This is the “logit lens”: every layer&apos;s
          hidden state is passed through the final unembedding.
        </p>
        <label className={styles.slider}>
          <span className={styles.sliderHead}>
            <span className={styles.muted}>Layer</span>
            <span className={cx(ui.mono, styles.strong)}>
              {layer} of {N_LAYERS}
            </span>
          </span>
          <input
            type="range"
            min={1}
            max={N_LAYERS}
            step={1}
            value={layer}
            onChange={(e) => onLayerChange(Number(e.target.value))}
            aria-valuetext={`Layer ${layer} of ${N_LAYERS}`}
          />
        </label>
        {lens.error ? (
          <ErrorNotice error={lens.error} onRetry={lens.retry} />
        ) : lens.data ? (
          <LensSummary data={lens.data} layer={layer} targetIsAnswer={targetIsAnswer} />
        ) : (
          <SummarySkeleton />
        )}
      </div>

      <div className={cx(ui.card, styles.right)}>
        <div className={styles.rowsHead}>
          <span>Layer · top 3 next-token guesses</span>
          <span>Later layers unlock as you drag</span>
        </div>
        {lens.error ? null : lens.data ? (
          lens.data.layers.map((row) => {
            const scale = Math.max(0.4, ...lens.data!.layers.flatMap((l) => l.top.slice(0, 3).map((t) => t.prob)));
            return (
              <div
                key={row.layer}
                className={cx(styles.row, row.layer === layer && styles.current, row.layer > layer && styles.locked)}
                aria-current={row.layer === layer ? "true" : undefined}
              >
                <div className={cx(ui.mono, styles.rowLabel)}>L{row.layer}</div>
                <div className={styles.chips}>
                  {row.top.slice(0, 3).map((t) => {
                    const isTarget = t.id === lens.data!.target_id;
                    return (
                      <div key={t.id} className={styles.chip}>
                        <div className={cx(ui.mono, styles.chipHead)}>
                          <span className={cx(styles.chipTok, isTarget && styles.target)}>{plain(t.token)}</span>
                          <span className={styles.muted}>{pct(t.prob)}</span>
                        </div>
                        <div className={styles.track}>
                          <div
                            className={cx(styles.bar, isTarget && styles.barTarget)}
                            style={{ width: `${Math.min(100, (t.prob / scale) * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })
        ) : (
          Array.from({ length: N_LAYERS }, (_, i) => (
            <div key={i} className={styles.row}>
              <Skeleton width={28} height={12} />
              <div className={styles.chips}>
                <Skeleton height={24} />
                <Skeleton height={24} />
                <Skeleton height={24} />
              </div>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function LensSummary({
  data,
  layer,
  targetIsAnswer,
}: Readonly<{ data: LensResponse; layer: number; targetIsAnswer: boolean }>) {
  const row = data.layers[layer - 1];
  const top = row?.top[0];
  if (!top) return null;
  const isTarget = top.id === data.target_id;
  const probs = data.target_prob_by_layer;
  const scale = Math.max(0.05, ...probs);

  return (
    <>
      <div className={cx(ui.sunken, styles.topBox)}>
        <div className={ui.label}>Top guess at layer {layer}</div>
        <div className={cx(ui.mono, styles.topTok, isTarget && styles.target)}>“{plain(top.token)}”</div>
        <div className={styles.topNote}>
          {pct(top.prob)} probability ·{" "}
          {targetIsAnswer
            ? isTarget
              ? "the final answer has taken over"
              : "the final answer has not emerged yet"
            : isTarget
              ? "it already expects the actual next token"
              : "the actual next token is not on top yet"}
        </div>
      </div>
      <div className={styles.chartBlock}>
        <div className={styles.chartTitle}>
          <span className={ui.label} id="lens-chart-title">
            Probability of {targetIsAnswer ? "the final answer" : "the actual next token"} “{plain(data.target)}” by
            layer
          </span>
          <span className={cx(ui.mono, styles.scaleNote)}>max {pct(Math.max(...probs))}</span>
        </div>
        <div className={styles.chart} role="img" aria-labelledby="lens-chart-title" aria-describedby="lens-chart-values">
          {probs.map((p, i) => {
            const n = i + 1;
            return (
              <div
                key={n}
                className={cx(styles.col, n === layer && styles.colCurrent, n < layer && styles.colPast)}
                style={{ height: `${Math.max(3, Math.round((p / scale) * CHART_HEIGHT))}px` }}
                title={`Layer ${n}: ${pct(p)}`}
              />
            );
          })}
        </div>
        <div className={styles.axis} aria-hidden="true">
          {probs.map((_, i) => (
            <div key={i} className={cx(ui.mono, styles.tick, i + 1 === layer && styles.tickCurrent)}>
              {i + 1}
            </div>
          ))}
        </div>
        <p id="lens-chart-values" className="visually-hidden">
          {probs.map((p, i) => `Layer ${i + 1}: ${pct(p)}`).join(", ")}
        </p>
      </div>
    </>
  );
}

function SummarySkeleton() {
  return (
    <>
      <div className={cx(ui.sunken, styles.topBox)}>
        <Skeleton width={120} height={12} />
        <Skeleton width={160} height={40} />
        <Skeleton width={220} height={14} />
      </div>
      <Skeleton height={150} />
    </>
  );
}
