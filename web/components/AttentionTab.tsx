"use client";

import { api } from "@/lib/api";
import { cx, pct, plain, tokenParts } from "@/lib/format";
import type { AttentionResponse, HeadsResponse } from "@/lib/types";
import { useApi } from "@/lib/useApi";
import { ErrorNotice, Skeleton } from "./Feedback";
import styles from "./AttentionTab.module.css";
import ui from "./ui.module.css";

const REPEAT = 40;

interface AttentionTabProps {
  model: string;
  nLayer: number;
  nHead: number;
  heads: { data: HeadsResponse | null; error: Error | null; retry: () => void };
  head: string | null;
  onPickHead: (head: string) => void;
  tokenIds: number[];
  tokenTexts: string[];
  position: number;
  streaming: boolean;
  inductionMode: boolean;
  inductionBusy: boolean;
  inductionError: Error | null;
  onRunInduction: () => void;
  onBackToPrompt: () => void;
}

function parseHead(head: string): [number, number] {
  const [l, h] = head.split(".").map(Number);
  return [l ?? 0, h ?? 0];
}

export default function AttentionTab(props: Readonly<AttentionTabProps>) {
  const { model, nLayer, nHead, heads, head, onPickHead, tokenIds, tokenTexts, position, inductionMode } = props;
  const layerIndexes = Array.from({ length: nLayer }, (_, i) => i);
  const headIndexes = Array.from({ length: nHead }, (_, i) => i);
  // Wide models (16+ heads) get smaller cells so the grid still fits beside the pattern.
  const cell = nHead > 12 ? 20 : 26;
  const [layer, headIndex] = head ? parseHead(head) : [0, 0];
  // The whole sequence once streaming ends, so one cached pass serves every head and token.
  const ids = props.streaming ? tokenIds.slice(0, position + 1) : tokenIds;
  const key = head ? `attn|${model}|${layer}.${headIndex}|${position}|${ids.join(",")}` : null;
  const attn = useApi<AttentionResponse>(key, (signal) =>
    api.attention(model, ids, position, layer, headIndex, signal),
  );
  const induction = new Set(heads.data?.induction ?? []);
  const maxScore = Math.max(0.4, ...(heads.data?.scores.flat() ?? [0]));

  return (
    <section className={styles.layout} aria-label="Attention heads">
      <div className={cx(ui.card, styles.left)}>
        <div className={styles.leftHead}>
          <div className={styles.titles}>
            <h2 className={ui.title}>{nLayer * nHead} attention heads</h2>
            <p className={ui.label}>Rows are layers, columns are heads. Brighter = stronger induction pattern.</p>
          </div>
          {inductionMode ? (
            <button type="button" className={cx(ui.ghostButton, styles.toggle)} onClick={props.onBackToPrompt}>
              Back to the prompt
            </button>
          ) : (
            <button
              type="button"
              className={cx(ui.primaryButton, styles.toggle)}
              onClick={props.onRunInduction}
              disabled={props.inductionBusy || !heads.data}
              aria-busy={props.inductionBusy}
            >
              {props.inductionBusy ? "Running…" : "Run induction test"}
            </button>
          )}
        </div>
        {props.inductionError && <ErrorNotice error={props.inductionError} onRetry={props.onRunInduction} />}
        {heads.error ? (
          <ErrorNotice error={heads.error} onRetry={heads.retry} />
        ) : (
          <div className={styles.gridScroll}>
            <div
              className={styles.grid}
              role="grid"
              aria-label="Attention heads by layer"
              style={{ ["--cell" as string]: `${cell}px` }}
            >
              <div className={styles.gridRow} role="row">
                <div className={styles.corner} />
                {headIndexes.map((h) => (
                  <div key={h} className={cx(ui.mono, styles.colLabel)} role="columnheader">
                    {h}
                  </div>
                ))}
              </div>
              {layerIndexes.map((l) => (
                <div key={l} className={styles.gridRow} role="row">
                  <div className={cx(ui.mono, styles.rowLabel)} role="rowheader">
                    L{l}
                  </div>
                  {headIndexes.map((h) => {
                    const id = `${l}.${h}`;
                    const score = heads.data?.scores[l]?.[h];
                    if (score === undefined) return <Skeleton key={h} width={cell} height={cell} />;
                    // sqrt keeps weak-but-nonzero heads visible next to strong ones.
                    const alpha = 0.08 + 0.92 * Math.sqrt(Math.min(1, score / maxScore));
                    const isInduction = inductionMode && induction.has(id);
                    return (
                      <button
                        key={h}
                        type="button"
                        role="gridcell"
                        className={cx(styles.cell, isInduction && styles.inductionCell)}
                        style={{ background: `rgba(var(--attn-rgb), ${alpha.toFixed(2)})` }}
                        aria-label={`Layer ${l}, head ${h}, induction score ${score.toFixed(2)}${
                          induction.has(id) ? ", induction head" : ""
                        }`}
                        aria-pressed={id === head}
                        title={`${id} · induction score ${score.toFixed(2)}`}
                        onClick={() => onPickHead(id)}
                      />
                    );
                  })}
                </div>
              ))}
            </div>
          </div>
        )}
        <div className={styles.legend}>
          <span>
            <span className={styles.swatch} style={{ background: "var(--attn)" }} />
            Induction score
          </span>
          <span>
            <span className={styles.swatch} style={{ boxShadow: "0 0 0 2px var(--accent)" }} />
            Induction head
          </span>
          <span>
            <span className={styles.swatch} style={{ outline: "2px solid #FFFFFF" }} />
            Selected
          </span>
        </div>
      </div>

      <div className={cx(ui.card, styles.right)}>
        <div className={styles.titles}>
          <h2 className={ui.title}>{head ? `Layer ${layer}, head ${headIndex}` : "Pick a head"}</h2>
          <p className={ui.label}>
            Where the selected token looks when predicting what comes next. Shading = share of attention.
          </p>
        </div>
        {attn.error ? (
          <ErrorNotice error={attn.error} onRetry={attn.retry} />
        ) : (
          <div className={styles.attnTokens}>
            {attn.data
              ? attn.data.tokens.map((t, j) => {
                  const isQuery = j === attn.data!.tokens.length - 1;
                  const { lead, body } = j === 0 ? { lead: "", body: t.text } : tokenParts(t.text);
                  return (
                    <div key={j} className={styles.attnItem}>
                      <div
                        className={cx(ui.mono, styles.attnTok, isQuery && styles.query, t.weight > 0.45 && styles.dark)}
                        style={{ background: `rgba(var(--attn-rgb), ${(0.06 + t.weight * 0.94).toFixed(2)})` }}
                      >
                        <span className={styles.lead}>{lead}</span>
                        {body}
                      </div>
                      <div className={cx(ui.mono, styles.attnPct, t.weight > 0.4 && styles.attnPctStrong)}>
                        {pct(t.weight)}
                      </div>
                    </div>
                  );
                })
              : [60, 90, 50, 80, 50].map((w, i) => <Skeleton key={i} width={w} height={40} />)}
          </div>
        )}
        <div className={cx(ui.sunken, styles.note)}>
          <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
            <circle cx="9" cy="9" r="7.5" stroke="var(--accent)" strokeWidth="1.5" />
            <path d="M9 8v4.5M9 5.5v.5" stroke="var(--accent)" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          <p>{noteFor(head, inductionMode, induction, attn.data, tokenTexts, position)}</p>
        </div>
      </div>
    </section>
  );
}

function noteFor(
  head: string | null,
  inductionMode: boolean,
  induction: Set<string>,
  attn: AttentionResponse | null,
  texts: string[],
  position: number,
): string {
  if (!head || !attn) {
    return "Click any head to see its pattern. Then run the induction test: it feeds a repeated random sequence and outlines the heads that copy it forward.";
  }
  const weights = attn.tokens.map((t) => t.weight);
  const top = weights.indexOf(Math.max(...weights));
  // attn.tokens[0] is ⟨bos⟩, so token index j in the strip is attn index j + 1.
  if (inductionMode && position >= REPEAT) {
    const earlier = position - REPEAT;
    const next = earlier + 1;
    const copies = top === next + 1;
    if (induction.has(head) && copies) {
      return `Head ${head} jumps back to the token right after the earlier “${plain(texts[earlier] ?? "")}”, which is “${plain(
        texts[next] ?? "",
      )}”, and copies it forward. That is an induction head: the model has learned to continue patterns it has already seen.`;
    }
    if (copies) {
      return `Head ${head} attends to “${plain(texts[next] ?? "")}”, the token that followed this one last time: an induction-like pattern.`;
    }
  }
  if (top === 0) {
    return `Head ${head} mostly looks at the first token (an “attention sink”), which works as a resting place when the head has nothing to do here.${
      inductionMode ? " Try one of the heads outlined in orange." : ""
    }`;
  }
  if (top === attn.tokens.length - 2) {
    return `Head ${head} mostly looks at the token just before this one.${
      inductionMode ? " Try one of the heads outlined in orange." : ""
    }`;
  }
  if (top === attn.tokens.length - 1) {
    return `Head ${head} mostly looks at the selected token itself.`;
  }
  return `Head ${head} puts most of its attention on “${plain(attn.tokens[top]?.text ?? "")}” (${pct(weights[top] ?? 0)}).`;
}
