"use client";

import type { FormEvent } from "react";
import { cx, tokenParts } from "@/lib/format";
import type { Token } from "@/lib/types";
import { ErrorNotice, Skeleton } from "./Feedback";
import styles from "./PromptPanel.module.css";
import ui from "./ui.module.css";

export const MAX_NEW_TOKENS = 12;

const EXAMPLES = [
  "The capital of France is",
  "The Statue of Liberty is in New",
  "Romeo and Juliet was written by William",
  "Monday, Tuesday, Wednesday,",
  "Once upon a time, a little fox",
  "The best way to learn a language is",
];
export const TEMPERATURE = 0.7;

interface PromptPanelProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  onGenerate: () => void;
  onPickExample: (prompt: string) => void;
  canGenerate: boolean;
  streaming: boolean;
  tokens: Token[];
  selected: number | null;
  onSelect: (index: number) => void;
  error: Error | null;
  inductionMode: boolean;
}

export default function PromptPanel(props: Readonly<PromptPanelProps>) {
  const { prompt, onPromptChange, onGenerate, onPickExample, canGenerate, streaming, tokens, selected, onSelect, error } =
    props;
  const { inductionMode } = props;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (canGenerate && !streaming) onGenerate();
  }

  return (
    <section className={cx(ui.card, styles.panel)} aria-label="Prompt and output">
      <form className={styles.row} onSubmit={submit}>
        <label className={styles.promptLabel}>
          <span className={ui.caps}>Prompt</span>
          <input
            className={styles.input}
            type="text"
            value={prompt}
            maxLength={1000}
            onChange={(e) => onPromptChange(e.target.value)}
            spellCheck={false}
            autoComplete="off"
          />
        </label>
        <div className={styles.actions}>
          <span className={cx(styles.limits, ui.mono)}>
            max {MAX_NEW_TOKENS} tokens · temp {TEMPERATURE}
          </span>
          <button
            type="submit"
            className={cx(ui.primaryButton, styles.generate)}
            disabled={!canGenerate || streaming || prompt.trim() === ""}
            aria-busy={streaming}
          >
            {streaming ? "Generating…" : "Generate"}
          </button>
        </div>
      </form>

      <div className={styles.examples} role="group" aria-label="Example prompts">
        <span className={ui.label}>Try</span>
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            className={styles.example}
            disabled={!canGenerate || streaming}
            aria-pressed={example === prompt}
            onClick={() => onPickExample(example)}
          >
            {example}
          </button>
        ))}
      </div>

      <div className={styles.output}>
        <div className={ui.label} id="output-caption">
          {inductionMode
            ? "Induction test · a random sequence, then the same sequence again · click a token to see where it looks"
            : "Output · click any token to inspect what the model predicted next"}
        </div>
        {error && <ErrorNotice error={error} onRetry={canGenerate ? onGenerate : undefined} />}
        <div className={styles.tokens} role="group" aria-labelledby="output-caption" aria-live="polite">
          {tokens.length === 0 && !error && (streaming || !canGenerate) && (
            <>
              {[44, 90, 40, 80, 40, 70, 30, 60].map((w, i) => (
                <Skeleton key={i} width={w} height={40} />
              ))}
            </>
          )}
          {tokens.map((tok, i) => {
            const { lead, body } = tokenParts(tok.text);
            const isSelected = i === selected;
            return (
              <button
                key={i}
                type="button"
                className={cx(styles.token, !tok.isPrompt && styles.generated)}
                aria-pressed={isSelected}
                aria-label={`Inspect the prediction after “${tok.text}” (token ${i + 1})`}
                onClick={() => onSelect(i)}
              >
                <span className={styles.lead} aria-hidden="true">
                  {lead}
                </span>
                {body}
              </button>
            );
          })}
          {streaming && tokens.length > 0 && <span className={styles.caret} aria-hidden="true" />}
        </div>
      </div>
    </section>
  );
}
