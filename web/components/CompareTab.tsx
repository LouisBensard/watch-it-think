"use client";

import { api } from "@/lib/api";
import { cx } from "@/lib/format";
import type { AblationVariant, CompareModel, CompareResponse } from "@/lib/types";
import { useApi } from "@/lib/useApi";
import { ErrorNotice, Skeleton } from "./Feedback";
import styles from "./CompareTab.module.css";
import TrainingChart from "./TrainingChart";
import ui from "./ui.module.css";

// Columns for models I train myself; they read "not trained yet" until their weights exist.
const isMine = (m: CompareModel) => m.id.startsWith("gpt2-");

interface Row {
  metric: string;
  value: (m: CompareModel) => string | null;
}

const ROWS: Row[] = [
  {
    metric: "Size",
    value: (m) => {
      const { params_m: p, n_layer: n } = m.metrics ?? {};
      if (p == null || n == null) return null;
      return `${p >= 1000 ? `${(p / 1000).toFixed(1)}B` : `${p}M`} · ${n} layers`;
    },
  },
  {
    metric: "Facts known (top guess right, of 20)",
    value: (m) => (m.metrics?.facts_known == null ? null : `${m.metrics.facts_known} / ${m.metrics.facts_total ?? 20}`),
  },
  {
    metric: "Layer where the right answer first becomes the top guess (avg.)",
    value: (m) => {
      const { paris_layer: l, n_layer: n } = m.metrics ?? {};
      if (l == null) return null;
      return n ? `${l.toFixed(1)} of ${n} (${Math.round((l / n) * 100)}% deep)` : l.toFixed(1);
    },
  },
  {
    metric: "Induction heads found",
    value: (m) => {
      const heads = m.metrics?.induction_heads;
      if (!heads) return null;
      if (!heads.length) return "none";
      const names = heads.slice(0, 5).map((h) => h.head).join(", ");
      return `${heads.length} · ${names}${heads.length > 5 ? ", …" : ""}`;
    },
  },
  {
    metric: "Validation loss on FineWeb-Edu",
    value: (m) => (m.metrics?.val_loss == null ? null : m.metrics.val_loss.toFixed(3)),
  },
  {
    metric: "Loss at positions 0–511 → 512–1023",
    value: (m) => {
      const lc = m.metrics?.long_context;
      return lc ? `${lc.loss_0_511.toFixed(3)} → ${lc.loss_512_1023.toFixed(3)}` : null;
    },
  },
  {
    metric: "HellaSwag accuracy",
    value: (m) => (m.metrics?.hellaswag_acc_norm == null ? null : `${(m.metrics.hellaswag_acc_norm * 100).toFixed(1)}%`),
  },
];

function Missing({ model }: Readonly<{ model: CompareModel }>) {
  return (
    <span className={styles.missing}>
      –<span className={styles.missingNote}>{isMine(model) && !model.loaded ? "not trained yet" : "not evaluated yet"}</span>
    </span>
  );
}

export default function CompareTab() {
  const compare = useApi<CompareResponse>("compare", (signal) => api.compare(signal));

  return (
    <div className={styles.stack}>
      <section className={cx(ui.card, styles.card)} aria-labelledby="compare-title">
        <div className={styles.titles}>
          <h2 className={ui.title} id="compare-title">
            Same measurements, every model
          </h2>
          <p className={ui.label}>
            What changes inside a model as it gets bigger and newer? The last two columns are GPT-2s I train myself,
            one with learned positions and one with rotary positions.
          </p>
        </div>
        {compare.error ? (
          <ErrorNotice error={compare.error} onRetry={compare.retry} />
        ) : (
          <div className={styles.tableScroll} tabIndex={0} aria-label="Comparison table">
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Measurement</th>
                  {compare.data
                    ? compare.data.models.map((m) => (
                        <th key={m.id} scope="col" className={cx(isMine(m) && styles.mine)}>
                          {m.label}
                        </th>
                      ))
                    : [0, 1, 2].map((i) => (
                        <th key={i} scope="col">
                          <Skeleton width={140} height={12} />
                        </th>
                      ))}
                </tr>
              </thead>
              <tbody>
                {ROWS.map((row) => (
                  <tr key={row.metric}>
                    <th scope="row">{row.metric}</th>
                    {compare.data
                      ? compare.data.models.map((m) => {
                          const v = row.value(m);
                          return (
                            <td key={m.id} className={cx(ui.mono, styles.cell)}>
                              {v ?? <Missing model={m} />}
                            </td>
                          );
                        })
                      : [0, 1, 2].map((i) => (
                          <td key={i}>
                            <Skeleton width={80} height={12} />
                          </td>
                        ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className={cx(ui.card, styles.card)} aria-labelledby="training-title">
        <div className={styles.titles}>
          <h2 className={ui.title} id="training-title">
            Training
          </h2>
          <p className={ui.label}>
            Validation loss while training both models on the same 10B tokens, and the 3-seed ablation at 1B tokens.
          </p>
        </div>
        {compare.error ? null : compare.data ? (
          <div className={styles.trainingGrid}>
            <TrainingChart curves={compare.data.training} />
            <Ablation variants={compare.data.ablation?.variants} />
          </div>
        ) : (
          <Skeleton height={240} />
        )}
      </section>
    </div>
  );
}

function Ablation({ variants }: Readonly<{ variants: Partial<Record<"learned" | "rope", AblationVariant>> | undefined }>) {
  const items: Array<{ key: "rope" | "learned"; label: string }> = [
    { key: "rope", label: "RoPE" },
    { key: "learned", label: "Learned positions" },
  ];
  return (
    <div className={cx(ui.sunken, styles.ablation)}>
      <div className={ui.label}>Ablation · final validation loss, mean ± std over 3 seeds</div>
      {items.map(({ key, label }) => {
        const v = variants?.[key];
        return (
          <div key={key} className={styles.ablationRow}>
            <span>{label}</span>
            {v ? (
              <span className={ui.mono}>
                {v.mean.toFixed(3)} ± {v.std.toFixed(3)}
              </span>
            ) : (
              <span className={styles.missing}>
                –<span className={styles.missingNote}>not trained yet</span>
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
