import type { ModelInfo } from "@/lib/types";
import { Skeleton } from "./Feedback";
import styles from "./Header.module.css";

export const REPO_URL = "https://github.com/LouisBensard/watch-it-think";

interface HeaderProps {
  models: ModelInfo[] | null;
  modelId: string | null;
  onPickModel: (id: string) => void;
}

export default function Header({ models, modelId, onPickModel }: Readonly<HeaderProps>) {
  return (
    <header className={styles.header}>
      <div className={styles.brand}>
        <svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">
          <rect x="1" y="1" width="34" height="34" rx="9" stroke="var(--accent)" strokeWidth="2" />
          <path d="M9 12h18M9 18h18M9 24h18" stroke="#5B6678" strokeWidth="2" strokeLinecap="round" />
          <circle cx="22" cy="18" r="3.5" fill="var(--accent)" />
        </svg>
        <div className={styles.titles}>
          <h1 className={styles.title}>Watch It Think</h1>
          <p className={styles.subtitle}>What a language model thinks, layer by layer</p>
        </div>
      </div>
      <div className={styles.models} role="group" aria-label="Model">
        <span className={styles.modelLabel}>Model</span>
        {models === null
          ? [180, 140, 200].map((w) => <Skeleton key={w} width={w} height={40} />)
          : models.map((m) => (
              <button
                key={m.id}
                type="button"
                className={styles.model}
                aria-pressed={m.id === modelId}
                onClick={() => onPickModel(m.id)}
              >
                {m.label}
              </button>
            ))}
        <a className={styles.github} href={REPO_URL}>
          GitHub
        </a>
      </div>
    </header>
  );
}
