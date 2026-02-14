"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, streamGenerate } from "@/lib/api";
import { contextBefore } from "@/lib/format";
import type { HeadsResponse, ModelInfo, TabId, Token } from "@/lib/types";
import { useApi } from "@/lib/useApi";
import AttentionTab from "./AttentionTab";
import CompareTab from "./CompareTab";
import { ErrorNotice, WakeNotice } from "./Feedback";
import Header, { REPO_URL } from "./Header";
import LayersTab from "./LayersTab";
import PromptPanel, { MAX_NEW_TOKENS, TEMPERATURE } from "./PromptPanel";
import SteeringTab, { type SteerSettings } from "./SteeringTab";
import styles from "./App.module.css";

const DEFAULT_PROMPT = "The capital of France is";
const WAKE_NOTICE_AFTER_MS = 2500;
const TABS: Array<{ id: TabId; label: string }> = [
  { id: "layers", label: "Layers" },
  { id: "attention", label: "Attention" },
  { id: "steering", label: "Steering" },
  { id: "compare", label: "Compare models" },
];

interface InductionState {
  tokens: Token[];
  selected: number;
}

const DEFAULT_STEER = { toward: "the ocean", away: "outer space", strength: 4 };

export default function App() {
  const models = useApi<ModelInfo[]>("models", (signal) => api.models(signal));
  const [slowStart, setSlowStart] = useState(false);
  const [modelId, setModelId] = useState<string | null>(null);
  const model = models.data?.find((m) => m.id === modelId) ?? null;

  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [tokens, setTokens] = useState<Token[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [generateError, setGenerateError] = useState<Error | null>(null);
  const streamAbort = useRef<AbortController | null>(null);
  const generatedFor = useRef<string | null>(null);

  const [tab, setTab] = useState<TabId>("layers");
  const [layer, setLayer] = useState(12);
  const [head, setHead] = useState<string | null>(null);
  const [induction, setInduction] = useState<InductionState | null>(null);
  const [inductionBusy, setInductionBusy] = useState(false);
  const [inductionError, setInductionError] = useState<Error | null>(null);
  const [steer, setSteer] = useState<SteerSettings>({ ...DEFAULT_STEER, layer: 6 });

  const heads = useApi<HeadsResponse>(modelId ? `heads|${modelId}` : null, (signal) => api.heads(modelId!, signal));

  // A friendly notice if the first request is slow (the server is waking from sleep).
  useEffect(() => {
    if (models.data || models.error) return;
    const id = setTimeout(() => setSlowStart(true), WAKE_NOTICE_AFTER_MS);
    return () => clearTimeout(id);
  }, [models.data, models.error]);

  useEffect(() => {
    if (models.data && models.data.length > 0 && (modelId === null || !models.data.some((m) => m.id === modelId))) {
      setModelId(models.data[0]!.id);
    }
  }, [models.data, modelId]);

  // Per-model defaults: the deepest layer, the model's steering layer, no head picked yet.
  useEffect(() => {
    if (!model) return;
    setLayer(model.n_layer);
    setHead(null);
    setInduction(null);
    setSteer((s) => ({ ...s, layer: model.steer_default }));
  }, [model]);

  // Default head: the strongest induction head, else the highest-scoring head.
  useEffect(() => {
    if (!heads.data || head !== null) return;
    setHead(heads.data.induction[0] ?? topHead(heads.data));
  }, [heads.data, head]);

  const generate = useCallback(
    async (text: string, seed?: number) => {
      if (!modelId) return;
      streamAbort.current?.abort();
      const controller = new AbortController();
      streamAbort.current = controller;
      setInduction(null);
      setTokens([]);
      setSelected(null);
      setGenerateError(null);
      setStreaming(true);
      const body = {
        model: modelId,
        prompt: text,
        max_new_tokens: MAX_NEW_TOKENS,
        temperature: TEMPERATURE,
        seed: seed ?? Math.floor(Math.random() * 2 ** 31),
        greedy_first: true, // the first new token is the model's own answer to the prompt
      };
      try {
        let count = 0;
        await streamGenerate(
          body,
          (token) => {
            count += 1;
            const index = count - 1;
            setTokens((prev) => [...prev, token]);
            // Default selection: the last prompt token.
            if (token.isPrompt) setSelected(index);
          },
          controller.signal,
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          setGenerateError(err instanceof Error ? err : new Error(String(err)));
        }
      } finally {
        if (streamAbort.current === controller) setStreaming(false);
      }
    },
    [modelId],
  );

  // Token ids differ between models, so (re)generate whenever the model changes.
  useEffect(() => {
    if (modelId && generatedFor.current !== modelId) {
      generatedFor.current = modelId;
      void generate(prompt, 0);
    }
  }, [modelId, generate, prompt]);

  useEffect(() => () => streamAbort.current?.abort(), []);

  const runInduction = useCallback(async () => {
    if (!modelId) return;
    setInductionBusy(true);
    setInductionError(null);
    try {
      const seq = await api.inductionSequence(modelId, 0);
      setInduction({
        tokens: seq.token_ids.map((id, i) => ({ id, text: seq.tokens[i] ?? "", isPrompt: true })),
        selected: seq.query_position,
      });
      if (heads.data) setHead(heads.data.induction[0] ?? topHead(heads.data));
    } catch (err) {
      setInductionError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setInductionBusy(false);
    }
  }, [modelId, heads.data]);

  const stripTokens = induction ? induction.tokens : tokens;
  const stripSelected = induction ? induction.selected : selected;
  const tokenIds = useMemo(() => stripTokens.map((t) => t.id), [stripTokens]);
  const tokenTexts = useMemo(() => stripTokens.map((t) => t.text), [stripTokens]);

  function select(index: number) {
    if (induction) setInduction({ ...induction, selected: index });
    else setSelected(index);
  }

  function pickExample(text: string) {
    setPrompt(text);
    void generate(text);
  }

  const ready = model !== null && stripSelected !== null && stripTokens.length > 0;
  // When the next token was sampled by the model, the lens follows the model's own top guess
  // instead of that random sample (the API treats the selected token as the last one).
  const nextIsSampled = ready && stripTokens[stripSelected! + 1]?.isPrompt === false;

  return (
    <div className={styles.page}>
      <Header models={models.data} modelId={modelId} onPickModel={setModelId} />

      {models.error ? (
        <ErrorNotice error={models.error} onRetry={models.retry} />
      ) : (
        !models.data && slowStart && <WakeNotice />
      )}
      {models.data && models.data.length === 0 && (
        <ErrorNotice error={new Error("No models are loaded on the server.")} onRetry={models.retry} />
      )}

      <PromptPanel
        prompt={prompt}
        onPromptChange={setPrompt}
        onGenerate={() => void generate(prompt)}
        onPickExample={pickExample}
        canGenerate={modelId !== null}
        streaming={streaming}
        tokens={stripTokens}
        selected={stripSelected}
        onSelect={select}
        error={generateError}
        inductionMode={induction !== null}
      />

      <nav className={styles.tabs} aria-label="Views">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={styles.tab}
            aria-pressed={tab === t.id}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
        {ready && tab !== "steering" && tab !== "compare" && (
          <span className={styles.context}>
            Inspecting the prediction after “{contextBefore(tokenTexts, stripSelected!)}” · {model.label}
          </span>
        )}
      </nav>

      <main className={styles.main}>
        {tab === "layers" &&
          (ready ? (
            <LayersTab
              model={model.id}
              nLayer={model.n_layer}
              tokenIds={tokenIds}
              position={stripSelected!}
              followModel={nextIsSampled}
              streaming={streaming}
              layer={Math.min(layer, model.n_layer)}
              onLayerChange={setLayer}
            />
          ) : (
            <Waiting />
          ))}
        {tab === "attention" &&
          (ready ? (
            <AttentionTab
              model={model.id}
              nLayer={model.n_layer}
              nHead={model.n_head}
              heads={heads}
              head={head}
              onPickHead={setHead}
              tokenIds={tokenIds}
              tokenTexts={tokenTexts}
              position={stripSelected!}
              streaming={streaming && induction === null}
              inductionMode={induction !== null}
              inductionBusy={inductionBusy}
              inductionError={inductionError}
              onRunInduction={() => void runInduction()}
              onBackToPrompt={() => setInduction(null)}
            />
          ) : (
            <Waiting />
          ))}
        {tab === "steering" &&
          (model ? (
            <SteeringTab model={model.id} layers={model.steer_layers} settings={steer} onChange={setSteer} />
          ) : (
            <Waiting />
          ))}
        {tab === "compare" && <CompareTab />}
      </main>

      <footer className={styles.footer}>
        <span>Every number on this page is read live from the model with forward hooks.</span>
        <span>
          Model code, hooks and UI built from scratch · <a href={REPO_URL}>Code</a>
        </span>
      </footer>
    </div>
  );
}

function topHead(heads: HeadsResponse): string {
  let best = "0.0";
  let bestScore = -1;
  heads.scores.forEach((row, l) =>
    row.forEach((s, h) => {
      if (s > bestScore) {
        bestScore = s;
        best = `${l}.${h}`;
      }
    }),
  );
  return best;
}

function Waiting() {
  return <p className={styles.waiting}>Generate some text above to inspect it.</p>;
}
