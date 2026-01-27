"use client";

import { useCallback, useEffect, useState } from "react";

interface State<T> {
  key: string | null;
  data: T | null;
  error: Error | null;
}

/**
 * Fetch `fetcher` whenever `key` changes (null = idle). Aborts the previous request,
 * and only reports data/errors that belong to the current key.
 */
export function useApi<T>(key: string | null, fetcher: (signal: AbortSignal) => Promise<T>) {
  const [state, setState] = useState<State<T>>({ key: null, data: null, error: null });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (key === null) return;
    const controller = new AbortController();
    // Keep the old data around (as `previous`) until the new response arrives.
    setState((s) => ({ key: s.key, data: s.data, error: null }));
    fetcher(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setState({ key, data, error: null });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setState({ key, data: null, error: err instanceof Error ? err : new Error(String(err)) });
      });
    return () => controller.abort();
    // `fetcher` is intentionally excluded: `key` captures everything it depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt]);

  const current = state.key === key;
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  return {
    data: current ? state.data : null,
    /** The last data received for any key, for showing stale results while loading. */
    previous: state.data,
    error: current ? state.error : null,
    loading: key !== null && (!current || (state.data === null && state.error === null)),
    retry,
  };
}

export function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return debounced;
}
