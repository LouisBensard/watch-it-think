/** Class names joined, falsy entries dropped. */
export function cx(...names: Array<string | false | null | undefined>): string {
  return names.filter(Boolean).join(" ");
}

/** Split a token into its leading-space marker and a visible body ("·" + "Paris"). */
export function tokenParts(text: string): { lead: string; body: string } {
  const lead = text.startsWith(" ") ? "·" : "";
  const rest = lead ? text.slice(1) : text;
  return { lead, body: visible(rest) };
}

/** Make whitespace-only and control tokens visible. */
export function visible(text: string): string {
  if (text === "") return "␣";
  return text.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/^ +$/, (m) => "·".repeat(m.length));
}

/** Token text for prose ("the final answer “Paris”"): leading space dropped. */
export function plain(text: string): string {
  return visible(text.replace(/^ /, ""));
}

export function pct(p: number): string {
  if (p >= 0.995) return "100%";
  if (p >= 0.01) return `${Math.round(p * 100)}%`;
  if (p >= 0.001) return `${(p * 100).toFixed(1)}%`;
  return "<0.1%";
}

/** "… It is famous for the" — the last few tokens up to and including `index`. */
export function contextBefore(texts: string[], index: number, maxTokens = 6): string {
  const start = Math.max(0, index + 1 - maxTokens);
  const joined = texts.slice(start, index + 1).join("").replace(/\n/g, " ").trim();
  return start > 0 ? `… ${joined}` : joined;
}
