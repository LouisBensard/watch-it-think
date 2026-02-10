export interface ModelInfo {
  id: string;
  label: string;
  n_layer: number;
  n_head: number;
  steer_layers: number[];
  steer_default: number;
}

export interface Token {
  id: number;
  text: string;
  isPrompt: boolean;
}

export interface TokenProb {
  id: number;
  token: string;
  prob: number;
}

export interface LensLayer {
  layer: number;
  top: TokenProb[];
}

export interface LensResponse {
  layers: LensLayer[];
  target: string;
  target_id: number;
  target_prob_by_layer: number[];
}

export interface AttendedToken {
  text: string;
  weight: number;
}

export interface AttentionResponse {
  tokens: AttendedToken[];
}

export interface HeadsResponse {
  scores: number[][];
  induction: string[];
}

export interface InductionSequenceResponse {
  token_ids: number[];
  tokens: string[];
  query_position: number;
}

export interface SteerResponse {
  baseline: string;
  steered: string;
}

export interface InductionHead {
  head: string;
  score: number;
}

export interface ModelMetrics {
  params_m?: number;
  n_layer?: number;
  facts_known?: number;
  facts_total?: number;
  val_loss?: number;
  long_context?: { loss_0_511: number; loss_512_1023: number };
  hellaswag_acc_norm?: number;
  paris_layer?: number | null;
  induction_heads?: InductionHead[];
}

export interface CompareModel {
  id: string;
  label: string;
  loaded: boolean;
  metrics: ModelMetrics | null;
}

export interface AblationVariant {
  seeds: number[];
  final_val_loss: number[];
  mean: number;
  std: number;
}

export interface Ablation {
  tokens?: number;
  variants: Partial<Record<"learned" | "rope", AblationVariant>>;
}

export interface CurvePoint {
  step: number;
  tokens: number;
  val_loss: number;
}

export interface CompareResponse {
  models: CompareModel[];
  ablation: Ablation | null;
  training: Partial<Record<"learned" | "rope", CurvePoint[]>>;
}

export type TabId = "layers" | "attention" | "steering" | "compare";
