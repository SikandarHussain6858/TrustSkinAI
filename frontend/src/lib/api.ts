export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:7860";

export interface ClassProbability {
  class_idx: number;
  code: string;
  name: string;
  probability: number;
  is_malignant: boolean;
}

export interface ModelPrediction {
  model_name: string;
  pred_idx: number;
  pred_code: string;
  pred_name: string;
  is_malignant: boolean;
  confidence: number;
  entropy: number;
  epistemic_mi: number;
  probabilities: ClassProbability[];
}

export interface PredictResponse {
  ensemble: ModelPrediction;
  baseline: ModelPrediction | null;
  gradcam_overlay_base64: string | null;
  original_preview_base64: string | null;
  inference_ms: number;
  weights_loaded: boolean;
  disclaimer: string;
}

export interface SampleLesion {
  id: string;
  title: string;
  subtitle: string;
  test_index: number;
  true_label_idx: number;
  true_code: string;
  true_name: string;
  image_url: string;
}

export interface HealthResponse {
  status: string;
  device: string;
  ensemble_loaded: boolean;
  baseline_loaded: boolean;
  models_ready: boolean;
  hf_model_repo: string | null;
}

export interface BenchmarkPayload {
  ablation_ladder: Array<Record<string, string | number>>;
  uncertainty_comparison: Array<Record<string, string | number>>;
  difficult_case_metrics: Array<Record<string, string | number>>;
  mcnemar_tests: Array<Record<string, string | number>>;
  bootstrap_ci: Array<Record<string, string | number>>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchSamples(): Promise<SampleLesion[]> {
  const res = await fetch(`${API_BASE_URL}/api/v1/samples`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch sample lesions (${res.status})`);
  return res.json();
}

export async function fetchBenchmarks(): Promise<BenchmarkPayload> {
  const res = await fetch(`${API_BASE_URL}/api/v1/benchmarks`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch benchmarks (${res.status})`);
  return res.json();
}

export async function predictLesion(params: {
  file?: File;
  sampleId?: string;
  compareBaseline?: boolean;
  includeGradcam?: boolean;
}): Promise<PredictResponse> {
  const form = new FormData();
  if (params.file) {
    form.append("file", params.file);
  } else if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  }
  form.append("compare_baseline", String(params.compareBaseline ?? true));
  form.append("include_gradcam", String(params.includeGradcam ?? true));

  const res = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Prediction failed (${res.status}): ${detail}`);
  }
  return res.json();
}
