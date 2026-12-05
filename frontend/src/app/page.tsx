"use client";

import { useEffect, useState } from "react";
import {
  API_BASE_URL,
  fetchHealth,
  fetchSamples,
  predictLesion,
  type HealthResponse,
  type PredictResponse,
  type SampleLesion,
} from "@/lib/api";
import { PredictionCard } from "@/components/PredictionCard";
import { Eye, Loader2, SlidersHorizontal, Sparkles, Upload } from "lucide-react";

export default function TriageStudioPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleLesion[]>([]);
  const [selectedSample, setSelectedSample] = useState<SampleLesion | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [threshold, setThreshold] = useState(0.66);
  const [showGradcam, setShowGradcam] = useState(true);
  const [compareBaseline, setCompareBaseline] = useState(true);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchSamples()
      .then((list) => {
        setSamples(list);
        if (list.length > 0) {
          handleSampleSelect(list[1] ?? list[0]);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not reach backend API."));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleSampleSelect(sample: SampleLesion) {
    setSelectedSample(sample);
    setLoading(true);
    setError(null);
    try {
      const res = await predictLesion({
        sampleId: sample.id,
        compareBaseline,
        includeGradcam: true,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setSelectedSample(null);
    setLoading(true);
    setError(null);
    try {
      const res = await predictLesion({
        file,
        compareBaseline,
        includeGradcam: true,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload inference failed.");
    } finally {
      setLoading(false);
    }
  }

  const displayedImage =
    showGradcam && result?.gradcam_overlay_base64
      ? result.gradcam_overlay_base64
      : result?.original_preview_base64;

  return (
    <div className="space-y-6">
      {/* Hero / Status Header */}
      <div className="flex flex-col justify-between gap-4 rounded-2xl bg-gradient-to-r from-[#1B365D] to-[#0D7377] p-6 text-white shadow-sm lg:flex-row lg:items-center">
        <div>
          <div className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-3 py-1 text-xs font-semibold">
            <Sparkles className="h-3.5 w-3.5" />
            3-Seed Calibrated Deep Ensemble · ECE 0.0204 · 93.6% Malignant Safety
          </div>
          <h1 className="mt-2.5 text-2xl font-bold tracking-tight sm:text-3xl">
            Live Skin Lesion Reliability &amp; Selective Triage
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-100">
            Upload a dermoscopic lesion or pick a held-out MedIMeta test case to compare{" "}
            <strong>TrustSkin AI</strong> against the <strong>CS320 Baseline CNN</strong> with
            calibrated confidence, epistemic uncertainty, Grad-CAM attention, and live referral thresholding.
          </p>
        </div>

        <div className="shrink-0 rounded-xl bg-white/10 p-3.5 text-xs backdrop-blur-sm">
          <div className="font-semibold text-slate-100">Backend API Status</div>
          <div className="mt-1 flex items-center gap-2">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                health?.status === "ok" ? "bg-emerald-400" : "bg-amber-400"
              }`}
            />
            <span>
              {health?.status === "ok"
                ? `Online (${health.device.toUpperCase()} · ${health.models_ready ? "Trained Weights" : "Preview"})`
                : `Connecting to ${API_BASE_URL}`}
            </span>
          </div>
          {result && (
            <div className="mt-1 text-slate-200">
              Last inference: <span className="font-mono font-bold">{result.inference_ms} ms</span>
            </div>
          )}
        </div>
      </div>

      {/* Controls Row: Upload + Quick-Pick Samples */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left column: Image Viewer, Upload, Grad-CAM, Threshold */}
        <div className="space-y-4 lg:col-span-4">
          {/* Upload box */}
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-white p-5 text-center transition hover:border-[#0D7377] hover:bg-teal-50/30">
            <Upload className="h-6 w-6 text-[#0D7377]" />
            <span className="mt-2 text-sm font-semibold text-slate-800">
              Upload Dermoscopic Lesion Image
            </span>
            <span className="mt-0.5 text-xs text-slate-500">PNG, JPG, JPEG, or TIFF</span>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={handleFileUpload}
            />
          </label>

          {/* Visual Preview + Grad-CAM Toggle */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-sm font-bold text-[#1B365D]">
                <Eye className="h-4 w-4 text-[#0D7377]" />
                Lesion Inspector
              </span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold">
                <button
                  type="button"
                  onClick={() => setShowGradcam(false)}
                  className={`rounded-md px-2.5 py-1 ${
                    !showGradcam ? "bg-white text-[#1B365D] shadow-xs" : "text-slate-600"
                  }`}
                >
                  Original
                </button>
                <button
                  type="button"
                  onClick={() => setShowGradcam(true)}
                  className={`rounded-md px-2.5 py-1 ${
                    showGradcam ? "bg-[#0D7377] text-white shadow-xs" : "text-slate-600"
                  }`}
                >
                  Grad-CAM
                </button>
              </div>
            </div>

            <div className="relative flex aspect-square items-center justify-center overflow-hidden rounded-xl bg-slate-100">
              {loading ? (
                <div className="flex flex-col items-center gap-2 text-slate-500">
                  <Loader2 className="h-8 w-8 animate-spin text-[#0D7377]" />
                  <span className="text-xs font-medium">Running 3-Seed Ensemble + Grad-CAM…</span>
                </div>
              ) : displayedImage ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={displayedImage}
                  alt="Dermoscopic lesion preview"
                  className="h-full w-full object-cover"
                />
              ) : (
                <span className="text-xs text-slate-400">Select a sample or upload an image</span>
              )}
            </div>

            {showGradcam && result?.gradcam_overlay_base64 && (
              <p className="mt-2 text-[11px] text-slate-500">
                Grad-CAM heatmap from <code>ResNet-18 layer4</code> highlighting regions driving the
                ensemble&apos;s top prediction.
              </p>
            )}
          </div>

          {/* Selective Threshold Slider (Instant Client-Side) */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-sm font-bold text-[#1B365D]">
                <SlidersHorizontal className="h-4 w-4 text-[#0D7377]" />
                Selective Triage Threshold
              </span>
              <span className="rounded-md bg-teal-50 px-2 py-0.5 font-mono text-sm font-bold text-[#0D7377]">
                {(threshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              min={0.25}
              max={0.98}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="mt-3 w-full accent-[#0D7377]"
            />
            <div className="mt-2 grid grid-cols-3 gap-1.5 text-[11px]">
              {[
                { label: "90% Cov (0.49)", val: 0.49 },
                { label: "80% Cov (0.58)", val: 0.58 },
                { label: "70% Cov (0.66)", val: 0.66 },
              ].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => setThreshold(p.val)}
                  className={`rounded-lg border px-2 py-1 font-semibold transition ${
                    Math.abs(threshold - p.val) < 0.015
                      ? "border-[#0D7377] bg-teal-50 text-[#0D7377]"
                      : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <label className="mt-3 flex items-center gap-2 text-xs font-medium text-slate-700">
              <input
                type="checkbox"
                checked={compareBaseline}
                onChange={(e) => setCompareBaseline(e.target.checked)}
                className="rounded accent-[#1B365D]"
              />
              Compare side-by-side against CS320 Baseline CNN
            </label>
          </div>
        </div>

        {/* Right column: Sample Presets + Side-by-Side Predictions */}
        <div className="space-y-4 lg:col-span-8">
          {/* One-Click Real MedIMeta Test Cases */}
          {samples.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="mb-2.5 text-xs font-bold uppercase tracking-wide text-slate-500">
                One-Click Held-Out MedIMeta Test Cases
              </div>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                {samples.map((s) => {
                  const active = selectedSample?.id === s.id;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => handleSampleSelect(s)}
                      className={`group overflow-hidden rounded-xl border text-left transition ${
                        active
                          ? "border-[#0D7377] ring-2 ring-[#0D7377]/30"
                          : "border-slate-200 hover:border-slate-300"
                      }`}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={`${API_BASE_URL}${s.image_url}`}
                        alt={s.title}
                        className="h-20 w-full object-cover"
                      />
                      <div className="p-2">
                        <div className="line-clamp-1 text-xs font-bold text-slate-800">
                          {s.title}
                        </div>
                        <div className="text-[10px] font-medium text-slate-500">
                          GT: {s.true_code}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
              <strong>API Error:</strong> {error}. Ensure the FastAPI backend is running at{" "}
              <code>{API_BASE_URL}</code>.
            </div>
          )}

          {result && (
            <div
              className={`grid gap-4 ${
                result.baseline ? "md:grid-cols-2" : "grid-cols-1"
              }`}
            >
              <PredictionCard
                title="TrustSkin AI (3-Seed Deep Ensemble)"
                badge="ECE 0.0204 · Bal Acc 75.7%"
                prediction={result.ensemble}
                threshold={threshold}
                groundTruthName={selectedSample?.true_name}
              />
              {result.baseline && (
                <PredictionCard
                  title="CS320 Reference Baseline CNN"
                  badge="3-Block Scratch · Bal Acc 30.9%"
                  prediction={result.baseline}
                  threshold={threshold}
                  groundTruthName={selectedSample?.true_name}
                />
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
