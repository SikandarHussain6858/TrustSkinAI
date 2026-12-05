"use client";

import type { ModelPrediction } from "@/lib/api";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";

interface PredictionCardProps {
  title: string;
  badge: string;
  prediction: ModelPrediction;
  threshold: number;
  groundTruthName?: string | null;
}

export function PredictionCard({
  title,
  badge,
  prediction,
  threshold,
  groundTruthName,
}: PredictionCardProps) {
  const accepted = prediction.confidence >= threshold;
  const isCorrect = groundTruthName ? prediction.pred_name === groundTruthName : null;

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-start justify-between gap-2">
        <div>
          <span className="inline-block rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
            {badge}
          </span>
          <h3 className="mt-1 text-base font-bold text-[#1B365D]">{title}</h3>
        </div>
        {isCorrect !== null && (
          <span
            className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
              isCorrect
                ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                : "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
            }`}
          >
            {isCorrect ? "Matches GT" : "Misclassified"}
          </span>
        )}
      </div>

      {/* Selective Triage Decision Banner */}
      <div
        className={`mt-4 flex items-start gap-3 rounded-xl border p-3.5 ${
          !accepted
            ? "border-rose-200 bg-rose-50 text-rose-900"
            : prediction.is_malignant
              ? "border-amber-200 bg-amber-50 text-amber-900"
              : "border-emerald-200 bg-emerald-50 text-emerald-900"
        }`}
      >
        {!accepted ? (
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
        ) : prediction.is_malignant ? (
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
        ) : (
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
        )}
        <div className="text-sm">
          <div className="font-bold">
            {!accepted
              ? "REFER TO DERMATOLOGIST (UNCERTAIN)"
              : prediction.is_malignant
                ? `ACCEPT — MALIGNANT CLASS: ${prediction.pred_name}`
                : `ACCEPT PREDICTION: ${prediction.pred_name}`}
          </div>
          <div className="mt-0.5 text-xs opacity-90">
            {!accepted
              ? `Top guess: ${prediction.pred_name} (${(prediction.confidence * 100).toFixed(1)}% < ${(threshold * 100).toFixed(0)}% threshold)`
              : `Calibrated confidence ${(prediction.confidence * 100).toFixed(1)}% meets threshold (${(threshold * 100).toFixed(0)}%)`}
          </div>
        </div>
      </div>

      {groundTruthName && (
        <p className="mt-2.5 text-xs text-slate-500">
          Held-out MedIMeta Ground Truth:{" "}
          <span className="font-semibold text-slate-800">{groundTruthName}</span>
        </p>
      )}

      {/* Key Reliability Metrics */}
      <div className="mt-4 grid grid-cols-3 gap-2.5">
        <div className="rounded-xl bg-slate-50 p-2.5 text-center ring-1 ring-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Confidence</div>
          <div className="mt-0.5 text-lg font-bold text-slate-900">
            {(prediction.confidence * 100).toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl bg-slate-50 p-2.5 text-center ring-1 ring-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Entropy</div>
          <div className="mt-0.5 text-lg font-bold text-slate-900">
            {prediction.entropy.toFixed(3)}
          </div>
        </div>
        <div className="rounded-xl bg-slate-50 p-2.5 text-center ring-1 ring-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Epistemic MI</div>
          <div className="mt-0.5 text-lg font-bold text-slate-900">
            {prediction.epistemic_mi.toFixed(4)}
          </div>
        </div>
      </div>

      {/* Class Probability Bars */}
      <div className="mt-4 space-y-2">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Class Probability Distribution
        </div>
        {prediction.probabilities.map((item) => (
          <div key={item.code} className="space-y-0.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700">
                <span className="font-bold text-slate-900">{item.code}</span> — {item.name}
                {item.is_malignant && (
                  <span className="ml-1.5 rounded bg-amber-100 px-1 py-0.5 text-[10px] font-semibold text-amber-800">
                    Malignant
                  </span>
                )}
              </span>
              <span className="font-mono font-semibold text-slate-800">
                {(item.probability * 100).toFixed(1)}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full rounded-full transition-all ${
                  item.is_malignant ? "bg-amber-500" : "bg-[#0D7377]"
                }`}
                style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
