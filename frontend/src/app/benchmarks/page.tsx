"use client";

import { useEffect, useState } from "react";
import { fetchBenchmarks, type BenchmarkPayload } from "@/lib/api";

function fmtPct(v: string | number | undefined): string {
  if (v === undefined || v === null || v === "") return "—";
  const n = Number(v);
  return Number.isNaN(n) ? String(v) : `${(n * 100).toFixed(2)}%`;
}

function fmtNum(v: string | number | undefined, digits = 4): string {
  if (v === undefined || v === null || v === "") return "—";
  const n = Number(v);
  return Number.isNaN(n) ? String(v) : n.toFixed(digits);
}

export default function BenchmarksPage() {
  const [data, setData] = useState<BenchmarkPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchBenchmarks()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load benchmarks."));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
        {error}
      </div>
    );
  }

  if (!data) {
    return <div className="py-12 text-center text-sm text-slate-500">Loading verified Phase 5 benchmarks…</div>;
  }

  const keyMcNemar = data.mcnemar_tests.filter((row) => {
    const c = String(row.comparison ?? "");
    return c.startsWith("deep_ensemble") || c.startsWith("abl_r3s") || c.startsWith("resnet18_mc");
  });

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-[#1B365D]">
          Controlled Ablations &amp; Statistical Evidence
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          All numbers evaluated strictly once on the held-out MedIMeta Dermatoscopy test split (n = 1,512).
        </p>
      </div>

      {/* 1. Single-Factor Ablation Ladder */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-lg font-bold text-[#1B365D]">
          1. Single-Factor Ablation Ladder (B0 → R1 → R2 → R3 / R3s)
        </h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="px-3 py-2.5 font-semibold">Experiment</th>
                <th className="px-3 py-2.5 font-semibold">Accuracy</th>
                <th className="px-3 py-2.5 font-semibold">Balanced Acc</th>
                <th className="px-3 py-2.5 font-semibold">Macro F1</th>
                <th className="px-3 py-2.5 font-semibold">ECE (After)</th>
                <th className="px-3 py-2.5 font-semibold">Brier ↓</th>
                <th className="px-3 py-2.5 font-semibold">AURC ↓</th>
                <th className="px-3 py-2.5 font-semibold">Err-AUROC ↑</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.ablation_ladder.map((row) => (
                <tr key={String(row.experiment)} className="hover:bg-slate-50">
                  <td className="px-3 py-2.5 font-mono font-semibold text-slate-900">
                    {String(row.experiment)}
                  </td>
                  <td className="px-3 py-2.5">{fmtPct(row.accuracy)}</td>
                  <td className="px-3 py-2.5 font-semibold text-[#0D7377]">
                    {fmtPct(row.balanced_accuracy)}
                  </td>
                  <td className="px-3 py-2.5 font-semibold">{fmtPct(row.macro_f1)}</td>
                  <td className="px-3 py-2.5">{fmtNum(row.ece_after)}</td>
                  <td className="px-3 py-2.5">{fmtNum(row.brier_after)}</td>
                  <td className="px-3 py-2.5">{fmtNum(row.aurc)}</td>
                  <td className="px-3 py-2.5">{fmtNum(row.error_auroc_ent)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 2. Uncertainty Method Comparison */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-lg font-bold text-[#1B365D]">
          2. Uncertainty Method Comparison (Deterministic vs. MC Dropout vs. Deep Ensemble)
        </h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="px-3 py-2.5 font-semibold">Method</th>
                <th className="px-3 py-2.5 font-semibold">Accuracy</th>
                <th className="px-3 py-2.5 font-semibold">Balanced Acc</th>
                <th className="px-3 py-2.5 font-semibold">Macro F1</th>
                <th className="px-3 py-2.5 font-semibold">ECE ↓</th>
                <th className="px-3 py-2.5 font-semibold">Brier ↓</th>
                <th className="px-3 py-2.5 font-semibold">AURC ↓</th>
                <th className="px-3 py-2.5 font-semibold">Err-AUROC (Conf)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.uncertainty_comparison.map((row) => {
                const isEns = String(row.method).includes("Deep Ensemble");
                return (
                  <tr
                    key={String(row.method)}
                    className={isEns ? "bg-teal-50/70 font-semibold" : "hover:bg-slate-50"}
                  >
                    <td className="px-3 py-2.5 text-slate-900">{String(row.method)}</td>
                    <td className="px-3 py-2.5">{fmtPct(row.accuracy)}</td>
                    <td className="px-3 py-2.5 text-[#0D7377]">{fmtPct(row.balanced_accuracy)}</td>
                    <td className="px-3 py-2.5">{fmtPct(row.macro_f1)}</td>
                    <td className="px-3 py-2.5">{fmtNum(row.ece)}</td>
                    <td className="px-3 py-2.5">{fmtNum(row.brier)}</td>
                    <td className="px-3 py-2.5">{fmtNum(row.aurc_conf)}</td>
                    <td className="px-3 py-2.5">{fmtNum(row.error_auroc_conf)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 3. Paired McNemar Significance Tests */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-lg font-bold text-[#1B365D]">
          3. Paired McNemar Significance Tests vs. CS320 Baseline CNN
        </h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="px-3 py-2.5 font-semibold">Comparison</th>
                <th className="px-3 py-2.5 font-semibold">Difficult Subset</th>
                <th className="px-3 py-2.5 font-semibold">Fixed</th>
                <th className="px-3 py-2.5 font-semibold">Regressed</th>
                <th className="px-3 py-2.5 font-semibold">Net Gain</th>
                <th className="px-3 py-2.5 font-semibold">Exact p-value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {keyMcNemar.map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50">
                  <td className="px-3 py-2.5 font-mono text-xs text-slate-900">
                    {String(row.comparison)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs">{String(row.subset)}</td>
                  <td className="px-3 py-2.5 text-emerald-700">+{String(row.n_fixed_by_model)}</td>
                  <td className="px-3 py-2.5 text-rose-700">-{String(row.n_regressed_by_model)}</td>
                  <td className="px-3 py-2.5 font-bold text-[#1B365D]">+{String(row.net_gain)}</td>
                  <td className="px-3 py-2.5 font-mono text-xs">
                    {Number(row.p_value).toExponential(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
