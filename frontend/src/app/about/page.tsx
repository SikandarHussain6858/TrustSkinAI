import { API_BASE_URL } from "@/lib/api";

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h1 className="text-2xl font-bold text-[#1B365D]">
          TrustSkin AI — Architecture &amp; Methodology
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          Built for <strong>CS320: Artificial Neural Networks &amp; Deep Learning (Project P08)</strong> at
          NUST SEECS, TrustSkin AI studies how to make 7-class dermoscopic skin lesion recognition
          dependable on ambiguous and minority lesions using the standardized{" "}
          <strong>MedIMeta Dermatoscopy</strong> benchmark (11,720 images, 58.3:1 class imbalance).
        </p>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">
          <div className="rounded-xl bg-slate-50 p-4 ring-1 ring-slate-200">
            <h2 className="text-sm font-bold text-[#1B365D]">Inference Backend (HF Spaces)</h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Containerized FastAPI service running CPU PyTorch with a pure-PyTorch ResNet-18
              3-Seed Deep Ensemble (calibrated temperatures 1.14, 1.24, 1.12), CS320 Baseline CNN,
              and <code>layer4</code> Grad-CAM visual attention.
            </p>
            <a
              href={`${API_BASE_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-block text-xs font-semibold text-[#0D7377] hover:underline"
            >
              Open Interactive Swagger API Docs →
            </a>
          </div>

          <div className="rounded-xl bg-slate-50 p-4 ring-1 ring-slate-200">
            <h2 className="text-sm font-bold text-[#1B365D]">Strict Split Governance</h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Trained strictly on MedIMeta <code>train</code> (10,015), model-selected and
              temperature-calibrated strictly on <code>val</code> (193), and evaluated once on{" "}
              <code>test</code> (1,512) with 1,000-resample bootstrap 95% CIs and paired McNemar tests.
            </p>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-[#1B365D]">Group Contributions (BSAI-2k24)</h2>
        <ul className="mt-3 space-y-2 text-sm text-slate-700">
          <li>
            <strong>Alap Gohar (502082):</strong> MedIMeta dataset preparation, EDA, class-weight
            pipeline, and CS320 Reference Baseline CNN.
          </li>
          <li>
            <strong>Muhammad Sikandar Hussain (502808):</strong> Regularized MC Dropout &amp; ResNet-18
            models, single-factor ablation ladder, Deep Ensemble evaluation, and Colab GPU execution.
          </li>
          <li>
            <strong>Shaheer Muzaffar Khan (509535):</strong> Post-hoc Temperature Scaling, calibration
            metrics, selective classification, and formal difficult-case statistical evaluation.
          </li>
        </ul>
      </div>
    </div>
  );
}
