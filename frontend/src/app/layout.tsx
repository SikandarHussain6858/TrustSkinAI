import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "TrustSkin AI — Reliable Skin Lesion Recognition",
  description:
    "CS320 Fall 2026 (P08) — Uncertainty-Aware 7-Class Dermoscopic Skin Lesion Classification with 3-Seed Deep Ensemble, Temperature Scaling, Selective Referral & Grad-CAM.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen flex flex-col bg-slate-50 text-slate-900 antialiased">
        <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
          <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
            <Link href="/" className="flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#1B365D] text-sm font-bold text-white shadow-sm">
                TS
              </span>
              <div>
                <div className="text-base font-bold tracking-tight text-[#1B365D]">
                  TrustSkin AI
                </div>
                <div className="text-[11px] font-medium text-slate-500">
                  CS320 P08 · Calibrated Ensemble Triage
                </div>
              </div>
            </Link>

            <nav className="flex items-center gap-1 sm:gap-2 text-sm font-medium">
              <Link
                href="/"
                className="rounded-lg px-3 py-1.5 text-slate-700 hover:bg-slate-100 hover:text-[#1B365D]"
              >
                Triage Studio
              </Link>
              <Link
                href="/benchmarks"
                className="rounded-lg px-3 py-1.5 text-slate-700 hover:bg-slate-100 hover:text-[#1B365D]"
              >
                Benchmarks &amp; Stats
              </Link>
              <Link
                href="/about"
                className="rounded-lg px-3 py-1.5 text-slate-700 hover:bg-slate-100 hover:text-[#1B365D]"
              >
                Methodology
              </Link>
            </nav>
          </div>

          <div className="border-t border-amber-200 bg-amber-50 px-4 py-1.5 text-center text-xs font-medium text-amber-900">
            Educational Research Prototype Only (NUST SEECS — CS320) · Not validated or intended for clinical diagnosis or patient care.
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {children}
        </main>

        <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
          TrustSkin AI · Alap Gohar, Muhammad Sikandar Hussain &amp; Shaheer Muzaffar Khan · MedIMeta Dermatoscopy (Woerner et al., 2025)
        </footer>
      </body>
    </html>
  );
}
