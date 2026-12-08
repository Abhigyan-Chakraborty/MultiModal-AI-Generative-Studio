import React from "react";

interface SplashScreenProps {
  onDismiss: () => void;
}

export const SplashScreen: React.FC<SplashScreenProps> = ({ onDismiss }) => {
  return (
    <div
      onClick={onDismiss}
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#09070f] cursor-pointer overflow-hidden"
    >
      {/* Subtle dark matte radial violet halo */}
      <div
        className="pointer-events-none absolute w-[540px] h-[540px] rounded-full blur-3xl opacity-55"
        style={{
          background:
            "radial-gradient(circle, rgba(139,92,246,0.34) 0%, rgba(88,28,135,0.14) 48%, transparent 72%)",
        }}
      />

      <div className="relative flex flex-col items-center gap-6 px-6 text-center">
        <div className="p-6 rounded-2xl bg-[#110d1d]/75 border border-purple-500/25 shadow-[0_0_50px_rgba(139,92,246,0.22)] backdrop-blur-md">
          <img
            src="/nays-logo.png"
            alt="Nay's Imaginations Custom Logo"
            className="w-56 md:w-64 h-auto object-contain logo-glow-hero select-none"
          />
        </div>

        <div className="space-y-1.5">
          <h1 className="text-xl md:text-2xl font-semibold tracking-[0.22em] uppercase text-purple-50">
            Nay&apos;s Imaginations
          </h1>
          <p className="text-xs tracking-[0.18em] uppercase text-purple-300/75">
            Regional AI Synthesis &amp; Precision Blend Studio
          </p>
        </div>

        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onDismiss();
          }}
          className="mt-2 px-5 py-2 rounded-full bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-500 hover:to-purple-500 text-xs font-semibold tracking-wider uppercase text-white violet-cta-glow border border-purple-400/35 transition cursor-pointer"
        >
          Enter Studio
        </button>
      </div>
    </div>
  );
};
