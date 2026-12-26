import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  Cpu,
  FolderOpen,
  Gauge,
  Globe,
  Palette,
  RotateCcw,
  Sparkles,
  X,
  CheckCircle2,
  AlertCircle,
} from "lucide-react";
import {
  AppConfig,
  BackendBenchmarkResult,
  SystemBackendReport,
  ThemeId,
} from "../types";
import { LANGUAGE_OPTIONS, TranslationKey } from "../i18n";

export const THEME_PRESETS: {
  id: ThemeId;
  labelKey: TranslationKey;
  badge: string;
  swatches: [string, string];
}[] = [
  {
    id: "dark",
    labelKey: "darkTheme",
    badge: "DARK",
    swatches: ["#0f172a", "#06b6d4"],
  },
  {
    id: "light",
    labelKey: "lightTheme",
    badge: "LIGHT",
    swatches: ["#f8fafc", "#0ea5e9"],
  },
  {
    id: "miku",
    labelKey: "mikuTheme",
    badge: "01",
    swatches: ["#39c5bb", "#ff4081"],
  },
  {
    id: "teto",
    labelKey: "tetoTheme",
    badge: "0401",
    swatches: ["#ff2e5b", "#f59e0b"],
  },
  {
    id: "aero",
    labelKey: "aeroTheme",
    badge: "AERO",
    swatches: ["#38bdf8", "#34d399"],
  },
  {
    id: "win95",
    labelKey: "win95Theme",
    badge: "95",
    swatches: ["#008080", "#000080"],
  },
];

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  config: AppConfig;
  onUpdateConfig: (patch: Partial<AppConfig>, restartIfRunning?: boolean) => void;
  onProfilesDirChanged: () => void;
  backendReport: SystemBackendReport | null;
  t: (key: TranslationKey) => string;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  onClose,
  config,
  onUpdateConfig,
  onProfilesDirChanged,
  backendReport,
  t,
}) => {
  const [testing, setTesting] = useState(false);
  const [benchResults, setBenchResults] = useState<BackendBenchmarkResult[]>(
    []
  );
  const [resolvedProfilesDir, setResolvedProfilesDir] = useState("");

  useEffect(() => {
    if (!open) return;
    invoke<string>("get_default_profiles_dir")
      .then(setResolvedProfilesDir)
      .catch(console.error);
  }, [open, config.profilesDir]);

  if (!open) return null;

  const handleBenchmark = async () => {
    setTesting(true);
    try {
      const results = await invoke<BackendBenchmarkResult[]>(
        "run_backend_benchmark"
      );
      setBenchResults(results);
    } catch (err) {
      console.error("Benchmark failed:", err);
    } finally {
      setTesting(false);
    }
  };

  const handleChooseProfilesDir = async () => {
    const selected = await openDialog({
      directory: true,
      multiple: false,
    });
    if (!selected || Array.isArray(selected)) return;
    onUpdateConfig({ profilesDir: selected }, true);
    setTimeout(onProfilesDirChanged, 150);
  };

  const handleResetProfilesDir = () => {
    onUpdateConfig({ profilesDir: null }, true);
    setTimeout(onProfilesDirChanged, 150);
  };

  const getBenchFor = (id: string) =>
    benchResults.find((r) => r.backendId === id);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm">
      <div className="th-card w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <h2 className="text-lg font-semibold text-slate-900 dark:text-white">
            {t("settings")}
          </h2>
          <button
            onClick={onClose}
            className="th-btn-surface rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="max-h-[75vh] space-y-6 overflow-y-auto p-6">
          {/* Appearance & Language */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              {t("appearance")}
            </h3>
            <div className="space-y-4">
              <div className="th-subcard rounded-xl border border-slate-200 p-4 dark:border-slate-800 dark:bg-slate-950/40">
                <div className="mb-2.5 flex items-center gap-2 text-sm font-medium text-slate-700 dark:text-slate-200">
                  <Palette className="h-4 w-4 text-cyan-500" />
                  {t("theme")}
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                  {THEME_PRESETS.map((th) => {
                    const active = config.theme === th.id;
                    return (
                      <button
                        key={th.id}
                        onClick={() => onUpdateConfig({ theme: th.id })}
                        className={`flex items-center justify-between rounded-lg px-3 py-2 text-left text-xs font-semibold transition ${
                          active
                            ? "th-btn-primary shadow-sm"
                            : "th-btn-surface bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                        }`}
                      >
                        <span className="flex items-center gap-2 truncate">
                          <span
                            className="h-3.5 w-3.5 shrink-0 rounded-full ring-1 ring-black/20"
                            style={{
                              background: `linear-gradient(135deg, ${th.swatches[0]} 50%, ${th.swatches[1]} 50%)`,
                            }}
                          />
                          <span className="truncate">{t(th.labelKey)}</span>
                        </span>
                        <span className="ml-1 font-mono text-[10px] opacity-75">
                          {th.badge}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="th-subcard rounded-xl border border-slate-200 p-4 dark:border-slate-800 dark:bg-slate-950/40">
                <div className="mb-2.5 flex items-center gap-2 text-sm font-medium text-slate-700 dark:text-slate-200">
                  <Globe className="h-4 w-4 text-cyan-500" />
                  {t("language")}
                </div>
                <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-6">
                  {LANGUAGE_OPTIONS.map((opt) => (
                    <button
                      key={opt.code}
                      onClick={() => onUpdateConfig({ language: opt.code })}
                      className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                        config.language === opt.code
                          ? "th-btn-primary shadow-sm"
                          : "th-btn-surface bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Storage / Profiles Directory */}
          <section className="space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              {t("storageSection")}
            </h3>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/50">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {t("profilesDirLabel")}
              </div>
              <div className="mt-1 truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
                {config.profilesDir || resolvedProfilesDir}
              </div>
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <button
                  onClick={handleChooseProfilesDir}
                  className="rounded-lg bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-600 transition hover:bg-cyan-500/25 dark:text-cyan-400"
                >
                  {t("chooseFolder")}
                </button>
                <button
                  onClick={() =>
                    invoke("open_folder_in_explorer", {
                      path: config.profilesDir || resolvedProfilesDir,
                    }).catch(console.error)
                  }
                  className="flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  {t("openFolder")}
                </button>
                {config.profilesDir && (
                  <button
                    onClick={handleResetProfilesDir}
                    className="flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-500 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-400 dark:hover:bg-slate-800"
                  >
                    <RotateCcw className="h-3 w-3" />
                    {t("resetFolder")}
                  </button>
                )}
              </div>
            </div>
          </section>

          {/* Compute Backends */}
          <section className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                {t("computeBackend")}
              </h3>
              <button
                onClick={handleBenchmark}
                disabled={testing}
                className="flex items-center gap-1.5 rounded-lg bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-600 transition hover:bg-cyan-500/25 disabled:opacity-50 dark:text-cyan-400"
              >
                <Gauge className="h-3.5 w-3.5" />
                {testing ? t("testing") : t("testBackends")}
              </button>
            </div>

            {backendReport && (
              <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-950/50">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="text-slate-500 dark:text-slate-400">
                      {t("detectedGpu")}:{" "}
                    </span>
                    <span className="font-semibold text-slate-900 dark:text-white">
                      {backendReport.detectedGpus.join(", ")}
                    </span>
                  </div>
                  <div className="text-slate-500 dark:text-slate-400">
                    {t("fallbackChain")}:{" "}
                    <span className="font-mono text-cyan-600 dark:text-cyan-400">
                      {backendReport.fallbackChain
                        .map((b) => b.toUpperCase())
                        .join(" → ")}
                    </span>
                  </div>
                </div>

                {backendReport.gpus && backendReport.gpus.length > 0 && (
                  <div>
                    <label className="mb-1 block text-[11px] font-semibold text-slate-600 dark:text-slate-300">
                      {t("gpuSelector")}
                    </label>
                    <select
                      value={
                        config.gpuDeviceId === null ||
                        config.gpuDeviceId === undefined
                          ? ""
                          : String(config.gpuDeviceId)
                      }
                      onChange={(e) =>
                        onUpdateConfig(
                          {
                            gpuDeviceId:
                              e.target.value === ""
                                ? null
                                : Number(e.target.value),
                          },
                          true
                        )
                      }
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium outline-none focus:border-cyan-500 dark:border-slate-700 dark:bg-slate-900"
                    >
                      <option value="">{t("gpuAutoHighPerf")}</option>
                      {backendReport.gpus.map((g) => (
                        <option key={g.id} value={String(g.id)}>
                          GPU #{g.id}: {g.name}
                          {g.vramMb > 0 ? ` (${g.vramMb} MB)` : ""}
                          {g.isSoftware ? ` [${t("softwareAdapter")}]` : ""}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
            )}

            <div className="space-y-2">
              <button
                onClick={() => onUpdateConfig({ backend: "auto" }, true)}
                className={`flex w-full items-center justify-between rounded-xl border p-3.5 text-left transition ${
                  config.backend === "auto"
                    ? "border-cyan-500 bg-cyan-500/10"
                    : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                }`}
              >
                <div className="flex items-center gap-3">
                  <Sparkles className="h-5 w-5 text-cyan-500" />
                  <div>
                    <div className="text-sm font-semibold text-slate-900 dark:text-white">
                      {t("backendAuto")}
                    </div>
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      {backendReport
                        ? `→ ${backendReport.recommendedBackend.toUpperCase()} (${backendReport.fallbackChain.map((x) => x.toUpperCase()).join(" → ")})`
                        : "DirectML / CUDA / ROCm → CPU"}
                    </div>
                  </div>
                </div>
                <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-cyan-600 dark:text-cyan-400">
                  {t("recommended")}
                </span>
              </button>

              {backendReport?.backends.map((b) => {
                const bench = getBenchFor(b.id);
                const selected = config.backend === b.id;
                return (
                  <button
                    key={b.id}
                    disabled={!b.available}
                    onClick={() => onUpdateConfig({ backend: b.id }, true)}
                    className={`flex w-full items-center justify-between rounded-xl border p-3.5 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      selected
                        ? "border-cyan-500 bg-cyan-500/10"
                        : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      <Cpu className="h-5 w-5 text-violet-500" />
                      <div>
                        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                          {b.name}
                          {b.recommended && (
                            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-600 dark:text-emerald-400">
                              {t("recommended")}
                            </span>
                          )}
                        </div>
                        <div className="text-xs text-slate-500 dark:text-slate-400">
                          {b.deviceName} · {b.note}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      {bench?.avgMs != null && (
                        <span className="rounded-md bg-slate-200 px-2 py-0.5 font-mono text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                          ~{bench.avgMs.toFixed(1)} ms
                        </span>
                      )}
                      {b.available ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                      ) : (
                        <AlertCircle className="h-4 w-4 text-slate-400" />
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="flex justify-end border-t border-slate-200 px-6 py-3.5 dark:border-slate-800">
          <button
            onClick={onClose}
            className="th-btn-primary rounded-xl px-5 py-2 text-sm font-semibold transition hover:brightness-110"
          >
            {t("close")}
          </button>
        </div>
      </div>
    </div>
  );
};
