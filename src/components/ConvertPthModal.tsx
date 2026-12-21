import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  AlertTriangle,
  Cpu,
  Loader2,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { ConversionProgressEvent, VoiceProfile } from "../types";
import { TranslationKey } from "../i18n";

interface ConvertPthModalProps {
  profile: VoiceProfile | null;
  pthPath: string | null;
  onClose: () => void;
  onSuccess: (updated: VoiceProfile) => void;
  t: (key: TranslationKey) => string;
}

export const ConvertPthModal: React.FC<ConvertPthModalProps> = ({
  profile,
  pthPath,
  onClose,
  onSuccess,
  t,
}) => {
  const [fp16, setFp16] = useState(false);
  const [converting, setConverting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stageMessage, setStageMessage] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!profile || !pthPath) return;
    setProgress(0);
    setStageMessage("");
    setError(null);
    setConverting(false);
  }, [profile?.id, pthPath]);

  useEffect(() => {
    if (!profile || !pthPath) return;
    let unlisten: (() => void) | undefined;

    listen<ConversionProgressEvent>("conversion-progress", (event) => {
      if (event.payload.profileId === profile.id) {
        setProgress(event.payload.progress);
        setStageMessage(event.payload.message);
      }
    }).then((fn) => {
      unlisten = fn;
    });

    return () => {
      if (unlisten) unlisten();
    };
  }, [profile?.id, pthPath]);

  if (!profile || !pthPath) return null;

  const fileName = pthPath.split(/[\\/]/).pop() ?? pthPath;

  const handleStart = async () => {
    setConverting(true);
    setError(null);
    setProgress(5);
    try {
      const updated = await invoke<VoiceProfile>("convert_pth_for_profile", {
        id: profile.id,
        sourcePath: pthPath,
        fp16,
      });
      onSuccess(updated);
    } catch (err) {
      setError(String(err));
      setConverting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-500 to-violet-600 text-white">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                {t("convertTitle")}
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                {profile.name}
              </p>
            </div>
          </div>
          {!converting && (
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
          )}
        </div>

        {/* Body */}
        <div className="space-y-5 p-6">
          <p className="text-xs text-slate-600 dark:text-slate-300">
            {t("convertDesc")}
          </p>

          <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-slate-950/60">
            <div className="text-[11px] font-medium text-slate-400">
              {t("sourceFile")}
            </div>
            <div className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
              {fileName}
            </div>
          </div>

          {/* Precision selector */}
          <div className="space-y-2">
            <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              {t("precision")}
            </div>
            <div className="grid grid-cols-2 gap-3">
              <button
                disabled={converting}
                onClick={() => setFp16(false)}
                className={`rounded-xl border p-3 text-left transition disabled:opacity-60 ${
                  !fp16
                    ? "border-cyan-500 bg-cyan-500/10"
                    : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
                  <Cpu className="h-4 w-4 text-cyan-500" />
                  {t("fp32Label")}
                </div>
                <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  {t("fp32Desc")}
                </div>
              </button>

              <button
                disabled={converting}
                onClick={() => setFp16(true)}
                className={`rounded-xl border p-3 text-left transition disabled:opacity-60 ${
                  fp16
                    ? "border-violet-500 bg-violet-500/10"
                    : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-slate-900 dark:text-white">
                  <Zap className="h-4 w-4 text-violet-500" />
                  {t("fp16Label")}
                </div>
                <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  {t("fp16Desc")}
                </div>
              </button>
            </div>
          </div>

          {/* Live Progress */}
          {converting && (
            <div className="space-y-2 rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-4">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-2 font-medium text-cyan-600 dark:text-cyan-400">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  {stageMessage || t("converting")}
                </span>
                <span className="font-mono font-bold text-cyan-600 dark:text-cyan-400">
                  {progress}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-violet-500 transition-[width] duration-300"
                  style={{ width: `${Math.max(5, progress)}%` }}
                />
              </div>
            </div>
          )}

          {/* Error Box */}
          {error && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-600 dark:text-rose-400">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="max-h-32 overflow-y-auto break-words font-mono text-[11px]">
                {error}
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2.5 border-t border-slate-200 px-6 py-3.5 dark:border-slate-800">
          <button
            disabled={converting}
            onClick={onClose}
            className="rounded-xl px-4 py-2 text-xs font-semibold text-slate-600 transition hover:bg-slate-100 disabled:opacity-40 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {t("cancel")}
          </button>
          <button
            disabled={converting}
            onClick={handleStart}
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 px-5 py-2 text-xs font-bold text-white shadow-md transition hover:brightness-110 disabled:opacity-50"
          >
            {converting ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {t("converting")}
              </>
            ) : (
              t("startConvert")
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
