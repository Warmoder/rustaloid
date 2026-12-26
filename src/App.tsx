import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  AudioWaveform,
  Circle,
  Cpu,
  Download,
  ExternalLink,
  FileAudio,
  FolderOpen,
  Gauge,
  Globe,
  Headphones,
  ImagePlus,
  Loader2,
  Mic,
  MicOff,
  Palette,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Share,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
  Zap,
} from "lucide-react";
import {
  AppConfig,
  AudioDevicesList,
  AudioMetricsEvent,
  BaseModelsStatus,
  ModelDownloadProgress,
  SystemBackendReport,
  VoiceProfile,
} from "./types";
import { getTranslator, LANGUAGE_OPTIONS } from "./i18n";
import { VuMeter } from "./components/VuMeter";
import { HelpTooltip } from "./components/HelpTooltip";
import { SettingsModal, THEME_PRESETS } from "./components/SettingsModal";
import { ConvertPthModal } from "./components/ConvertPthModal";

const CHUNK_PRESETS = [
  { units: 24, ms: 64, samples: 3072, label: "24 (64.0 ms, 3072)" },
  { units: 32, ms: 85, samples: 4096, label: "32 (85.3 ms, 4096)" },
  { units: 48, ms: 128, samples: 6144, label: "48 (128.0 ms, 6144)" },
  { units: 64, ms: 171, samples: 8192, label: "64 (170.7 ms, 8192)" },
  { units: 72, ms: 192, samples: 9216, label: "72 (192.0 ms, 9216)" },
  { units: 96, ms: 256, samples: 12288, label: "96 (256.0 ms, 12288)" },
  { units: 112, ms: 299, samples: 14336, label: "112 (298.7 ms, 14336)" },
  { units: 128, ms: 341, samples: 16384, label: "128 (341.3 ms, 16384)" },
  { units: 192, ms: 512, samples: 24576, label: "192 (512.0 ms, 24576)" },
];

const EXTRA_PRESETS = [
  { samples: 4096, ms: 85, label: "4096 (85.3 ms)" },
  { samples: 8192, ms: 171, label: "8192 (170.7 ms)" },
  { samples: 16384, ms: 341, label: "16384 (341.3 ms)" },
  { samples: 32768, ms: 683, label: "32768 (682.7 ms)" },
  { samples: 65536, ms: 1365, label: "65536 (1365.3 ms)" },
  { samples: 131072, ms: 2731, label: "131072 (2730.7 ms)" },
];

function nearestPresetMs(presets: { ms: number }[], value: number): number {
  return presets.reduce((best, p) =>
    Math.abs(p.ms - value) < Math.abs(best.ms - value) ? p : best
  ).ms;
}

function formatSecs(secs: number): string {
  const s = Math.max(0, Math.floor(secs));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

type StudioTab = "voice" | "filter" | "engine";

const DEFAULT_CONFIG: AppConfig = {
  language: "en",
  theme: "dark",
  backend: "auto",
  gpuDeviceId: null,
  f0Method: "rmvpe",
  inputDevice: null,
  outputDevice: null,
  monitorDevice: null,
  monitorEnabled: false,
  inputGain: 1.0,
  outputGain: 1.0,
  monitorGain: 0.8,
  noiseGateDb: -50,
  denoiseEnabled: true,
  denoiseStrength: 0.85,
  highpassEnabled: true,
  limiterEnabled: true,
  solaCrossfadeMs: 16,
  passthrough: true,
  chunkMs: 192,
  extraMs: 341,
  activeProfileId: null,
  profilesDir: null,
};

export function App() {
  const [config, setConfig] = useState<AppConfig>(DEFAULT_CONFIG);
  const [activeTab, setActiveTab] = useState<StudioTab>("voice");
  const [muted, setMuted] = useState(false);
  const [profileQuery, setProfileQuery] = useState("");
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [devices, setDevices] = useState<AudioDevicesList>({
    inputs: [],
    outputs: [],
  });
  const [profiles, setProfiles] = useState<VoiceProfile[]>([]);
  const [backendReport, setBackendReport] =
    useState<SystemBackendReport | null>(null);
  const [metrics, setMetrics] = useState<AudioMetricsEvent>({
    running: false,
    muted: false,
    aiActive: false,
    denoiseActive: true,
    activeBackend: "stopped",
    f0Active: "yin",
    indexActive: false,
    inputDb: -80,
    outputDb: -80,
    gateOpen: false,
    bufMs: 192,
    resMs: 0,
    rtf: 0,
    e2eMs: 0,
    gpuOverload: false,
    latencyMs: 0,
    inferenceMs: 0,
    sampleRate: 48000,
    recording: false,
    recordingSecs: 0,
    lastError: null,
  });
  const [baseModels, setBaseModels] = useState<BaseModelsStatus | null>(null);
  const [downloadingModel, setDownloadingModel] = useState<
    "cv" | "rmvpe" | "fcpe" | null
  >(null);
  const [downloadPct, setDownloadPct] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pendingPthPath, setPendingPthPath] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [editingName, setEditingName] = useState("");

  const t = useMemo(() => getTranslator(config.language), [config.language]);

  const activeProfile = useMemo(
    () => profiles.find((p) => p.id === config.activeProfileId) ?? null,
    [profiles, config.activeProfileId]
  );

  const filteredProfiles = useMemo(() => {
    const q = profileQuery.trim().toLowerCase();
    if (!q) return profiles;
    return profiles.filter((p) => p.name.toLowerCase().includes(q));
  }, [profiles, profileQuery]);

  useEffect(() => {
    const root = document.documentElement;
    const themeId = config.theme || "dark";
    root.dataset.theme = themeId;
    if (themeId === "dark" || themeId === "miku" || themeId === "teto") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [config.theme]);

  useEffect(() => {
    if (activeProfile) {
      setEditingName(activeProfile.name);
    }
  }, [activeProfile?.id, activeProfile?.name]);

  const reloadProfilesList = async () => {
    try {
      const profs = await invoke<VoiceProfile[]>("list_profiles");
      setProfiles(profs);
    } catch (err) {
      console.error(err);
    }
  };

  // Initial load
  useEffect(() => {
    let unlistenMetrics: (() => void) | undefined;
    let unlistenDownload: (() => void) | undefined;

    (async () => {
      try {
        const [cfg, devs, profs, report, running, bm] = await Promise.all([
          invoke<AppConfig>("get_config"),
          invoke<AudioDevicesList>("list_audio_devices"),
          invoke<VoiceProfile[]>("list_profiles"),
          invoke<SystemBackendReport>("get_backend_report"),
          invoke<boolean>("is_audio_running"),
          invoke<BaseModelsStatus>("check_base_models"),
        ]);
        setConfig({ ...DEFAULT_CONFIG, ...cfg });
        setDevices(devs);
        setProfiles(profs);
        setBackendReport(report);
        setBaseModels(bm);
        setMetrics((m) => ({ ...m, running }));
      } catch (err) {
        console.error("Failed to initialize Rustaloid:", err);
      }

      unlistenMetrics = await listen<AudioMetricsEvent>(
        "audio-metrics",
        (event) => {
          setMetrics(event.payload);
        }
      );

      unlistenDownload = await listen<ModelDownloadProgress>(
        "model-download-progress",
        (event) => {
          setDownloadPct(event.payload.percent);
        }
      );
    })();

    return () => {
      if (unlistenMetrics) unlistenMetrics();
      if (unlistenDownload) unlistenDownload();
    };
  }, []);

  const saveConfigTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saveProfileTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const liveRef = useRef({
    config,
    muted,
    activeProfile,
    profiles,
    running: metrics.running,
    t,
  });
  liveRef.current = {
    config,
    muted,
    activeProfile,
    profiles,
    running: metrics.running,
    t,
  };

  useEffect(() => {
    return () => {
      if (saveConfigTimerRef.current) clearTimeout(saveConfigTimerRef.current);
      if (saveProfileTimerRef.current) clearTimeout(saveProfileTimerRef.current);
    };
  }, []);

  // Native Tauri v2 Drag & Drop support (.pth, .onnx, .index, .png/.jpg/.webp)
  useEffect(() => {
    let unlistenDrop: (() => void) | undefined;
    getCurrentWebview()
      .onDragDropEvent(async (event) => {
        if (event.payload.type === "enter" || event.payload.type === "over") {
          setIsDraggingFile(true);
        } else if (event.payload.type === "leave") {
          setIsDraggingFile(false);
        } else if (event.payload.type === "drop") {
          setIsDraggingFile(false);
          const paths = event.payload.paths;
          if (!paths || paths.length === 0) return;

          const snap = liveRef.current;
          // Ensure there is an active profile (create one automatically if none exist!)
          let targetId = snap.config.activeProfileId;
          if (!targetId) {
            const created = await invoke<VoiceProfile>("create_profile", {
              name: `${snap.t("newProfileDefaultName")} #${snap.profiles.length + 1}`,
            });
            setProfiles((prev) => [...prev, created]);
            targetId = created.id;
            const nextCfg = { ...snap.config, activeProfileId: targetId };
            setConfig(nextCfg);
            await invoke("save_app_config", { newConfig: nextCfg });
          }

          for (const filePath of paths) {
            const lower = filePath.toLowerCase();
            try {
              if (lower.endsWith(".pth")) {
                setPendingPthPath(filePath);
              } else if (lower.endsWith(".onnx")) {
                const updated = await invoke<VoiceProfile>(
                  "set_profile_model",
                  { id: targetId, sourcePath: filePath }
                );
                setProfiles((prev) =>
                  prev.map((p) => (p.id === targetId ? updated : p))
                );
              } else if (lower.endsWith(".index")) {
                const updated = await invoke<VoiceProfile>(
                  "set_profile_index",
                  { id: targetId, sourcePath: filePath }
                );
                setProfiles((prev) =>
                  prev.map((p) => (p.id === targetId ? updated : p))
                );
              } else if (
                lower.endsWith(".png") ||
                lower.endsWith(".jpg") ||
                lower.endsWith(".jpeg") ||
                lower.endsWith(".webp")
              ) {
                const updated = await invoke<VoiceProfile>(
                  "set_profile_avatar",
                  { id: targetId, sourcePath: filePath }
                );
                setProfiles((prev) =>
                  prev.map((p) => (p.id === targetId ? updated : p))
                );
              }
            } catch (err) {
              showToast(String(err));
            }
          }
          if (liveRef.current.running) {
            invoke("start_audio_engine").catch(console.error);
          }
        }
      })
      .then((fn) => {
        unlistenDrop = fn;
      })
      .catch(console.error);

    return () => {
      if (unlistenDrop) unlistenDrop();
    };
  }, []);

  // Global keyboard shortcuts: Alt+P (Passthrough), Alt+M (Mic Mute) — bound once!
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.altKey && e.code === "KeyP") {
        e.preventDefault();
        const cur = liveRef.current;
        const next = { ...cur.config, passthrough: !cur.config.passthrough };
        setConfig(next);
        sendLiveAudioParams(next, cur.muted, cur.activeProfile);
        invoke("save_app_config", { newConfig: next }).catch(console.error);
      } else if (e.altKey && e.code === "KeyM") {
        e.preventDefault();
        const cur = liveRef.current;
        const nextMuted = !cur.muted;
        setMuted(nextMuted);
        sendLiveAudioParams(cur.config, nextMuted, cur.activeProfile);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const showToast = (msg: string) => {
    setStatusMessage(msg);
    setTimeout(() => {
      setStatusMessage((curr) => (curr === msg ? null : curr));
    }, 4500);
  };

  const updateConfig = async (
    patch: Partial<AppConfig>,
    restartIfRunning = false
  ) => {
    if (saveConfigTimerRef.current) {
      clearTimeout(saveConfigTimerRef.current);
      saveConfigTimerRef.current = null;
    }
    const next = { ...config, ...patch };
    setConfig(next);
    try {
      await invoke("save_app_config", { newConfig: next });
      if (restartIfRunning && metrics.running) {
        await invoke("start_audio_engine");
      }
    } catch (err) {
      console.error("Failed to save config:", err);
      showToast(String(err));
    }
  };

  const sendLiveAudioParams = (
    cfg: AppConfig,
    isMuted: boolean,
    prof: VoiceProfile | null = activeProfile
  ) => {
    invoke("update_live_audio_params", {
      params: {
        inputGain: cfg.inputGain,
        outputGain: cfg.outputGain,
        monitorGain: cfg.monitorGain,
        monitorEnabled: cfg.monitorEnabled,
        noiseGateDb: cfg.noiseGateDb,
        denoiseEnabled: cfg.denoiseEnabled ?? true,
        denoiseStrength: cfg.denoiseStrength ?? 0.85,
        highpassEnabled: cfg.highpassEnabled ?? true,
        limiterEnabled: cfg.limiterEnabled ?? true,
        solaCrossfadeMs: cfg.solaCrossfadeMs ?? 16,
        passthrough: cfg.passthrough,
        muted: isMuted,
        pitch: prof?.pitch ?? 0,
        indexRate: prof?.indexRate ?? 0.3,
      },
    }).catch(console.error);
  };

  const updateLiveAudio = (patch: Partial<AppConfig>) => {
    const next = { ...config, ...patch };
    setConfig(next);
    sendLiveAudioParams(next, muted, activeProfile);
    if (saveConfigTimerRef.current) {
      clearTimeout(saveConfigTimerRef.current);
    }
    saveConfigTimerRef.current = setTimeout(() => {
      invoke("save_app_config", { newConfig: next }).catch(console.error);
    }, 250);
  };

  const toggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    sendLiveAudioParams(config, nextMuted, activeProfile);
  };

  const handleDownloadContentVec = async () => {
    setDownloadingModel("cv");
    setDownloadPct(0);
    try {
      const bm = await invoke<BaseModelsStatus>("download_contentvec_model");
      setBaseModels(bm);
      showToast(t("contentvecDone"));
    } catch (err) {
      showToast(String(err));
    } finally {
      setDownloadingModel(null);
    }
  };

  const handleDownloadRmvpe = async () => {
    setDownloadingModel("rmvpe");
    setDownloadPct(0);
    try {
      const bm = await invoke<BaseModelsStatus>("download_rmvpe_model");
      setBaseModels(bm);
      showToast(t("rmvpeDone"));
      if (metrics.running && config.f0Method === "rmvpe") {
        await invoke("start_audio_engine");
      }
    } catch (err) {
      showToast(String(err));
    } finally {
      setDownloadingModel(null);
    }
  };

  const handleDownloadFcpe = async () => {
    setDownloadingModel("fcpe");
    setDownloadPct(0);
    try {
      const bm = await invoke<BaseModelsStatus>("download_fcpe_model");
      setBaseModels(bm);
      showToast(t("fcpeDone"));
      if (metrics.running && config.f0Method === "fcpe") {
        await invoke("start_audio_engine");
      }
    } catch (err) {
      showToast(String(err));
    } finally {
      setDownloadingModel(null);
    }
  };

  const refreshAudioDevices = async () => {
    try {
      const devs = await invoke<AudioDevicesList>("list_audio_devices");
      setDevices(devs);
    } catch (err) {
      showToast(String(err));
    }
  };

  const toggleEngine = async () => {
    try {
      if (metrics.running) {
        await invoke("stop_audio_engine");
        setMetrics((m) => ({
          ...m,
          running: false,
          inputDb: -80,
          outputDb: -80,
          recording: false,
        }));
      } else {
        await invoke("start_audio_engine");
        sendLiveAudioParams(config, muted);
        setMetrics((m) => ({ ...m, running: true }));
      }
    } catch (err) {
      showToast(String(err));
    }
  };

  const toggleRecording = async () => {
    try {
      if (metrics.recording) {
        const saved = await invoke<string | null>("stop_recording");
        if (saved) {
          showToast(`${t("recSaved")} ${saved.split(/[\\/]/).pop()}`);
        }
      } else {
        if (!metrics.running) {
          await invoke("start_audio_engine");
          sendLiveAudioParams(config, muted);
        }
        await invoke<string>("start_recording");
      }
    } catch (err) {
      showToast(String(err));
    }
  };

  const openRecordingsFolder = async () => {
    try {
      const dir = await invoke<string>("get_recordings_dir");
      await invoke("open_folder_in_explorer", { path: dir });
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleCreateProfile = async () => {
    try {
      const name = `${t("newProfileDefaultName")} #${profiles.length + 1}`;
      const created = await invoke<VoiceProfile>("create_profile", { name });
      setProfiles((prev) => [...prev, created]);
      await updateConfig({ activeProfileId: created.id }, true);
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleUpdateProfileField = (
    id: string,
    patch: { name?: string; pitch?: number; indexRate?: number }
  ) => {
    let optimisticProfile: VoiceProfile | null = null;
    setProfiles((prev) =>
      prev.map((p) => {
        if (p.id !== id) return p;
        optimisticProfile = {
          ...p,
          ...(patch.name !== undefined ? { name: patch.name } : {}),
          ...(patch.pitch !== undefined ? { pitch: patch.pitch } : {}),
          ...(patch.indexRate !== undefined
            ? { indexRate: patch.indexRate }
            : {}),
        };
        return optimisticProfile;
      })
    );

    if (
      id === config.activeProfileId &&
      optimisticProfile &&
      (patch.pitch !== undefined || patch.indexRate !== undefined)
    ) {
      sendLiveAudioParams(config, muted, optimisticProfile);
    }

    const commitUpdate = async () => {
      try {
        const updated = await invoke<VoiceProfile>("update_profile", {
          id,
          name: patch.name ?? null,
          pitch: patch.pitch ?? null,
          indexRate: patch.indexRate ?? null,
        });
        setProfiles((prev) => prev.map((p) => (p.id === id ? updated : p)));
      } catch (err) {
        showToast(String(err));
      }
    };

    if (patch.name !== undefined) {
      void commitUpdate();
    } else {
      if (saveProfileTimerRef.current) {
        clearTimeout(saveProfileTimerRef.current);
      }
      saveProfileTimerRef.current = setTimeout(() => {
        void commitUpdate();
      }, 250);
    }
  };

  const handleUploadAvatar = async (profileId: string) => {
    const selected = await openDialog({
      multiple: false,
      filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }],
    });
    if (!selected || Array.isArray(selected)) return;
    try {
      const updated = await invoke<VoiceProfile>("set_profile_avatar", {
        id: profileId,
        sourcePath: selected,
      });
      setProfiles((prev) =>
        prev.map((p) => (p.id === profileId ? updated : p))
      );
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleUploadModel = async (profileId: string) => {
    const selected = await openDialog({
      multiple: false,
      filters: [{ name: "Voice Models", extensions: ["onnx", "pth"] }],
    });
    if (!selected || Array.isArray(selected)) return;

    if (selected.toLowerCase().endsWith(".pth")) {
      setPendingPthPath(selected);
      return;
    }

    try {
      const updated = await invoke<VoiceProfile>("set_profile_model", {
        id: profileId,
        sourcePath: selected,
      });
      setProfiles((prev) =>
        prev.map((p) => (p.id === profileId ? updated : p))
      );
      if (metrics.running && config.activeProfileId === profileId) {
        await invoke("start_audio_engine");
      }
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleUploadIndex = async (profileId: string) => {
    const selected = await openDialog({
      multiple: false,
      filters: [{ name: "RVC Index", extensions: ["index"] }],
    });
    if (!selected || Array.isArray(selected)) return;
    try {
      const updated = await invoke<VoiceProfile>("set_profile_index", {
        id: profileId,
        sourcePath: selected,
      });
      setProfiles((prev) =>
        prev.map((p) => (p.id === profileId ? updated : p))
      );
      if (metrics.running && config.activeProfileId === profileId) {
        await invoke("start_audio_engine");
      }
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleExportOnnx = async (profile: VoiceProfile) => {
    const defaultName =
      profile.modelFilename && profile.modelFilename.endsWith(".onnx")
        ? profile.modelFilename
        : `${profile.name.replace(/\s+/g, "_")}.onnx`;
    const dest = await saveDialog({
      defaultPath: defaultName,
      filters: [{ name: "ONNX Model", extensions: ["onnx"] }],
    });
    if (!dest) return;
    try {
      await invoke("export_profile_onnx", {
        id: profile.id,
        destPath: dest,
      });
      showToast(t("exportDone"));
    } catch (err) {
      showToast(String(err));
    }
  };

  const handleDeleteProfile = async (profileId: string) => {
    try {
      await invoke("delete_profile", { id: profileId });
      const remaining = profiles.filter((p) => p.id !== profileId);
      setProfiles(remaining);
      if (config.activeProfileId === profileId) {
        await updateConfig(
          { activeProfileId: remaining[0]?.id ?? null },
          true
        );
      }
    } catch (err) {
      showToast(String(err));
    }
  };

  const activeBackendLabel =
    metrics.running && metrics.aiActive
      ? metrics.activeBackend.toUpperCase()
      : config.backend === "auto"
        ? `AUTO (${(backendReport?.recommendedBackend ?? "cpu").toUpperCase()})`
        : config.backend.toUpperCase();

  const rtfColorClass = !metrics.aiActive
    ? "text-slate-400"
    : metrics.rtf >= 0.98
      ? "text-rose-500"
      : metrics.rtf >= 0.7
        ? "text-amber-500"
        : "text-emerald-500";

  const rtfBarColor =
    metrics.rtf >= 0.98
      ? "bg-rose-500"
      : metrics.rtf >= 0.7
        ? "bg-amber-500"
        : "bg-emerald-500";

  const curChunk = nearestPresetMs(CHUNK_PRESETS, config.chunkMs);
  const curExtra = nearestPresetMs(EXTRA_PRESETS, config.extraMs ?? 341);
  const themeBadge =
    config.theme === "miku"
      ? "01 · MIKU"
      : config.theme === "teto"
        ? "0401 · TETO"
        : config.theme === "win95"
          ? "WIN95"
          : config.theme === "aero"
            ? "AERO"
            : null;

  return (
    <div
      className={`th-app flex h-screen flex-col bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100 ${
        isDraggingFile ? "ring-4 ring-inset ring-cyan-500" : ""
      }`}
    >
      {/* Top Header */}
      <header className="th-header flex shrink-0 items-center justify-between border-b border-slate-200 bg-white/80 px-5 py-2.5 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-900/70">
        <div className="flex items-center gap-3">
          <img
            src="/logo.png"
            alt="Rustaloid"
            className="h-9 w-9 rounded-xl object-cover shadow-lg shadow-cyan-500/20 ring-1 ring-white/10"
          />
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight">Rustaloid</h1>
              <span className="th-header-pill rounded-md bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-600 dark:text-cyan-400">
                v0.3.2
              </span>
              {themeBadge && (
                <span className="th-header-pill rounded-md bg-violet-500/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-violet-600 dark:text-violet-300">
                  {themeBadge}
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {t("appTagline")}
            </p>
          </div>
        </div>

        {/* Center Live Status Pill */}
        <div className="th-header-pill hidden items-center gap-3 rounded-full border border-slate-200 bg-slate-100/80 px-4 py-1.5 text-xs md:flex dark:border-slate-800 dark:bg-slate-950/70">
          <span className="flex items-center gap-1.5 font-semibold">
            <span
              className={`h-2 w-2 rounded-full ${
                metrics.gpuOverload
                  ? "animate-ping bg-rose-500"
                  : muted
                    ? "bg-amber-500"
                    : metrics.running
                      ? "animate-pulse bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.8)]"
                      : "bg-slate-400"
              }`}
            />
            {muted
              ? t("mutedMic")
              : metrics.running
                ? metrics.aiActive
                  ? t("aiActive")
                  : t("engineRunning")
                : t("engineStopped")}
          </span>
          <span className="text-slate-300 dark:text-slate-700">|</span>
          <span className="flex items-center gap-1 font-mono text-slate-600 dark:text-slate-300">
            <Activity className="h-3.5 w-3.5 text-cyan-500" />
            {metrics.running
              ? metrics.aiActive
                ? `RES ${metrics.resMs.toFixed(1)} / BUF ${metrics.bufMs.toFixed(0)} ms`
                : `${metrics.latencyMs.toFixed(1)} ms`
              : "— ms"}
          </span>
          <span className="text-slate-300 dark:text-slate-700">|</span>
          <span className="flex items-center gap-1 font-mono text-slate-600 dark:text-slate-300">
            <Cpu className="h-3.5 w-3.5 text-violet-500" />
            {activeBackendLabel}
          </span>
        </div>

        {/* Right Quick Actions (6-Language Selector, 6-Theme Selector, Settings) */}
        <div className="flex items-center gap-2">
          <div className="relative flex items-center">
            <Globe className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-cyan-500" />
            <select
              value={config.language}
              onChange={(e) => updateConfig({ language: e.target.value })}
              aria-label={t("language")}
              className="th-header-ctrl rounded-lg border border-slate-200 bg-transparent py-1.5 pr-2 pl-7 text-xs font-semibold text-slate-700 outline-none transition hover:bg-slate-100 dark:border-slate-800 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {LANGUAGE_OPTIONS.map((opt) => (
                <option
                  key={opt.code}
                  value={opt.code}
                  className="bg-white text-slate-900 dark:bg-slate-900 dark:text-slate-100"
                >
                  {opt.short} · {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="relative flex items-center">
            <Palette className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-violet-500" />
            <select
              value={config.theme || "dark"}
              onChange={(e) => updateConfig({ theme: e.target.value })}
              aria-label={t("theme")}
              title={t("theme")}
              className="th-header-ctrl rounded-lg border border-slate-200 bg-transparent py-1.5 pr-2 pl-7 text-xs font-semibold text-slate-700 outline-none transition hover:bg-slate-100 dark:border-slate-800 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {THEME_PRESETS.map((th) => (
                <option
                  key={th.id}
                  value={th.id}
                  className="bg-white text-slate-900 dark:bg-slate-900 dark:text-slate-100"
                >
                  {t(th.labelKey)}
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={() => setSettingsOpen(true)}
            className="th-header-ctrl th-btn-surface flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-800 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            <Settings className="h-4 w-4" />
            <span className="hidden sm:inline">{t("settings")}</span>
          </button>
        </div>
      </header>

      {/* Toast Notification */}
      {statusMessage && (
        <div className="fixed right-5 bottom-5 z-40 max-w-md rounded-xl border border-cyan-500/40 bg-slate-900/95 px-4 py-3 text-sm text-white shadow-2xl backdrop-blur-md">
          {statusMessage}
        </div>
      )}

      {/* Main Workspace */}
      <div className="grid min-h-0 flex-1 grid-cols-12 gap-4 overflow-hidden p-4">
        {/* Left Sidebar: Voice Profiles + Search */}
        <aside className="th-card col-span-4 flex min-h-0 flex-col rounded-2xl border border-slate-200 bg-white dark:border-slate-800/80 dark:bg-slate-900/60 lg:col-span-3">
          <div className="space-y-2.5 border-b border-slate-200 px-3.5 py-3 dark:border-slate-800">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">{t("profilesTitle")}</h2>
              <button
                onClick={handleCreateProfile}
                className="th-btn-primary flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:brightness-110"
              >
                <Plus className="h-3.5 w-3.5" />
                {t("newProfile")}
              </button>
            </div>

            {profiles.length > 2 && (
              <div className="relative">
                <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-slate-400" />
                <input
                  type="text"
                  value={profileQuery}
                  onChange={(e) => setProfileQuery(e.target.value)}
                  placeholder={t("searchProfiles")}
                  className="th-input w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-2.5 pl-8 text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950/70"
                />
              </div>
            )}
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {filteredProfiles.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center p-6 text-center text-xs text-slate-500 dark:text-slate-400">
                <AudioWaveform className="mb-2 h-8 w-8 opacity-30" />
                {t("noProfiles")}
              </div>
            ) : (
              filteredProfiles.map((p) => {
                const isActive = p.id === config.activeProfileId;
                return (
                  <button
                    key={p.id}
                    onClick={() => updateConfig({ activeProfileId: p.id }, true)}
                    className={`flex w-full items-center gap-3 rounded-xl border p-2.5 text-left transition ${
                      isActive
                        ? "th-profile-active border-cyan-500 bg-cyan-500/10 shadow-sm"
                        : "th-profile-idle border-transparent bg-slate-100/70 hover:bg-slate-200/70 dark:bg-slate-800/40 dark:hover:bg-slate-800/80"
                    }`}
                  >
                    {p.avatarDataUrl ? (
                      <img
                        src={p.avatarDataUrl}
                        alt={p.name}
                        className="h-11 w-11 shrink-0 rounded-xl object-cover ring-1 ring-white/10"
                      />
                    ) : (
                      <div className="th-btn-primary flex h-11 w-11 shrink-0 items-center justify-center rounded-xl text-base font-bold text-white">
                        {p.name.charAt(0).toUpperCase()}
                      </div>
                    )}

                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-semibold">
                        {p.name}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                            p.hasModel
                              ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                              : "bg-slate-200 text-slate-500 dark:bg-slate-800 dark:text-slate-400"
                          }`}
                        >
                          {p.hasModel
                            ? `${t("modelLoaded")}${p.isFp16 ? " FP16" : ""}`
                            : t("noModel")}
                        </span>
                        {p.hasIndex && (
                          <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-violet-600 dark:text-violet-400">
                            {t("indexLoaded")}
                          </span>
                        )}
                        <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                          {p.pitch > 0 ? `+${p.pitch}` : p.pitch} {t("semitones")}
                        </span>
                      </div>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="border-t border-slate-200 px-3.5 py-2 text-center text-[10px] text-slate-400 dark:border-slate-800">
            {t("dragDropHint")}
          </div>
        </aside>

        {/* Right Main Studio Panel */}
        <main className="col-span-8 flex min-h-0 flex-col gap-3.5 overflow-y-auto pr-1 lg:col-span-9">
          {/* Base Model Download Banner (shown only if ContentVec is missing) */}
          {baseModels && !baseModels.contentvecReady && (
            <section className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-amber-500/40 bg-amber-500/10 px-5 py-3.5">
              <div className="min-w-0 flex-1">
                <div className="text-sm font-bold text-amber-700 dark:text-amber-300">
                  {t("contentvecBannerTitle")}
                </div>
                <div className="mt-0.5 text-xs text-amber-700/80 dark:text-amber-200/80">
                  {t("contentvecBannerDesc")}
                </div>
                {downloadingModel === "cv" && (
                  <div className="mt-2 h-1.5 w-full max-w-md overflow-hidden rounded-full bg-amber-950/30">
                    <div
                      className="h-full rounded-full bg-amber-400 transition-[width] duration-200"
                      style={{ width: `${Math.max(3, downloadPct)}%` }}
                    />
                  </div>
                )}
              </div>
              <button
                onClick={handleDownloadContentVec}
                disabled={downloadingModel !== null}
                className="flex shrink-0 items-center gap-2 rounded-xl bg-amber-500 px-4 py-2 text-xs font-bold text-slate-950 shadow-sm transition hover:bg-amber-400 disabled:opacity-60"
              >
                {downloadingModel === "cv" ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {t("downloading")} {downloadPct.toFixed(0)}%
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" />
                    {t("downloadContentvec")}
                  </>
                )}
              </button>
            </section>
          )}

          {/* Always-Visible Hero Deck: Transport + Telemetry + VU Meters */}
          <section className="th-card rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800/80 dark:bg-slate-900/60">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-2">
                {/* Start / Stop */}
                <button
                  onClick={toggleEngine}
                  className={`flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-bold text-white shadow-lg transition ${
                    metrics.running
                      ? "bg-rose-600 shadow-rose-600/25 hover:bg-rose-500"
                      : "th-btn-primary shadow-cyan-500/25 hover:brightness-110"
                  }`}
                >
                  {metrics.running ? (
                    <>
                      <Square className="h-4 w-4 fill-current" />
                      {t("stopEngine")}
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4 fill-current" />
                      {t("startEngine")}
                    </>
                  )}
                </button>

                {/* Quick Mic Mute (Alt+M) */}
                <button
                  onClick={toggleMute}
                  className={`th-btn-surface flex items-center gap-1.5 rounded-xl border px-3.5 py-2.5 text-xs font-bold transition ${
                    muted
                      ? "border-amber-500 bg-amber-500/15 text-amber-600 dark:text-amber-400"
                      : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-200 dark:hover:bg-slate-800"
                  }`}
                >
                  {muted ? (
                    <MicOff className="h-4 w-4 text-amber-500" />
                  ) : (
                    <Mic className="h-4 w-4 text-cyan-500" />
                  )}
                  {muted ? t("mutedMic") : t("muteMic")}
                </button>

                {/* Passthrough Toggle (Alt+P) */}
                <label className="th-btn-surface flex cursor-pointer items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium dark:border-slate-800 dark:bg-slate-950/60">
                  <input
                    type="checkbox"
                    checked={config.passthrough}
                    onChange={(e) =>
                      updateLiveAudio({ passthrough: e.target.checked })
                    }
                    className="h-4 w-4 accent-cyan-500"
                  />
                  <span className="font-semibold text-slate-800 dark:text-slate-200">
                    {t("passthrough")}
                  </span>
                  <HelpTooltip text={t("helpPassthrough")} />
                </label>

                {/* WAV Recorder Controls */}
                <div className="flex items-center gap-1">
                  <button
                    onClick={toggleRecording}
                    className={`th-btn-surface flex items-center gap-1.5 rounded-xl border px-3 py-2.5 text-xs font-bold transition ${
                      metrics.recording
                        ? "border-rose-500 bg-rose-500/15 text-rose-500"
                        : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-200 dark:hover:bg-slate-800"
                    }`}
                  >
                    <Circle
                      className={`h-3 w-3 ${
                        metrics.recording
                          ? "animate-pulse fill-rose-500 text-rose-500"
                          : "fill-rose-500 text-rose-500"
                      }`}
                    />
                    {metrics.recording
                      ? `${t("recStop")} ${formatSecs(metrics.recordingSecs)}`
                      : t("recStart")}
                  </button>
                  <button
                    onClick={openRecordingsFolder}
                    title={t("openRecordings")}
                    className="th-btn-surface rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
                  >
                    <FolderOpen className="h-4 w-4" />
                  </button>
                </div>
              </div>

              {/* Active DSP Badges */}
              <div className="hidden items-center gap-1.5 xl:flex">
                {(config.denoiseEnabled ?? true) && (
                  <span className="flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-1 text-[10px] font-bold text-emerald-600 dark:text-emerald-400">
                    <ShieldCheck className="h-3 w-3" />
                    RNNoise {Math.round((config.denoiseStrength ?? 0.85) * 100)}%
                  </span>
                )}
              </div>
            </div>

            {/* BUF / RES / RTF / E2E Telemetry Cards with ? Tooltips */}
            <div className="mt-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div className="th-subcard rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>{t("metricBuf")}</span>
                  <HelpTooltip text={t("helpBuf")} />
                </div>
                <div className="mt-0.5 font-mono text-sm font-bold text-slate-800 dark:text-slate-100">
                  {metrics.running ? `${metrics.bufMs.toFixed(1)} ms` : "—"}
                </div>
              </div>

              <div className="th-subcard rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>{t("metricRes")}</span>
                  <HelpTooltip text={t("helpRes")} />
                </div>
                <div
                  className={`mt-0.5 font-mono text-sm font-bold ${rtfColorClass}`}
                >
                  {metrics.running && metrics.aiActive
                    ? `${metrics.resMs.toFixed(1)} ms`
                    : "0.0 ms"}
                </div>
              </div>

              <div className="th-subcard rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    {t("metricRtf")}
                    <HelpTooltip text={t("helpRtf")} />
                  </span>
                  {metrics.running && metrics.aiActive && (
                    <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                      {Math.round(metrics.rtf * 100)}%
                    </span>
                  )}
                </div>
                <div
                  className={`mt-0.5 font-mono text-sm font-bold ${rtfColorClass}`}
                >
                  {metrics.running && metrics.aiActive
                    ? metrics.rtf.toFixed(2)
                    : "0.00"}
                </div>
                <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                  <div
                    className={`h-full rounded-full transition-[width] duration-150 ${rtfBarColor}`}
                    style={{
                      width: `${
                        metrics.running && metrics.aiActive
                          ? Math.min(100, metrics.rtf * 100)
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>

              <div className="th-subcard rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    {t("metricE2e")}
                    <HelpTooltip text={t("helpE2e")} />
                  </span>
                  {metrics.running && metrics.aiActive && (
                    <span className="font-mono text-[10px] text-cyan-500">
                      {metrics.f0Active.toUpperCase()}
                      {metrics.indexActive ? "+IDX" : ""}
                    </span>
                  )}
                </div>
                <div className="mt-0.5 font-mono text-sm font-bold text-slate-800 dark:text-slate-100">
                  {metrics.running ? `~${metrics.e2eMs.toFixed(0)} ms` : "—"}
                </div>
              </div>
            </div>

            {metrics.gpuOverload && (
              <div className="mt-3 flex items-center gap-2 rounded-xl border border-rose-500/50 bg-rose-500/15 px-4 py-2 text-xs font-bold text-rose-600 dark:text-rose-400">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                {t("gpuOverloadWarn")}
              </div>
            )}

            {/* Live VU Meters */}
            <div className="mt-3.5 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <VuMeter
                label={t("inputMeter")}
                db={metrics.inputDb}
                gateDb={config.noiseGateDb}
                badgeText={
                  metrics.running
                    ? muted
                      ? t("mutedMic")
                      : metrics.gateOpen
                        ? t("gateOpen")
                        : t("gateClosed")
                    : undefined
                }
                badgeActive={!muted && metrics.gateOpen}
              />
              <VuMeter label={t("outputMeter")} db={metrics.outputDb} />
            </div>

            {metrics.lastError && (
              <div className="mt-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 font-mono text-xs text-rose-600 dark:text-rose-400">
                {metrics.lastError}
              </div>
            )}
          </section>

          {/* Clean 3-Tab Switcher */}
          <div className="th-card grid grid-cols-3 gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800/80 dark:bg-slate-900/60">
            <button
              onClick={() => setActiveTab("voice")}
              className={`flex items-center justify-center gap-2 rounded-xl py-2 text-xs font-bold transition ${
                activeTab === "voice"
                  ? "th-btn-primary text-white shadow-sm"
                  : "th-btn-surface text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {t("tabVoice")}
            </button>

            <button
              onClick={() => setActiveTab("filter")}
              className={`flex items-center justify-center gap-2 rounded-xl py-2 text-xs font-bold transition ${
                activeTab === "filter"
                  ? "th-btn-primary text-white shadow-sm"
                  : "th-btn-surface text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              {t("tabFilter")}
            </button>

            <button
              onClick={() => setActiveTab("engine")}
              className={`flex items-center justify-center gap-2 rounded-xl py-2 text-xs font-bold transition ${
                activeTab === "engine"
                  ? "th-btn-primary text-white shadow-sm"
                  : "th-btn-surface text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70"
              }`}
            >
              <Gauge className="h-3.5 w-3.5" />
              {t("tabEngine")}
            </button>
          </div>

          {/* TAB 1: Voice & Model */}
          {activeTab === "voice" && (
            <section className="th-card rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800/80 dark:bg-slate-900/60">
              {!activeProfile ? (
                <div className="py-8 text-center text-sm text-slate-500 dark:text-slate-400">
                  {t("selectProfileHint")}
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="flex items-center gap-4">
                      <div className="group relative">
                        {activeProfile.avatarDataUrl ? (
                          <img
                            src={activeProfile.avatarDataUrl}
                            alt={activeProfile.name}
                            className="h-16 w-16 rounded-2xl object-cover ring-2 ring-cyan-500/40"
                          />
                        ) : (
                          <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-500 to-violet-600 text-2xl font-bold text-white">
                            {activeProfile.name.charAt(0).toUpperCase()}
                          </div>
                        )}
                        <button
                          onClick={() => handleUploadAvatar(activeProfile.id)}
                          className="absolute inset-0 flex items-center justify-center rounded-2xl bg-slate-950/60 text-white opacity-0 transition group-hover:opacity-100"
                          title={t("changeAvatar")}
                        >
                          <ImagePlus className="h-5 w-5" />
                        </button>
                      </div>

                      <div>
                        <input
                          type="text"
                          value={editingName}
                          onChange={(e) => setEditingName(e.target.value)}
                          onBlur={() =>
                            handleUpdateProfileField(activeProfile.id, {
                              name: editingName,
                            })
                          }
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              handleUpdateProfileField(activeProfile.id, {
                                name: editingName,
                              });
                            }
                          }}
                          className="rounded-lg border border-transparent bg-transparent px-1.5 py-0.5 text-lg font-bold outline-none focus:border-cyan-500 focus:bg-slate-100 dark:focus:bg-slate-800"
                        />
                        <button
                          onClick={() =>
                            invoke("open_folder_in_explorer", {
                              path: activeProfile.folderPath,
                            }).catch(console.error)
                          }
                          title={t("openFolder")}
                          className="mt-1 flex items-center gap-1.5 px-1.5 text-[11px] text-slate-500 transition hover:text-cyan-500 dark:text-slate-400 dark:hover:text-cyan-400"
                        >
                          <FolderOpen className="h-3.5 w-3.5" />
                          <span className="max-w-xs truncate font-mono">
                            {activeProfile.folderPath}
                          </span>
                          <ExternalLink className="h-3 w-3 shrink-0" />
                        </button>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      {activeProfile.hasModel && (
                        <button
                          onClick={() => handleExportOnnx(activeProfile)}
                          className="flex items-center gap-1.5 rounded-lg border border-cyan-500/30 px-3 py-1.5 text-xs font-semibold text-cyan-600 transition hover:bg-cyan-500/10 dark:text-cyan-400"
                        >
                          <Share className="h-3.5 w-3.5" />
                          {t("exportOnnx")}
                        </button>
                      )}
                      <button
                        onClick={() => handleDeleteProfile(activeProfile.id)}
                        className="flex items-center gap-1.5 rounded-lg border border-rose-500/30 px-3 py-1.5 text-xs font-semibold text-rose-500 transition hover:bg-rose-500/10"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        {t("deleteProfile")}
                      </button>
                    </div>
                  </div>

                  {/* Model & Index Uploaders */}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <button
                      onClick={() => handleUploadModel(activeProfile.id)}
                      className="th-subcard flex items-center justify-between rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-left transition hover:border-cyan-500 hover:bg-cyan-500/5 dark:border-slate-700 dark:bg-slate-950/50 dark:hover:border-cyan-500"
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                          {t("uploadModel")}
                        </div>
                        <div className="mt-0.5 truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          {activeProfile.modelFilename ?? t("noModel")}
                        </div>
                      </div>
                      <Upload className="h-4 w-4 shrink-0 text-cyan-500" />
                    </button>

                    <button
                      onClick={() => handleUploadIndex(activeProfile.id)}
                      className="th-subcard flex items-center justify-between rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-left transition hover:border-violet-500 hover:bg-violet-500/5 dark:border-slate-700 dark:bg-slate-950/50 dark:hover:border-violet-500"
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                          {t("uploadIndex")}
                        </div>
                        <div className="mt-0.5 truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          {activeProfile.indexFilename ?? "—"}
                        </div>
                      </div>
                      <FileAudio className="h-4 w-4 shrink-0 text-violet-500" />
                    </button>
                  </div>

                  {/* Voice Parameters with ? Tooltips */}
                  <div className="grid grid-cols-1 gap-5 pt-1 md:grid-cols-3">
                    <div>
                      <div className="mb-1.5 flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1.5 font-medium text-slate-600 dark:text-slate-300">
                          <Sliders className="h-3.5 w-3.5 text-cyan-500" />
                          {t("pitch")}
                          <HelpTooltip text={t("helpPitch")} />
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono font-semibold text-cyan-600 dark:text-cyan-400">
                            {activeProfile.pitch > 0
                              ? `+${activeProfile.pitch}`
                              : activeProfile.pitch}{" "}
                            {t("semitones")}
                          </span>
                          {activeProfile.pitch !== 0 && (
                            <button
                              onClick={() =>
                                handleUpdateProfileField(activeProfile.id, {
                                  pitch: 0,
                                })
                              }
                              title={t("resetDefault")}
                              className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>
                      <input
                        type="range"
                        min={-24}
                        max={24}
                        step={1}
                        value={activeProfile.pitch}
                        onChange={(e) =>
                          handleUpdateProfileField(activeProfile.id, {
                            pitch: Number(e.target.value),
                          })
                        }
                        className="w-full"
                      />
                    </div>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1.5 font-medium text-slate-600 dark:text-slate-300">
                          {t("indexRate")}
                          <HelpTooltip text={t("helpIndex")} />
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono font-semibold text-violet-600 dark:text-violet-400">
                            {activeProfile.indexRate.toFixed(2)}
                          </span>
                          {Math.abs(activeProfile.indexRate - 0.5) > 0.001 && (
                            <button
                              onClick={() =>
                                handleUpdateProfileField(activeProfile.id, {
                                  indexRate: 0.5,
                                })
                              }
                              title={t("resetDefault")}
                              className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={activeProfile.indexRate}
                        onChange={(e) =>
                          handleUpdateProfileField(activeProfile.id, {
                            indexRate: Number(e.target.value),
                          })
                        }
                        className="w-full"
                      />
                    </div>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1.5 font-medium text-slate-600 dark:text-slate-300">
                          {t("f0Detector")}
                          <HelpTooltip text={t("helpF0")} />
                        </span>
                        {config.f0Method === "rmvpe" &&
                          baseModels &&
                          !baseModels.rmvpeReady && (
                            <button
                              onClick={handleDownloadRmvpe}
                              disabled={downloadingModel !== null}
                              className="flex items-center gap-1 rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] font-bold text-cyan-600 transition hover:bg-cyan-500/25 disabled:opacity-50 dark:text-cyan-400"
                            >
                              {downloadingModel === "rmvpe" ? (
                                <>
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                  {downloadPct.toFixed(0)}%
                                </>
                              ) : (
                                <>
                                  <Download className="h-3 w-3" />
                                  {t("downloadRmvpe")}
                                </>
                              )}
                            </button>
                          )}
                        {config.f0Method === "fcpe" &&
                          baseModels &&
                          !baseModels.fcpeReady && (
                            <button
                              onClick={handleDownloadFcpe}
                              disabled={downloadingModel !== null}
                              className="flex items-center gap-1 rounded bg-violet-500/15 px-2 py-0.5 text-[10px] font-bold text-violet-600 transition hover:bg-violet-500/25 disabled:opacity-50 dark:text-violet-400"
                            >
                              {downloadingModel === "fcpe" ? (
                                <>
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                  {downloadPct.toFixed(0)}%
                                </>
                              ) : (
                                <>
                                  <Download className="h-3 w-3" />
                                  {t("downloadFcpe")}
                                </>
                              )}
                            </button>
                          )}
                      </div>
                      <select
                        value={config.f0Method ?? "rmvpe"}
                        onChange={(e) =>
                          updateConfig({ f0Method: e.target.value }, true)
                        }
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950"
                      >
                        <option value="rmvpe">{t("f0Rmvpe")}</option>
                        <option value="fcpe">{t("f0Fcpe")}</option>
                        <option value="yin">{t("f0Yin")}</option>
                      </select>
                    </div>
                  </div>
                </div>
              )}
            </section>
          )}

          {/* TAB 2: Mic Noise Filter & Volume Mixer */}
          {activeTab === "filter" && (
            <section className="th-card space-y-5 rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800/80 dark:bg-slate-900/60">
              {/* Pre-AI Microphone Noise Filter */}
              <div className="space-y-4">
                <h2 className="text-sm font-semibold">{t("noiseFilterTitle")}</h2>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {/* RNNoise Card */}
                  <div className="th-subcard space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/50">
                    <div className="flex items-center justify-between">
                      <label className="flex cursor-pointer items-center gap-2 text-xs font-bold text-slate-800 dark:text-slate-100">
                        <input
                          type="checkbox"
                          checked={config.denoiseEnabled ?? true}
                          onChange={(e) =>
                            updateLiveAudio({ denoiseEnabled: e.target.checked })
                          }
                          className="h-4 w-4 accent-emerald-500"
                        />
                        {t("denoiseToggle")}
                      </label>
                      <HelpTooltip text={t("helpDenoise")} />
                    </div>

                    <div>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1 text-slate-600 dark:text-slate-300">
                          {t("denoiseStrength")}
                          <HelpTooltip text={t("helpDenoiseStr")} />
                        </span>
                        <div className="flex items-center gap-1">
                          <span className="font-mono font-semibold text-emerald-500">
                            {Math.round((config.denoiseStrength ?? 0.85) * 100)}%
                          </span>
                          {Math.abs((config.denoiseStrength ?? 0.85) - 0.85) >
                            0.001 && (
                            <button
                              onClick={() =>
                                updateLiveAudio({ denoiseStrength: 0.85 })
                              }
                              title={t("resetDefault")}
                              className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        disabled={!(config.denoiseEnabled ?? true)}
                        value={config.denoiseStrength ?? 0.85}
                        onChange={(e) =>
                          updateLiveAudio({
                            denoiseStrength: Number(e.target.value),
                          })
                        }
                        className="w-full disabled:opacity-40"
                      />
                    </div>
                  </div>

                  {/* Noise Gate + High-Pass + Soft Limiter Card */}
                  <div className="th-subcard space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/50">
                    <div>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
                          {t("noiseGate")}
                          <HelpTooltip text={t("helpGate")} />
                        </span>
                        <div className="flex items-center gap-1">
                          <span className="font-mono font-semibold text-amber-500">
                            {config.noiseGateDb} dB
                          </span>
                          {config.noiseGateDb !== -50 && (
                            <button
                              onClick={() =>
                                updateLiveAudio({ noiseGateDb: -50 })
                              }
                              title={t("resetDefault")}
                              className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>
                      <input
                        type="range"
                        min={-80}
                        max={-10}
                        step={1}
                        value={config.noiseGateDb}
                        onChange={(e) =>
                          updateLiveAudio({
                            noiseGateDb: Number(e.target.value),
                          })
                        }
                        className="w-full"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-4 pt-1">
                      <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-200">
                        <input
                          type="checkbox"
                          checked={config.highpassEnabled ?? true}
                          onChange={(e) =>
                            updateLiveAudio({
                              highpassEnabled: e.target.checked,
                            })
                          }
                          className="h-3.5 w-3.5 accent-cyan-500"
                        />
                        {t("highpassFilter")}
                        <HelpTooltip text={t("helpHighpass")} />
                      </label>

                      <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-200">
                        <input
                          type="checkbox"
                          checked={config.limiterEnabled ?? true}
                          onChange={(e) =>
                            updateLiveAudio({
                              limiterEnabled: e.target.checked,
                            })
                          }
                          className="h-3.5 w-3.5 accent-violet-500"
                        />
                        {t("limiterToggle")}
                        <HelpTooltip text={t("helpLimiter")} />
                      </label>
                    </div>
                  </div>
                </div>
              </div>

              {/* Volume & Monitoring Mixer */}
              <div className="space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800">
                <h3 className="text-sm font-semibold">{t("mixerLevelsTitle")}</h3>
                <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="text-slate-600 dark:text-slate-300">
                        {t("inputGain")}
                      </span>
                      <div className="flex items-center gap-1">
                        <span className="font-mono text-slate-500">
                          {Math.round(config.inputGain * 100)}%
                        </span>
                        {Math.abs(config.inputGain - 1.0) > 0.001 && (
                          <button
                            onClick={() => updateLiveAudio({ inputGain: 1.0 })}
                            title={t("resetDefault")}
                            className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                          >
                            <RotateCcw className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2.5}
                      step={0.05}
                      value={config.inputGain}
                      onChange={(e) =>
                        updateLiveAudio({ inputGain: Number(e.target.value) })
                      }
                      className="w-full"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="text-slate-600 dark:text-slate-300">
                        {t("outputGain")}
                      </span>
                      <div className="flex items-center gap-1">
                        <span className="font-mono text-slate-500">
                          {Math.round(config.outputGain * 100)}%
                        </span>
                        {Math.abs(config.outputGain - 1.0) > 0.001 && (
                          <button
                            onClick={() => updateLiveAudio({ outputGain: 1.0 })}
                            title={t("resetDefault")}
                            className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                          >
                            <RotateCcw className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2.5}
                      step={0.05}
                      value={config.outputGain}
                      onChange={(e) =>
                        updateLiveAudio({ outputGain: Number(e.target.value) })
                      }
                      className="w-full"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label className="flex cursor-pointer items-center gap-1.5 text-slate-600 dark:text-slate-300">
                        <input
                          type="checkbox"
                          checked={config.monitorEnabled}
                          onChange={(e) =>
                            updateLiveAudio({
                              monitorEnabled: e.target.checked,
                            })
                          }
                          className="h-3.5 w-3.5 accent-emerald-500"
                        />
                        {t("monitorToggle")}
                        <HelpTooltip text={t("helpMonitor")} />
                      </label>
                      <div className="flex items-center gap-1">
                        <span className="font-mono text-slate-500">
                          {Math.round(config.monitorGain * 100)}%
                        </span>
                        {Math.abs(config.monitorGain - 0.8) > 0.001 && (
                          <button
                            onClick={() => updateLiveAudio({ monitorGain: 0.8 })}
                            title={t("resetDefault")}
                            className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                          >
                            <RotateCcw className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2}
                      step={0.05}
                      value={config.monitorGain}
                      onChange={(e) =>
                        updateLiveAudio({ monitorGain: Number(e.target.value) })
                      }
                      className="w-full"
                    />
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* TAB 3: Audio Devices & Engine Latency/Quality Tuning */}
          {activeTab === "engine" && (
            <section className="th-card space-y-5 rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800/80 dark:bg-slate-900/60">
              {/* Audio Devices */}
              <div>
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold">{t("audioRouting")}</h2>
                  <button
                    onClick={refreshAudioDevices}
                    className="th-btn-surface flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    {t("refreshDevices")}
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                  <div>
                    <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300">
                      <Mic className="h-3.5 w-3.5 text-cyan-500" />
                      {t("inputDevice")}
                    </label>
                    <select
                      value={config.inputDevice ?? ""}
                      onChange={(e) =>
                        updateConfig(
                          { inputDevice: e.target.value || null },
                          true
                        )
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950"
                    >
                      <option value="">{t("systemDefault")}</option>
                      {devices.inputs.map((d) => (
                        <option key={d.name} value={d.name}>
                          {d.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300">
                      <Volume2 className="h-3.5 w-3.5 text-violet-500" />
                      {t("outputDevice")}
                    </label>
                    <select
                      value={config.outputDevice ?? ""}
                      onChange={(e) =>
                        updateConfig(
                          { outputDevice: e.target.value || null },
                          true
                        )
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950"
                    >
                      <option value="">{t("systemDefault")}</option>
                      {devices.outputs.map((d) => (
                        <option key={d.name} value={d.name}>
                          {d.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300">
                      <Headphones className="h-3.5 w-3.5 text-emerald-500" />
                      {t("monitorDevice")}
                    </label>
                    <select
                      value={config.monitorDevice ?? ""}
                      onChange={(e) =>
                        updateConfig(
                          { monitorDevice: e.target.value || null },
                          true
                        )
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950"
                    >
                      <option value="">{t("disabled")}</option>
                      {devices.outputs.map((d) => (
                        <option key={d.name} value={d.name}>
                          {d.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              {/* 1-Click Presets + Manual CHUNK / EXTRA / SOLA */}
              <div className="space-y-4 border-t border-slate-200 pt-4 dark:border-slate-800">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold">
                    {t("engineTuningTitle")}
                  </h3>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      onClick={() =>
                        updateConfig(
                          { chunkMs: 128, extraMs: 171, solaCrossfadeMs: 12 },
                          true
                        )
                      }
                      className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                        curChunk === 128 && curExtra === 171
                          ? "border-cyan-500 bg-cyan-500/15 text-cyan-600 dark:text-cyan-400"
                          : "border-slate-200 text-slate-600 hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800"
                      }`}
                    >
                      <Zap className="h-3 w-3" />
                      {t("presetFast")}
                    </button>
                    <button
                      onClick={() =>
                        updateConfig(
                          { chunkMs: 192, extraMs: 341, solaCrossfadeMs: 16 },
                          true
                        )
                      }
                      className={`rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                        curChunk === 192 && curExtra === 341
                          ? "border-cyan-500 bg-cyan-500/15 text-cyan-600 dark:text-cyan-400"
                          : "border-slate-200 text-slate-600 hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800"
                      }`}
                    >
                      {t("presetBalanced")}
                    </button>
                    <button
                      onClick={() =>
                        updateConfig(
                          { chunkMs: 341, extraMs: 683, solaCrossfadeMs: 24 },
                          true
                        )
                      }
                      className={`rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                        curChunk === 341 && curExtra === 683
                          ? "border-violet-500 bg-violet-500/15 text-violet-600 dark:text-violet-400"
                          : "border-slate-200 text-slate-600 hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800"
                      }`}
                    >
                      {t("presetQuality")}
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                        {t("chunkSize")}
                        <HelpTooltip text={t("helpChunk")} />
                      </span>
                      {curChunk !== 192 && (
                        <button
                          onClick={() => updateConfig({ chunkMs: 192 }, true)}
                          title={t("resetDefault")}
                          className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                        >
                          <RotateCcw className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                    <select
                      value={curChunk}
                      onChange={(e) =>
                        updateConfig({ chunkMs: Number(e.target.value) }, true)
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs outline-none focus:border-cyan-500 dark:border-slate-800 dark:bg-slate-950"
                    >
                      {CHUNK_PRESETS.map((p) => (
                        <option key={p.units} value={p.ms}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                        {t("extraContext")}
                        <HelpTooltip text={t("helpExtra")} />
                      </span>
                      {curExtra !== 341 && (
                        <button
                          onClick={() => updateConfig({ extraMs: 341 }, true)}
                          title={t("resetDefault")}
                          className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                        >
                          <RotateCcw className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                    <select
                      value={curExtra}
                      onChange={(e) =>
                        updateConfig({ extraMs: Number(e.target.value) }, true)
                      }
                      className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs outline-none focus:border-violet-500 dark:border-slate-800 dark:bg-slate-950"
                    >
                      {EXTRA_PRESETS.map((p) => (
                        <option key={p.samples} value={p.ms}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                        {t("solaCrossfade")}
                        <HelpTooltip text={t("helpSola")} />
                      </span>
                      <div className="flex items-center gap-1">
                        <span className="font-mono text-cyan-500">
                          {config.solaCrossfadeMs ?? 16} ms
                        </span>
                        {(config.solaCrossfadeMs ?? 16) !== 16 && (
                          <button
                            onClick={() =>
                              updateLiveAudio({ solaCrossfadeMs: 16 })
                            }
                            title={t("resetDefault")}
                            className="rounded p-0.5 text-slate-400 transition hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                          >
                            <RotateCcw className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="range"
                      min={8}
                      max={40}
                      step={2}
                      value={config.solaCrossfadeMs ?? 16}
                      onChange={(e) =>
                        updateLiveAudio({
                          solaCrossfadeMs: Number(e.target.value),
                        })
                      }
                      className="w-full"
                    />
                  </div>
                </div>
              </div>
            </section>
          )}
        </main>
      </div>

      {/* Settings Modal */}
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        config={config}
        onUpdateConfig={updateConfig}
        onProfilesDirChanged={reloadProfilesList}
        backendReport={backendReport}
        t={t}
      />

      {/* 1-Click .pth -> .onnx Converter Modal */}
      <ConvertPthModal
        profile={activeProfile}
        pthPath={pendingPthPath}
        onClose={() => setPendingPthPath(null)}
        onSuccess={(updated) => {
          setProfiles((prev) =>
            prev.map((p) => (p.id === updated.id ? updated : p))
          );
          setPendingPthPath(null);
          showToast(t("convertDone"));
          if (metrics.running && config.activeProfileId === updated.id) {
            invoke("start_audio_engine").catch(console.error);
          }
        }}
        t={t}
      />
    </div>
  );
}

export default App;
