export type ThemeId = "dark" | "light" | "miku" | "teto" | "aero" | "win95";

export interface AppConfig {
  language: "en" | "uk" | "ja" | "es" | "de" | "pl" | string;
  theme: ThemeId | string;
  backend: "auto" | "directml" | "cuda" | "rocm" | "openvino" | "cpu" | string;
  gpuDeviceId: number | null;
  f0Method: "rmvpe" | "fcpe" | "yin" | string;
  inputDevice: string | null;
  outputDevice: string | null;
  monitorDevice: string | null;
  monitorEnabled: boolean;
  inputGain: number;
  outputGain: number;
  monitorGain: number;
  noiseGateDb: number;
  denoiseEnabled: boolean;
  denoiseStrength: number;
  highpassEnabled: boolean;
  limiterEnabled: boolean;
  solaCrossfadeMs: number;
  passthrough: boolean;
  chunkMs: number;
  extraMs: number;
  activeProfileId: string | null;
  profilesDir: string | null;
}

export interface AudioDeviceInfo {
  name: string;
  isDefault: boolean;
}

export interface AudioDevicesList {
  inputs: AudioDeviceInfo[];
  outputs: AudioDeviceInfo[];
}

export interface AudioMetricsEvent {
  running: boolean;
  muted: boolean;
  aiActive: boolean;
  denoiseActive: boolean;
  activeBackend: string;
  f0Active: string;
  indexActive: boolean;
  inputDb: number;
  outputDb: number;
  gateOpen: boolean;
  bufMs: number;
  resMs: number;
  rtf: number;
  e2eMs: number;
  gpuOverload: boolean;
  latencyMs: number;
  inferenceMs: number;
  sampleRate: number;
  recording: boolean;
  recordingSecs: number;
  lastError: string | null;
}

export interface BaseModelsStatus {
  contentvecReady: boolean;
  contentvecPath: string;
  contentvecSizeMb: number;
  rmvpeReady: boolean;
  rmvpePath: string;
  rmvpeSizeMb: number;
  fcpeReady: boolean;
  fcpePath: string;
  fcpeSizeMb: number;
}

export interface ModelDownloadProgress {
  modelName: string;
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
}

export interface VoiceProfile {
  id: string;
  name: string;
  pitch: number;
  indexRate: number;
  sampleRate: number;
  hasModel: boolean;
  modelFilename: string | null;
  modelVersion: string | null;
  isFp16: boolean;
  hasIndex: boolean;
  indexFilename: string | null;
  avatarDataUrl: string | null;
  folderPath: string;
  createdAt: number;
}

export interface GpuDeviceInfo {
  id: number;
  name: string;
  vramMb: number;
  isSoftware: boolean;
}

export interface BackendInfo {
  id: string;
  name: string;
  available: boolean;
  recommended: boolean;
  deviceName: string;
  note: string;
}

export interface SystemBackendReport {
  detectedGpus: string[];
  gpus: GpuDeviceInfo[];
  recommendedBackend: string;
  fallbackChain: string[];
  backends: BackendInfo[];
}

export interface BackendBenchmarkResult {
  backendId: string;
  available: boolean;
  avgMs: number | null;
  recommended: boolean;
  status: string;
}

export interface ConversionProgressEvent {
  profileId: string;
  stage: string;
  progress: number;
  message: string;
}
