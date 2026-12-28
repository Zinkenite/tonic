import { useSyncExternalStore } from "react";
import { api } from "../../api";
import type {
  RustingStrataCalibrateRequest,
  RustingStrataCalibrationInfo,
} from "../../types";

export interface ActiveCalibrationRun {
  modelId: string;
  modelName: string;
  startedAt: number;
  lastLine: string;
  samples: number;
  minutes: number;
  cancelling: boolean;
}

export interface StrataCalibrationRunnerState {
  activeRun: ActiveCalibrationRun | null;
  errorsByModel: Record<string, string>;
  revision: number;
  lastResultByModel: Record<string, RustingStrataCalibrationInfo>;
}

let snapshot: StrataCalibrationRunnerState = {
  activeRun: null,
  errorsByModel: {},
  revision: 0,
  lastResultByModel: {},
};

const listeners = new Set<() => void>();
let progressUnlisten: (() => void) | null = null;
let listenerInitPromise: Promise<void> | null = null;

function emit(next: StrataCalibrationRunnerState) {
  snapshot = next;
  listeners.forEach((l) => l());
}

function ensureProgressListener() {
  if (progressUnlisten || listenerInitPromise) return;
  listenerInitPromise = api
    .onRustingStrataCalibrateProgress((ev) => {
      if (snapshot.activeRun && snapshot.activeRun.modelId === ev.modelId) {
        emit({
          ...snapshot,
          activeRun: {
            ...snapshot.activeRun,
            lastLine: ev.line,
          },
        });
      }
    })
    .then((unlisten) => {
      progressUnlisten = unlisten;
    })
    .catch(() => {
      listenerInitPromise = null;
    });
}

export function useStrataCalibrationRunner(): StrataCalibrationRunnerState {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => snapshot,
  );
}

export function clearCalibrationError(modelId: string) {
  if (!snapshot.errorsByModel[modelId]) return;
  const next = { ...snapshot.errorsByModel };
  delete next[modelId];
  emit({ ...snapshot, errorsByModel: next });
}

export function stopStrataCalibration() {
  if (!snapshot.activeRun) return;
  emit({
    ...snapshot,
    activeRun: {
      ...snapshot.activeRun,
      cancelling: true,
      lastLine: "Stopping calibration…",
    },
  });
  void api.advisorCancelTrial();
}

export async function startStrataCalibration(
  modelName: string,
  request: RustingStrataCalibrateRequest,
): Promise<RustingStrataCalibrationInfo | null> {
  if (snapshot.activeRun) return null;
  ensureProgressListener();

  const nextErrors = { ...snapshot.errorsByModel };
  delete nextErrors[request.modelId];

  emit({
    ...snapshot,
    errorsByModel: nextErrors,
    activeRun: {
      modelId: request.modelId,
      modelName,
      startedAt: Date.now(),
      lastLine: "Starting rustingstrata calibrate…",
      samples: request.samples ?? 24,
      minutes: request.minutes ?? 15,
      cancelling: false,
    },
  });

  try {
    const info = await api.rustingstrataCalibrate(request);
    emit({
      ...snapshot,
      activeRun: null,
      revision: snapshot.revision + 1,
      lastResultByModel: {
        ...snapshot.lastResultByModel,
        [request.modelId]: info,
      },
    });
    return info;
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : String(err || "Calibration failed");
    const isCancelled = /cancel/i.test(msg);
    emit({
      ...snapshot,
      activeRun: null,
      errorsByModel: isCancelled
        ? snapshot.errorsByModel
        : { ...snapshot.errorsByModel, [request.modelId]: msg },
    });
    return null;
  }
}
