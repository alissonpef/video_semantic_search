import type { TimeRange } from "./api";

export type Notify = (message: string, success?: boolean) => void;

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.floor(Number(seconds) || 0));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const remainder = String(whole % 60).padStart(2, "0");
  return hours
    ? `${hours}:${String(minutes).padStart(2, "0")}:${remainder}`
    : `${minutes}:${remainder}`;
}

export function formatBytes(bytes: number, decimalSeparator = ","): string {
  const units = ["B", "KB", "MB", "GB"];
  let unit = 0;
  while (bytes >= 1024 && unit < units.length - 1) {
    bytes /= 1024;
    unit++;
  }
  return `${bytes.toFixed(unit === 0 ? 0 : 1).replace(".", decimalSeparator)} ${units[unit]}`;
}

export function percent(fraction: number): number {
  return Math.max(0, Math.min(100, fraction * 100));
}

export function includesTime(
  range: TimeRange,
  time: number,
  includeEnd = false,
): boolean {
  return (
    time >= range.t_start &&
    (time < range.t_end || (includeEnd && time === range.t_end))
  );
}
