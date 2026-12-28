export function computeBackoffMs(attempt: number, baseMs = 100, maxMs = 4000): number {
  if (attempt <= 0) {
    return 0;
  }
  const exponential = baseMs * Math.pow(2, attempt - 1);
  return Math.min(maxMs, exponential);
}
