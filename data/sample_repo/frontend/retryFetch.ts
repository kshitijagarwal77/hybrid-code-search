/**
 * Resilient browser fetch wrapper with AbortSignal timeout and idempotent retry.
 */
export async function fetchWithTimeoutRetry(
  url: string,
  options: RequestInit = {},
  timeoutMs: number = 4000,
  retries: number = 2
): Promise<Response> {
  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      if (response.ok || (response.status < 500 && response.status !== 429)) {
        return response;
      }
      if (attempt === retries) return response;
    } catch (err) {
      if (attempt === retries) throw err;
    } finally {
      clearTimeout(timer);
    }
    await new Promise((r) => setTimeout(r, 150 * Math.pow(2, attempt)));
  }
  throw new Error("Exhausted retry budget");
}
