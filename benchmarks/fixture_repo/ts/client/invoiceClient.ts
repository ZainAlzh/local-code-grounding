import { computeBackoffMs } from "./retryPolicy";

export interface InvoiceSummary {
  invoiceId: string;
  netCents: number;
  feeCents: number;
}

export async function submitSettlement(
  endpoint: string,
  invoiceId: string,
  attempt: number,
): Promise<InvoiceSummary> {
  const delayMs = computeBackoffMs(attempt);
  if (delayMs > 0) {
    await new Promise((resolve) => setTimeout(resolve, delayMs));
  }
  const response = await fetch(`${endpoint}/settlements/${encodeURIComponent(invoiceId)}`, {
    method: "POST",
  });
  if (!response.ok) {
    throw new Error(`settlement failed with HTTP ${response.status}`);
  }
  return (await response.json()) as InvoiceSummary;
}
