export interface OrderFilter {
  status?: string;
  page?: number;
}

/** Address of a customer's orders. */
export function ordersUrl(customerId: number, filter: OrderFilter = {}): string {
  const parts: string[] = [];
  if (filter.status !== undefined) {
    parts.push(`status=${encodeURIComponent(filter.status)}`);
  }
  if (filter.page !== undefined) {
    parts.push(`page=${encodeURIComponent(filter.page)}`);
  }
  const query = parts.length > 0 ? `?${parts.join("&")}` : "";
  return `/customers/${customerId}/orders${query}`;
}
