import { buildQuery } from "./query.ts";

export interface OrderFilter {
  status?: string;
  page?: number;
}

/** Address of a customer's orders. */
export function ordersUrl(customerId: number, filter: OrderFilter = {}): string {
  return `/customers/${customerId}/orders${buildQuery({ status: filter.status, page: filter.page })}`;
}
