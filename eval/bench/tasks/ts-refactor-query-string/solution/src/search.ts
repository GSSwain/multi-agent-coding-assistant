import { buildQuery } from "./query.ts";

export interface SearchOptions {
  limit?: number;
  sort?: string;
}

/** Address of the search results. */
export function searchUrl(text: string, options: SearchOptions = {}): string {
  return `/search${buildQuery({ q: text, limit: options.limit, sort: options.sort })}`;
}
