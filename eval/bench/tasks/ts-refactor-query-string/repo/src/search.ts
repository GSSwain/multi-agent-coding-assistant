export interface SearchOptions {
  limit?: number;
  sort?: string;
}

/** Address of the search results. */
export function searchUrl(text: string, options: SearchOptions = {}): string {
  const parts: string[] = [];
  if (text !== undefined) {
    parts.push(`q=${encodeURIComponent(text)}`);
  }
  if (options.limit !== undefined) {
    parts.push(`limit=${encodeURIComponent(options.limit)}`);
  }
  if (options.sort !== undefined) {
    parts.push(`sort=${encodeURIComponent(options.sort)}`);
  }
  const query = parts.length > 0 ? `?${parts.join("&")}` : "";
  return `/search${query}`;
}
