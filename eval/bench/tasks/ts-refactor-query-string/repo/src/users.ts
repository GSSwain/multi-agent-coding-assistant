export interface UserFilter {
  name?: string;
  role?: string;
}

/** Address of the user list. */
export function usersUrl(filter: UserFilter = {}): string {
  const parts: string[] = [];
  if (filter.name !== undefined) {
    parts.push(`name=${encodeURIComponent(filter.name)}`);
  }
  if (filter.role !== undefined) {
    parts.push(`role=${encodeURIComponent(filter.role)}`);
  }
  const query = parts.length > 0 ? `?${parts.join("&")}` : "";
  return `/users${query}`;
}
