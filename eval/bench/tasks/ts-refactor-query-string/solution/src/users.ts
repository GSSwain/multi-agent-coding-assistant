import { buildQuery } from "./query.ts";

export interface UserFilter {
  name?: string;
  role?: string;
}

/** Address of the user list. */
export function usersUrl(filter: UserFilter = {}): string {
  return `/users${buildQuery({ name: filter.name, role: filter.role })}`;
}
