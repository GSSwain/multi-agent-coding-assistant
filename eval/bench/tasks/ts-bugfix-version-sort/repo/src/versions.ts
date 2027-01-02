/** Compare and sort release versions such as `1.4.2`. */

/** Negative if `a` is older than `b`, positive if it is newer, 0 if they are equal. */
export function compareVersions(a: string, b: string): number {
  if (a === b) return 0;
  return a < b ? -1 : 1;
}

/** Return the versions from oldest to newest, leaving the given list as it is. */
export function sortVersions(versions: string[]): string[] {
  return [...versions].sort(compareVersions);
}

/** Return the newest version, or undefined for an empty list. */
export function latest(versions: string[]): string | undefined {
  return sortVersions(versions).at(-1);
}
