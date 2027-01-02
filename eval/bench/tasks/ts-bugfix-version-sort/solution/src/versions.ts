/** Compare and sort release versions such as `1.4.2`. */

/** Negative if `a` is older than `b`, positive if it is newer, 0 if they are equal. */
export function compareVersions(a: string, b: string): number {
  const left = a.split(".").map(Number);
  const right = b.split(".").map(Number);
  for (let i = 0; i < Math.max(left.length, right.length); i++) {
    const difference = (left[i] ?? 0) - (right[i] ?? 0);
    if (difference !== 0) return difference;
  }
  return 0;
}

/** Return the versions from oldest to newest, leaving the given list as it is. */
export function sortVersions(versions: string[]): string[] {
  return [...versions].sort(compareVersions);
}

/** Return the newest version, or undefined for an empty list. */
export function latest(versions: string[]): string | undefined {
  return sortVersions(versions).at(-1);
}
