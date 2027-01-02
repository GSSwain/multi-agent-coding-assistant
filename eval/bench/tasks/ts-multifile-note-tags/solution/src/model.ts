/** A single note. */
export interface Note {
  id: number;
  text: string;
  tags: string[];
}

/** Trim tags, change them to lower case and drop repeated ones. */
export function cleanTags(tags: string[]): string[] {
  const cleaned = tags.map((tag) => tag.trim().toLowerCase());
  if (cleaned.includes("")) throw new Error("A tag cannot be empty");
  return [...new Set(cleaned)];
}
