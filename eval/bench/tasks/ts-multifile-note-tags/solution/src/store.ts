import { existsSync, readFileSync, writeFileSync } from "node:fs";

import { cleanTags, type Note } from "./model.ts";

/** Loads and saves notes as JSON. */
export class Store {
  readonly path: string;

  constructor(path: string) {
    this.path = path;
  }

  /** Return the notes in the order they were added. */
  load(): Note[] {
    if (!existsSync(this.path)) return [];
    // Files saved by older versions have no tags.
    const rows = JSON.parse(readFileSync(this.path, "utf8")) as Note[];
    return rows.map((row) => ({ ...row, tags: row.tags ?? [] }));
  }

  save(notes: Note[]): void {
    writeFileSync(this.path, JSON.stringify(notes, null, 2));
  }

  add(text: string, tags: string[] = []): Note {
    const notes = this.load();
    const id = Math.max(0, ...notes.map((n) => n.id)) + 1;
    const note: Note = { id, text, tags: cleanTags(tags) };
    this.save([...notes, note]);
    return note;
  }
}
