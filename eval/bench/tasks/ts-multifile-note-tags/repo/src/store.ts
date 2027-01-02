import { existsSync, readFileSync, writeFileSync } from "node:fs";

import type { Note } from "./model.ts";

/** Loads and saves notes as JSON. */
export class Store {
  readonly path: string;

  constructor(path: string) {
    this.path = path;
  }

  /** Return the notes in the order they were added. */
  load(): Note[] {
    if (!existsSync(this.path)) return [];
    return JSON.parse(readFileSync(this.path, "utf8")) as Note[];
  }

  save(notes: Note[]): void {
    writeFileSync(this.path, JSON.stringify(notes, null, 2));
  }

  add(text: string): Note {
    const notes = this.load();
    const id = Math.max(0, ...notes.map((n) => n.id)) + 1;
    const note: Note = { id, text };
    this.save([...notes, note]);
    return note;
  }
}
