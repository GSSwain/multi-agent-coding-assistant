import { parseArgs } from "node:util";

import { cleanTags } from "./model.ts";
import { Store } from "./store.ts";

/** Run one command and return its exit code: 0 if it worked, 2 if it was used wrongly. */
export function main(args: string[], print: (line: string) => void = console.log): number {
  try {
    const { values, positionals } = parseArgs({
      args,
      allowPositionals: true,
      options: {
        file: { type: "string", default: "notes.json" },
        tag: { type: "string", multiple: true, default: [] },
      },
    });
    const store = new Store(values.file);
    const [command, ...rest] = positionals;
    if (command === "add" && rest.length === 1) {
      const note = store.add(rest[0], values.tag);
      print(`Added ${note.id}: ${note.text}`);
    } else if (command === "list" && rest.length === 0) {
      const wanted = cleanTags(values.tag);
      for (const note of store.load()) {
        if (!wanted.every((tag) => note.tags.includes(tag))) continue;
        const tags = note.tags.length > 0 ? ` [${note.tags.join(", ")}]` : "";
        print(`${note.id}: ${note.text}${tags}`);
      }
    } else {
      throw new Error("Use: add <text>, or list");
    }
    return 0;
  } catch (error) {
    print(`Error: ${(error as Error).message}`);
    return 2;
  }
}
