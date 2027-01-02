import { parseArgs } from "node:util";

import { Store } from "./store.ts";

/** Run one command and return its exit code: 0 if it worked, 2 if it was used wrongly. */
export function main(args: string[], print: (line: string) => void = console.log): number {
  try {
    const { values, positionals } = parseArgs({
      args,
      allowPositionals: true,
      options: {
        file: { type: "string", default: "notes.json" },
      },
    });
    const store = new Store(values.file);
    const [command, ...rest] = positionals;
    if (command === "add" && rest.length === 1) {
      const note = store.add(rest[0]);
      print(`Added ${note.id}: ${note.text}`);
    } else if (command === "list" && rest.length === 0) {
      for (const note of store.load()) print(`${note.id}: ${note.text}`);
    } else {
      throw new Error("Use: add <text>, or list");
    }
    return 0;
  } catch (error) {
    print(`Error: ${(error as Error).message}`);
    return 2;
  }
}
