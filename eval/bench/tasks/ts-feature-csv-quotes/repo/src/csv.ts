/** Split comma-separated text into rows of fields. */
export function parseCsv(text: string): string[][] {
  if (text === "") return [];
  const lines = text.split(/\r?\n/);
  if (lines.at(-1) === "") lines.pop();
  return lines.map((line) => line.split(","));
}
