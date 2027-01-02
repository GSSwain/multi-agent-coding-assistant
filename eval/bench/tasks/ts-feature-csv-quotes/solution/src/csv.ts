/** Split comma-separated text into rows of fields. Fields may be quoted. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let position = 0;

  while (position < text.length) {
    if (text[position] === '"') {
      const [value, end] = readQuoted(text, position);
      row.push(value);
      position = end;
    } else {
      const length = text.slice(position).search(/,|\r?\n|$/);
      row.push(text.slice(position, position + length));
      position += length;
    }

    if (text[position] === ",") {
      position += 1;
      if (position < text.length) continue;
      // A comma at the very end is followed by one more, empty field.
      row.push("");
    } else if (position < text.length) {
      const lineBreak = /^\r?\n/.exec(text.slice(position, position + 2));
      if (!lineBreak) throw new Error(`Unexpected text after a closing quote at ${position}`);
      position += lineBreak[0].length;
    }
    rows.push(row);
    row = [];
  }
  return rows;
}

/** Return the value of the quoted field at `start`, and the position after its closing quote. */
function readQuoted(text: string, start: number): [string, number] {
  let value = "";
  for (let i = start + 1; i < text.length; i++) {
    if (text[i] !== '"') {
      value += text[i];
    } else if (text[i + 1] === '"') {
      value += '"';
      i += 1;
    } else {
      return [value, i + 1];
    }
  }
  throw new Error(`The quoted field at ${start} is never closed`);
}
