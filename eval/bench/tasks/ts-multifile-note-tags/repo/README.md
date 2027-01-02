# Notes

A list of notes stored in a JSON file.

```sh
node src/main.ts --file notes.json add "Buy milk"
node src/main.ts --file notes.json list
```

Run the tests with `npm test`. Node.js 22.18 or later runs the TypeScript files directly, so there is no build step.
