# Slugs

Turns titles into short names for web addresses.

```python
from slugs.slug import slugify

slugify("Hello, World!")  # hello-world
```

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `separator` | `"-"` | Text between words |
| `max_length` | `None` | Longest slug allowed, or `None` for no limit |

## Use it in a page template

Write the template as a Markdown file with its own code block:

````markdown
# {{ title }}

```sh
open https://example.com/{{ slug }}
```

Published by the docs team.
````

## Command line

```sh
python -m slugs "Hello, World!"
```

It prints:

```text
hello-world
```

## Help

Ask in the docs channel.

Run the tests with `python -m unittest discover -s tests -t .`.
