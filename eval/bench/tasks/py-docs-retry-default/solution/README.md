# Fetcher

Calls a function again when it fails with `ConnectionError`.

```python
from fetcher.retry import retry

retry(download)
```

## Settings

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `attempts` | `5` | How many times to try in total |
| `delay` | `0.5` | Seconds to wait between tries |

By default, `retry` gives up after 5 failed attempts and raises the last error.

Run the tests with `python -m unittest discover -s tests -t .`.
