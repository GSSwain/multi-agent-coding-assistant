// Package headline prepares headlines for narrow screens.
package headline

const ellipsis = "..."

// Truncate shortens text to at most limit characters. Text that was cut ends with "...",
// unless the limit is too small for it.
func Truncate(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	if limit < len(ellipsis) {
		return text[:limit]
	}
	return text[:limit-len(ellipsis)] + ellipsis
}
