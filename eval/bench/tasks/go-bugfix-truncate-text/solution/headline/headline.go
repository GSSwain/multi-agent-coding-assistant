// Package headline prepares headlines for narrow screens.
package headline

const ellipsis = "..."

// Truncate shortens text to at most limit characters. Text that was cut ends with "...",
// unless the limit is too small for it.
func Truncate(text string, limit int) string {
	characters := []rune(text)
	if len(characters) <= limit {
		return text
	}
	if limit < len(ellipsis) {
		return string(characters[:limit])
	}
	return string(characters[:limit-len(ellipsis)]) + ellipsis
}
