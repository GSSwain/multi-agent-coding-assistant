package hidden_tests

import (
	"testing"

	"example.com/truncatetext/headline"
)

func check(t *testing.T, text string, limit int, want string) {
	t.Helper()
	if got := headline.Truncate(text, limit); got != want {
		t.Errorf("Truncate(%q, %d) = %q, want %q", text, limit, got, want)
	}
}

func TestTextThatFitsIsKept(t *testing.T) {
	check(t, "ééé", 3, "ééé")
	check(t, "naïve", 5, "naïve")
	check(t, "日本語", 10, "日本語")
}

func TestCutsBetweenCharacters(t *testing.T) {
	check(t, "éééééé", 5, "éé...")
	check(t, "日本語の見出し", 6, "日本語...")
	check(t, "a😀b😀c", 4, "a...")
}

func TestSmallLimits(t *testing.T) {
	check(t, "éééé", 2, "éé")
	check(t, "éééé", 1, "é")
	check(t, "éééé", 0, "")
}

func TestLimitOfThreeIsOnlyDots(t *testing.T) {
	check(t, "éééé", 3, "...")
}

func TestPlainTextIsUnchanged(t *testing.T) {
	check(t, "Hello, World!", 8, "Hello...")
	check(t, "Hello, World!", 13, "Hello, World!")
	check(t, "", 0, "")
}
