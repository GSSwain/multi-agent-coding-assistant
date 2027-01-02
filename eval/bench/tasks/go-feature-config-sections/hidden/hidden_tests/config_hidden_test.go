package hidden_tests

import (
	"maps"
	"strings"
	"testing"

	"example.com/configsections/config"
)

func check(t *testing.T, text string, want map[string]string) {
	t.Helper()
	got, err := config.Parse(text)
	if err != nil || !maps.Equal(got, want) {
		t.Errorf("Parse(%q) = %v, %v, want %v", text, got, err, want)
	}
}

func TestKeysGetTheSectionName(t *testing.T) {
	check(t, "[server]\nport = 80\n\n# comment\nhost = a\n[client]\nport = 90\n", map[string]string{
		"server.port": "80", "server.host": "a", "client.port": "90",
	})
}

func TestKeysBeforeTheFirstSectionHaveNoPrefix(t *testing.T) {
	check(t, "port = 1\n[server]\nport = 2", map[string]string{"port": "1", "server.port": "2"})
}

func TestSpacesAroundTheNameAreRemoved(t *testing.T) {
	check(t, "  [ server ]  \r\nport = 1", map[string]string{"server.port": "1"})
}

func TestRepeatedSectionsAreCombined(t *testing.T) {
	check(t, "[a]\nx = 1\ny = 1\n[b]\nx = 2\n[a]\ny = 3\nz = 4", map[string]string{
		"a.x": "1", "a.y": "3", "a.z": "4", "b.x": "2",
	})
}

func TestWrongSectionLinesAreErrors(t *testing.T) {
	check(t, "[a]\nx = 1", map[string]string{"a.x": "1"})
	for _, line := range []string{"[]", "[  ]", "[server", "[server] x", "[a] = b"} {
		got, err := config.Parse("# first\nx = 1\n" + line + "\ny = 2")
		if err == nil || !strings.HasPrefix(err.Error(), "line 3:") || got != nil {
			t.Errorf("line %q: got %v, %v", line, got, err)
		}
	}
}

func TestValuesCanContainBrackets(t *testing.T) {
	check(t, "[a]\nhosts = [b, c]\nempty =", map[string]string{"a.hosts": "[b, c]", "a.empty": ""})
}
