package config_test

import (
	"maps"
	"strings"
	"testing"

	"example.com/configsections/config"
)

func TestReadsValues(t *testing.T) {
	got, err := config.Parse("name = Shop\nport=8080\n")
	want := map[string]string{"name": "Shop", "port": "8080"}
	if err != nil || !maps.Equal(got, want) {
		t.Errorf("got %v, %v", got, err)
	}
}

func TestSkipsCommentsAndEmptyLines(t *testing.T) {
	got, err := config.Parse("# comment\n\n  \na = 1")
	if err != nil || !maps.Equal(got, map[string]string{"a": "1"}) {
		t.Errorf("got %v, %v", got, err)
	}
}

func TestLastValueWins(t *testing.T) {
	got, err := config.Parse("a = 1\na = 2")
	if err != nil || got["a"] != "2" {
		t.Errorf("got %v, %v", got, err)
	}
}

func TestErrorsNameTheLine(t *testing.T) {
	_, err := config.Parse("a = 1\nwrong")
	if err == nil || !strings.HasPrefix(err.Error(), "line 2:") {
		t.Errorf("got %v", err)
	}
}
