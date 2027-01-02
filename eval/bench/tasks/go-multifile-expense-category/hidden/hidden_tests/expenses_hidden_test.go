package hidden_tests

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"example.com/expensecategory/expenses"
)

func run(t *testing.T, file string, args ...string) (int, string) {
	t.Helper()
	var out bytes.Buffer
	code := expenses.Run(append([]string{"-file", file}, args...), &out)
	return code, out.String()
}

func check(t *testing.T, file, want string, args ...string) {
	t.Helper()
	if code, out := run(t, file, args...); code != 0 || out != want {
		t.Errorf("%q: got %d, %q, want %q", args, code, out, want)
	}
}

func newFile(t *testing.T) string {
	t.Helper()
	return filepath.Join(t.TempDir(), "expenses.json")
}

func TestCategoryIsSavedAndListed(t *testing.T) {
	file := newFile(t)
	check(t, file, "Added 1: Lunch\n", "add", "-category", "food", "1250", "Lunch")
	check(t, file, "1: 1250 Lunch [food]\n", "list")
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var rows []map[string]any
	if err := json.Unmarshal(data, &rows); err != nil || len(rows) != 1 || rows[0]["category"] != "food" {
		t.Errorf("got %s, %v", data, err)
	}
}

func TestDefaultCategoryIsOther(t *testing.T) {
	file := newFile(t)
	check(t, file, "Added 1: Pen\n", "add", "300", "Pen")
	check(t, file, "1: 300 Pen [other]\n", "list")
}

func TestCategoryIsCleaned(t *testing.T) {
	file := newFile(t)
	check(t, file, "Added 1: Lunch\n", "add", "-category", " Food ", "1250", "Lunch")
	check(t, file, "1: 1250 Lunch [food]\n", "list")
}

func TestEmptyCategoryIsRejectedAndNotSaved(t *testing.T) {
	file := newFile(t)
	check(t, file, "Added 1: Lunch\n", "add", "-category", "food", "1250", "Lunch")
	for _, category := range []string{"", "  "} {
		if code, _ := run(t, file, "add", "-category", category, "100", "Tea"); code != 2 {
			t.Errorf("%q: got %d", category, code)
		}
	}
	check(t, file, "1: 1250 Lunch [food]\n", "list")
}

func TestOldFilesStillLoad(t *testing.T) {
	file := newFile(t)
	if err := os.WriteFile(file, []byte(`[{"id": 4, "cents": 500, "text": "Old"}]`), 0o600); err != nil {
		t.Fatal(err)
	}
	check(t, file, "4: 500 Old [other]\n", "list")
	check(t, file, "Added 5: New\n", "add", "100", "New")
	check(t, file, "other: 600\n", "summary")
}

func TestSummaryIsSortedByTotalThenName(t *testing.T) {
	file := newFile(t)
	for _, row := range [][]string{{"travel", "300"}, {"food", "200"}, {"books", "500"}, {"food", "300"}} {
		run(t, file, "add", "-category", row[0], row[1], "x")
	}
	check(t, file, "books: 500\nfood: 500\ntravel: 300\n", "summary")
}

func TestSummaryEdgeCases(t *testing.T) {
	file := newFile(t)
	check(t, file, "", "summary")
	if code, _ := run(t, file, "summary", "food"); code != 2 {
		t.Errorf("got %d", code)
	}
}
