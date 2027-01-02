package expenses_test

import (
	"bytes"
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

func TestAddPrintsTheExpense(t *testing.T) {
	file := filepath.Join(t.TempDir(), "expenses.json")
	if code, out := run(t, file, "add", "1250", "Lunch"); code != 0 || out != "Added 1: Lunch\n" {
		t.Errorf("got %d, %q", code, out)
	}
}

func TestNumbersIncrease(t *testing.T) {
	file := filepath.Join(t.TempDir(), "expenses.json")
	run(t, file, "add", "100", "Tea")
	if code, out := run(t, file, "add", "200", "Cake"); code != 0 || out != "Added 2: Cake\n" {
		t.Errorf("got %d, %q", code, out)
	}
}

func TestListWithoutExpensesIsEmpty(t *testing.T) {
	file := filepath.Join(t.TempDir(), "expenses.json")
	if code, out := run(t, file, "list"); code != 0 || out != "" {
		t.Errorf("got %d, %q", code, out)
	}
}

func TestWrongUseGivesExitCode2(t *testing.T) {
	file := filepath.Join(t.TempDir(), "expenses.json")
	for _, args := range [][]string{{}, {"remove"}, {"add", "1"}, {"add", "0", "Tea"}, {"list", "x"}} {
		if code, _ := run(t, file, args...); code != 2 {
			t.Errorf("%q: got %d", args, code)
		}
	}
}
