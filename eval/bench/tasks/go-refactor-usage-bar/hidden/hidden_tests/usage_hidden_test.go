package hidden_tests

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"example.com/usagebar/usage"
)

// The tests read the code, because calling a function that does not exist yet would not compile.
func parse(t *testing.T, name string) *ast.File {
	t.Helper()
	file, err := parser.ParseFile(token.NewFileSet(), "../usage/"+name, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	return file
}

func TestBarIsInItsOwnFile(t *testing.T) {
	for _, declaration := range parse(t, "bar.go").Decls {
		function, ok := declaration.(*ast.FuncDecl)
		if ok && function.Name.Name == "Bar" && function.Recv == nil {
			if function.Type.Params.NumFields() != 2 {
				t.Error("Bar must have two parameters")
			}
			return
		}
	}
	t.Error("bar.go has no function named Bar")
}

func TestEveryFileUsesBar(t *testing.T) {
	for _, name := range []string{"cpu.go", "memory.go", "disk.go"} {
		called := false
		ast.Inspect(parse(t, name), func(node ast.Node) bool {
			switch node := node.(type) {
			case *ast.CallExpr:
				if function, ok := node.Fun.(*ast.Ident); ok && function.Name == "Bar" {
					called = true
				}
			case *ast.SelectorExpr:
				if node.Sel.Name == "Repeat" {
					t.Errorf("%s still draws the bar", name)
				}
			case *ast.BinaryExpr:
				if node.Op == token.QUO {
					t.Errorf("%s still calculates the percentage", name)
				}
			}
			return true
		})
		if !called {
			t.Errorf("%s does not call Bar", name)
		}
	}
}

func checkAll(t *testing.T, used, total int, bar string) {
	t.Helper()
	got := fmt.Sprint(usage.CPU(used, total), "|", usage.Memory(used, total), "|", usage.Disk("c", used, total))
	want := fmt.Sprint("CPU ", bar, "|", "Memory ", bar, "|", "Disk c ", bar)
	if got != want {
		t.Errorf("%d of %d: got %q, want %q", used, total, got, want)
	}
}

func TestBarsAreUnchanged(t *testing.T) {
	checkAll(t, 1, 3, "[###-------] 33%")
	checkAll(t, 99, 100, "[#########-] 99%")
	checkAll(t, 9, 100, "[----------] 9%")
	checkAll(t, 10, 100, "[#---------] 10%")
}

func TestPercentStaysBetween0And100(t *testing.T) {
	checkAll(t, 5, 2, "[##########] 100%")
	checkAll(t, -5, 2, "[----------] 0%")
}

func TestWithoutATotal(t *testing.T) {
	checkAll(t, 5, 0, "[----------] 0%")
	checkAll(t, 5, -1, "[----------] 0%")
}
