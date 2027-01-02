package usage_test

import (
	"testing"

	"example.com/usagebar/usage"
)

func check(t *testing.T, got, want string) {
	t.Helper()
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestCPU(t *testing.T) {
	check(t, usage.CPU(1, 2), "CPU [#####-----] 50%")
}

func TestMemory(t *testing.T) {
	check(t, usage.Memory(8, 8), "Memory [##########] 100%")
}

func TestDisk(t *testing.T) {
	check(t, usage.Disk("/home", 0, 100), "Disk /home [----------] 0%")
}

func TestPercentIsRoundedDown(t *testing.T) {
	check(t, usage.CPU(199, 1000), "CPU [#---------] 19%")
}
