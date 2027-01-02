package headline_test

import (
	"testing"

	"example.com/truncatetext/headline"
)

func TestShortTextIsKept(t *testing.T) {
	if got := headline.Truncate("Hello", 5); got != "Hello" {
		t.Errorf("got %q", got)
	}
}

func TestLongTextIsCut(t *testing.T) {
	if got := headline.Truncate("Hello, World!", 8); got != "Hello..." {
		t.Errorf("got %q", got)
	}
}

func TestSmallLimitHasNoDots(t *testing.T) {
	if got := headline.Truncate("Hello", 2); got != "He" {
		t.Errorf("got %q", got)
	}
}
