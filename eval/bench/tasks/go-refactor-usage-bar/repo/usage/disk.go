package usage

import (
	"strconv"
	"strings"
)

// Disk describes how full one disk is.
func Disk(name string, used, total int) string {
	percent := 0
	if total > 0 {
		percent = max(0, min(100, used*100/total))
	}
	filled := percent / 10
	bar := "[" + strings.Repeat("#", filled) + strings.Repeat("-", 10-filled) + "]"
	return "Disk " + name + " " + bar + " " + strconv.Itoa(percent) + "%"
}
