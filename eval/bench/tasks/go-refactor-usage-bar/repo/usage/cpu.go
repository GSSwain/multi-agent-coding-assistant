package usage

import (
	"strconv"
	"strings"
)

// CPU describes how busy the processor is.
func CPU(used, total int) string {
	percent := 0
	if total > 0 {
		percent = max(0, min(100, used*100/total))
	}
	filled := percent / 10
	bar := "[" + strings.Repeat("#", filled) + strings.Repeat("-", 10-filled) + "]"
	return "CPU " + bar + " " + strconv.Itoa(percent) + "%"
}
