package usage

import (
	"strconv"
	"strings"
)

const barWidth = 10

// Bar draws how much of total is used, such as "[#####-----] 50%".
func Bar(used, total int) string {
	percent := 0
	if total > 0 {
		percent = max(0, min(100, used*100/total))
	}
	filled := percent * barWidth / 100
	empty := barWidth - filled
	return "[" + strings.Repeat("#", filled) + strings.Repeat("-", empty) + "] " + strconv.Itoa(percent) + "%"
}
