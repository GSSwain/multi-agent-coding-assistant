package usage

// Disk describes how full one disk is.
func Disk(name string, used, total int) string {
	return "Disk " + name + " " + Bar(used, total)
}
