package usage

// Memory describes how full the memory is.
func Memory(used, total int) string {
	return "Memory " + Bar(used, total)
}
