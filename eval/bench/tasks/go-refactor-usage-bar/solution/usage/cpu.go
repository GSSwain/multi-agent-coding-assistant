package usage

// CPU describes how busy the processor is.
func CPU(used, total int) string {
	return "CPU " + Bar(used, total)
}
