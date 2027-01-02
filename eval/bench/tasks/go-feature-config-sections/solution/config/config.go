// Package config reads simple settings files.
package config

import (
	"fmt"
	"strings"
)

// Parse reads lines such as "port = 8080". It skips empty lines and lines that start with "#".
// After a line such as "[server]", keys are stored as "server.port".
func Parse(text string) (map[string]string, error) {
	values := map[string]string{}
	prefix := ""
	for i, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "[") {
			name, closed := strings.CutSuffix(line[1:], "]")
			name = strings.TrimSpace(name)
			if !closed || name == "" {
				return nil, fmt.Errorf("line %d: expected [section]", i+1)
			}
			prefix = name + "."
			continue
		}
		key, value, found := strings.Cut(line, "=")
		key = strings.TrimSpace(key)
		if !found || key == "" {
			return nil, fmt.Errorf("line %d: expected key = value", i+1)
		}
		values[prefix+key] = strings.TrimSpace(value)
	}
	return values, nil
}
