// Package config reads simple settings files.
package config

import (
	"fmt"
	"strings"
)

// Parse reads lines such as "port = 8080". It skips empty lines and lines that start with "#".
func Parse(text string) (map[string]string, error) {
	values := map[string]string{}
	for i, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, value, found := strings.Cut(line, "=")
		key = strings.TrimSpace(key)
		if !found || key == "" {
			return nil, fmt.Errorf("line %d: expected key = value", i+1)
		}
		values[key] = strings.TrimSpace(value)
	}
	return values, nil
}
