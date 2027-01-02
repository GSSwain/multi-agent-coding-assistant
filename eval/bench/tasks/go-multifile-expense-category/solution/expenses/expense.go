// Package expenses keeps track of what you spend.
package expenses

const defaultCategory = "other"

// Expense is one thing you paid for.
type Expense struct {
	ID       int    `json:"id"`
	Cents    int    `json:"cents"`
	Text     string `json:"text"`
	Category string `json:"category"`
}
