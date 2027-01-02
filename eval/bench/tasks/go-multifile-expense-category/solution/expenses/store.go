package expenses

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
)

// Store saves expenses in a JSON file.
type Store struct {
	Path string
}

// Load returns the expenses in the order they were added.
func (s Store) Load() ([]Expense, error) {
	data, err := os.ReadFile(s.Path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var list []Expense
	if err := json.Unmarshal(data, &list); err != nil {
		return nil, err
	}
	for i := range list {
		// Files saved by older versions have no category.
		if list[i].Category == "" {
			list[i].Category = defaultCategory
		}
	}
	return list, nil
}

// Save replaces the saved expenses.
func (s Store) Save(list []Expense) error {
	data, err := json.MarshalIndent(list, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(s.Path, data, 0o600)
}

// Add saves one more expense and returns it.
func (s Store) Add(cents int, text, category string) (Expense, error) {
	list, err := s.Load()
	if err != nil {
		return Expense{}, err
	}
	id := 1
	for _, expense := range list {
		id = max(id, expense.ID+1)
	}
	expense := Expense{ID: id, Cents: cents, Text: text, Category: category}
	return expense, s.Save(append(list, expense))
}
