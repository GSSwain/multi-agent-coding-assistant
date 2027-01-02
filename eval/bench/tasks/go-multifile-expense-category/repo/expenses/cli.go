package expenses

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strconv"
)

var errUsage = errors.New("use: add <cents> <text>, or list")

// Run runs one command and returns its exit code: 0 if it worked, 2 if it did not.
func Run(args []string, out io.Writer) int {
	if err := run(args, out); err != nil {
		fmt.Fprintln(out, "Error:", err)
		return 2
	}
	return 0
}

func run(args []string, out io.Writer) error {
	flags := flag.NewFlagSet("expenses", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	file := flags.String("file", "expenses.json", "where expenses are saved")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() == 0 {
		return errUsage
	}
	store := Store{Path: *file}
	rest := flags.Args()[1:]
	switch flags.Arg(0) {
	case "add":
		return add(store, rest, out)
	case "list":
		return list(store, rest, out)
	}
	return errUsage
}

func add(store Store, args []string, out io.Writer) error {
	if len(args) != 2 {
		return errUsage
	}
	cents, err := strconv.Atoi(args[0])
	if err != nil || cents < 1 {
		return errors.New("cents must be a whole number above 0")
	}
	expense, err := store.Add(cents, args[1])
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "Added %d: %s\n", expense.ID, expense.Text)
	return nil
}

func list(store Store, args []string, out io.Writer) error {
	if len(args) != 0 {
		return errUsage
	}
	saved, err := store.Load()
	if err != nil {
		return err
	}
	for _, expense := range saved {
		fmt.Fprintf(out, "%d: %d %s\n", expense.ID, expense.Cents, expense.Text)
	}
	return nil
}
