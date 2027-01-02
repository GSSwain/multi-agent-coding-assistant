// Command expenses keeps track of what you spend.
package main

import (
	"os"

	"example.com/expensecategory/expenses"
)

func main() {
	os.Exit(expenses.Run(os.Args[1:], os.Stdout))
}
