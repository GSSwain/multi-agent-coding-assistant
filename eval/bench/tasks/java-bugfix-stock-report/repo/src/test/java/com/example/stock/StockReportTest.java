package com.example.stock;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class StockReportTest {
    @Test
    void listsChangedCountsInAlphabeticalOrder() {
        Map<String, Integer> before = Map.of("pens", 5, "ink", 2, "paper", 9);
        Map<String, Integer> after = Map.of("pens", 4, "ink", 3, "paper", 9);
        assertEquals(List.of("ink", "pens"), StockReport.changedItems(before, after));
    }

    @Test
    void listsItemsThatAreInOnlyOneCount() {
        List<String> changed = StockReport.changedItems(Map.of("pens", 5), Map.of("ink", 2));
        assertEquals(List.of("ink", "pens"), changed);
    }

    @Test
    void emptyCountsHaveNoChanges() {
        assertEquals(List.of(), StockReport.changedItems(Map.of(), Map.of()));
    }
}
