package com.example.stock;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class StockReportHiddenTest {
    /** Makes a new object for the count, as reading it from a file does. */
    private static Map<String, Integer> count(String name, String count) {
        Map<String, Integer> counts = new HashMap<>();
        counts.put(name, Integer.valueOf(count));
        return counts;
    }

    @Test
    void unchangedLargeCountIsNotListed() {
        assertEquals(List.of(), StockReport.changedItems(count("pens", "500"), count("pens", "500")));
    }

    @Test
    void unchangedCountsAroundTheLimitAreNotListed() {
        for (String n : List.of("127", "128", "-128", "-129", "2147483647", "-2147483648")) {
            assertEquals(List.of(), StockReport.changedItems(count("pens", n), count("pens", n)), n);
        }
    }

    @Test
    void changedLargeCountIsListed() {
        assertEquals(
                List.of("pens"), StockReport.changedItems(count("pens", "500"), count("pens", "501")));
    }

    @Test
    void itemInOnlyOneCountIsListedEvenIfItsCountIsZero() {
        assertEquals(List.of("pens"), StockReport.changedItems(count("pens", "0"), Map.of()));
        assertEquals(List.of("pens"), StockReport.changedItems(Map.of(), count("pens", "0")));
    }

    @Test
    void onlyChangedItemsAreListedInOrder() {
        Map<String, Integer> before = count("pens", "1000");
        before.putAll(count("ink", "1000"));
        before.putAll(count("paper", "1000"));
        Map<String, Integer> after = count("pens", "999");
        after.putAll(count("ink", "1001"));
        after.putAll(count("paper", "1000"));
        assertEquals(List.of("ink", "pens"), StockReport.changedItems(before, after));
    }
}
