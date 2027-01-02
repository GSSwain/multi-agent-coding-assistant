package com.example.stock;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeSet;

/** Compares two stock counts. */
public final class StockReport {
    private StockReport() {}

    /**
     * Returns the names of the items whose count differs between the two counts, in alphabetical
     * order. An item that is in only one of them has changed.
     */
    public static List<String> changedItems(Map<String, Integer> before, Map<String, Integer> after) {
        TreeSet<String> names = new TreeSet<>(before.keySet());
        names.addAll(after.keySet());
        List<String> changed = new ArrayList<>();
        for (String name : names) {
            if (!Objects.equals(before.get(name), after.get(name))) {
                changed.add(name);
            }
        }
        return changed;
    }
}
