package com.example.accounts;

import java.util.ArrayList;
import java.util.List;

/** Keeps the teams. */
public final class Teams {
    private final List<String> names = new ArrayList<>();

    public void add(String name) {
        names.add(Names.check("Team", name));
    }

    public List<String> all() {
        return List.copyOf(names);
    }
}
