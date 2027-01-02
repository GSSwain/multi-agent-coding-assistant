package com.example.accounts;

import java.util.ArrayList;
import java.util.List;

/** Keeps the projects. */
public final class Projects {
    private final List<String> names = new ArrayList<>();

    public void add(String name) {
        names.add(Names.check("Project", name));
    }

    public List<String> all() {
        return List.copyOf(names);
    }
}
