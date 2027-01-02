package com.example.accounts;

import java.util.ArrayList;
import java.util.List;

/** Keeps the users. */
public final class Users {
    private final List<String> names = new ArrayList<>();

    public void add(String name) {
        names.add(Names.check("User", name));
    }

    public List<String> all() {
        return List.copyOf(names);
    }
}
