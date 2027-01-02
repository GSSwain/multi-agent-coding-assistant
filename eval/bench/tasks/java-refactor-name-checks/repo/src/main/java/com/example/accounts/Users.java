package com.example.accounts;

import java.util.ArrayList;
import java.util.List;

/** Keeps the users. */
public final class Users {
    private final List<String> names = new ArrayList<>();

    public void add(String name) {
        String trimmed = name == null ? "" : name.trim();
        if (trimmed.isEmpty()) {
            throw new IllegalArgumentException("User name is required");
        }
        if (trimmed.length() < 3 || trimmed.length() > 20) {
            throw new IllegalArgumentException("User name must have 3 to 20 characters");
        }
        if (!trimmed.matches("[A-Za-z0-9-]+")) {
            throw new IllegalArgumentException(
                    "User name may contain only letters, digits and hyphens");
        }
        names.add(trimmed);
    }

    public List<String> all() {
        return List.copyOf(names);
    }
}
