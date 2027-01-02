package com.example.accounts;

/** Checks the names of users, teams and projects. */
public final class Names {
    private Names() {}

    /** Returns the name without surrounding spaces. {@code kind} starts each error message. */
    public static String check(String kind, String name) {
        String trimmed = name == null ? "" : name.trim();
        if (trimmed.isEmpty()) {
            throw new IllegalArgumentException(kind + " name is required");
        }
        if (trimmed.length() < 3 || trimmed.length() > 20) {
            throw new IllegalArgumentException(kind + " name must have 3 to 20 characters");
        }
        if (!trimmed.matches("[A-Za-z0-9-]+")) {
            throw new IllegalArgumentException(
                    kind + " name may contain only letters, digits and hyphens");
        }
        return trimmed;
    }
}
