package com.example.time;

import java.time.Duration;

/** Reads durations written as text. */
public final class Durations {
    private Durations() {}

    /** Reads a whole number followed by a unit: {@code h}, {@code m} or {@code s}. */
    public static Duration parse(String text) {
        if (!text.matches("[0-9]+[hms]")) {
            throw new IllegalArgumentException("Invalid duration: " + text);
        }
        long number = Long.parseLong(text.substring(0, text.length() - 1));
        return switch (text.charAt(text.length() - 1)) {
            case 'h' -> Duration.ofHours(number);
            case 'm' -> Duration.ofMinutes(number);
            default -> Duration.ofSeconds(number);
        };
    }
}
