package com.example.time;

import java.time.Duration;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Reads durations written as text. */
public final class Durations {
    private static final Pattern PARTS =
            Pattern.compile(" *(?:([0-9]+)d *)?(?:([0-9]+)h *)?(?:([0-9]+)m *)?(?:([0-9]+)s *)?");
    private static final long[] UNIT_SECONDS = {86_400, 3_600, 60, 1};

    private Durations() {}

    /**
     * Reads one or more parts, each a whole number followed by a unit: {@code d}, {@code h},
     * {@code m} or {@code s}. Units go from largest to smallest.
     */
    public static Duration parse(String text) {
        Matcher parts = PARTS.matcher(text);
        if (!parts.matches() || text.isBlank()) {
            throw new IllegalArgumentException("Invalid duration: " + text);
        }
        try {
            Duration total = Duration.ZERO;
            for (int i = 0; i < UNIT_SECONDS.length; i++) {
                String number = parts.group(i + 1);
                if (number != null) {
                    long seconds = Math.multiplyExact(Long.parseLong(number), UNIT_SECONDS[i]);
                    total = total.plusSeconds(seconds);
                }
            }
            return total;
        } catch (ArithmeticException | NumberFormatException e) {
            throw new IllegalArgumentException("Invalid duration: " + text, e);
        }
    }
}
