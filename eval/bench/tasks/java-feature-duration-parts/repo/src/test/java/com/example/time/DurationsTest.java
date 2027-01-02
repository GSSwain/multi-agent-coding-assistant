package com.example.time;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.time.Duration;
import org.junit.jupiter.api.Test;

class DurationsTest {
    @Test
    void readsSeconds() {
        assertEquals(Duration.ofSeconds(90), Durations.parse("90s"));
    }

    @Test
    void readsMinutes() {
        assertEquals(Duration.ofMinutes(15), Durations.parse("15m"));
    }

    @Test
    void readsHours() {
        assertEquals(Duration.ofHours(2), Durations.parse("2h"));
    }

    @Test
    void rejectsAnUnknownUnit() {
        var error = assertThrows(IllegalArgumentException.class, () -> Durations.parse("3w"));
        assertEquals("Invalid duration: 3w", error.getMessage());
    }
}
