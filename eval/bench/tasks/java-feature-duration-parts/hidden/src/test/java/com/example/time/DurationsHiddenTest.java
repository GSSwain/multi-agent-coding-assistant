package com.example.time;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.time.Duration;
import org.junit.jupiter.api.Test;

class DurationsHiddenTest {
    private static void assertInvalid(String... texts) {
        for (String text : texts) {
            var error = assertThrows(
                    IllegalArgumentException.class, () -> Durations.parse(text), "'" + text + "'");
            assertEquals("Invalid duration: " + text, error.getMessage());
        }
    }

    @Test
    void readsSeveralParts() {
        assertEquals(Duration.ofMinutes(90), Durations.parse("1h30m"));
        assertEquals(Duration.ofSeconds(93_784), Durations.parse("1d2h3m4s"));
        assertEquals(Duration.ofSeconds(86_405), Durations.parse("1d5s"));
    }

    @Test
    void readsDays() {
        assertEquals(Duration.ofDays(3), Durations.parse("3d"));
    }

    @Test
    void allowsSpacesAroundParts() {
        assertEquals(Duration.ofMinutes(90), Durations.parse(" 1h 30m "));
        assertEquals(Duration.ofSeconds(3_601), Durations.parse("1h  1s"));
        assertInvalid("1 h", "1h 30 m", "1 0m");
    }

    @Test
    void allowsNumbersLargerThanTheNextUnit() {
        assertEquals(Duration.ofMinutes(150), Durations.parse("1h90m"));
        assertEquals(Duration.ZERO, Durations.parse("0s"));
    }

    @Test
    void rejectsUnitsThatAreRepeatedOrOutOfOrder() {
        assertInvalid("30m1h", "1h2h", "1s1d", "1h 30m 5h");
    }

    @Test
    void rejectsOtherText() {
        assertInvalid("", "   ", "-5m", "1.5h", "5", "h", "5M", "1h30", "1h,30m", "1h-30m", "x1h");
    }

    @Test
    void rejectsNumbersThatAreTooLarge() {
        assertInvalid(
                "99999999999999999999s", "9223372036854775807h", "9223372036854775807m1s",
                "153722867280912930m60s");
    }
}
