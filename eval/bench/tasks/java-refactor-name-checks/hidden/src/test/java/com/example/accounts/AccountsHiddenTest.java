package com.example.accounts;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;

class AccountsHiddenTest {
    private static final Map<String, Consumer<String>> ADD =
            Map.of(
                    "User", name -> new Users().add(name),
                    "Team", name -> new Teams().add(name),
                    "Project", name -> new Projects().add(name));

    private static void assertRejected(String name, String reason) {
        ADD.forEach((kind, add) -> {
            var error = assertThrows(IllegalArgumentException.class, () -> add.accept(name));
            assertEquals(kind + " name " + reason, error.getMessage());
        });
    }

    /** Calls the new method by name, so that these tests also compile without it. */
    private static String check(String kind, String name) throws Throwable {
        Method method = Class.forName("com.example.accounts.Names")
                .getDeclaredMethod("check", String.class, String.class);
        try {
            return (String) method.invoke(null, kind, name);
        } catch (InvocationTargetException e) {
            throw e.getCause();
        }
    }

    @Test
    void missingNamesAreRejected() {
        assertRejected(null, "is required");
        assertRejected("", "is required");
        assertRejected("   ", "is required");
    }

    @Test
    void lengthIsCheckedWithoutSurroundingSpaces() {
        assertRejected(" ab ", "must have 3 to 20 characters");
        assertRejected("a".repeat(21), "must have 3 to 20 characters");
        ADD.values().forEach(add -> {
            add.accept(" abc ");
            add.accept("  " + "a".repeat(20) + "  ");
        });
    }

    @Test
    void otherCharactersAreRejected() {
        for (String name : List.of("a b c", "ab_c", "abc!", "\u00e9t\u00e9")) {
            assertRejected(name, "may contain only letters, digits and hyphens");
        }
        assertRejected("!", "must have 3 to 20 characters");
    }

    @Test
    void namesAreKeptInOrderWithoutSurroundingSpaces() {
        Teams teams = new Teams();
        teams.add(" red ");
        assertThrows(IllegalArgumentException.class, () -> teams.add("x"));
        teams.add("blue-2");
        assertEquals(List.of("red", "blue-2"), teams.all());
    }

    @Test
    void sharedMethodChecksNames() throws Throwable {
        assertEquals("abc", check("Group", " abc "));
        var error = assertThrows(IllegalArgumentException.class, () -> check("Group", null));
        assertEquals("Group name is required", error.getMessage());
    }

    @Test
    void everyClassUsesTheSharedMethod() throws IOException {
        for (String name : List.of("Users", "Teams", "Projects")) {
            Path path = Path.of("src/main/java/com/example/accounts", name + ".java");
            String code = Files.readString(path);
            assertTrue(code.contains("check("), name + " does not call check");
            for (String old : List.of("IllegalArgumentException", ".trim(", ".matches(", ".length(")) {
                assertFalse(code.contains(old), name + " still contains " + old);
            }
        }
    }
}
