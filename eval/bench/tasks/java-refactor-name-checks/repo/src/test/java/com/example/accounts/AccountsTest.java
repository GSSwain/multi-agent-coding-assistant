package com.example.accounts;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;

class AccountsTest {
    @Test
    void addsUsers() {
        Users users = new Users();
        users.add(" ada-1 ");
        assertEquals(List.of("ada-1"), users.all());
    }

    @Test
    void addsTeams() {
        Teams teams = new Teams();
        teams.add("red");
        assertEquals(List.of("red"), teams.all());
    }

    @Test
    void addsProjects() {
        Projects projects = new Projects();
        projects.add("apollo");
        assertEquals(List.of("apollo"), projects.all());
    }

    @Test
    void rejectsAMissingName() {
        var error = assertThrows(IllegalArgumentException.class, () -> new Users().add(null));
        assertEquals("User name is required", error.getMessage());
    }
}
