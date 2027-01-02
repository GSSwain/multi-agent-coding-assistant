package com.example;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class GreetingTest {
    @Test
    void returnsTheText() {
        assertEquals("hello", Greeting.text());
    }
}
