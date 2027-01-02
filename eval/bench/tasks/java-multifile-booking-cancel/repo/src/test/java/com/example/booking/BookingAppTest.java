package com.example.booking;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BookingAppTest {
    @TempDir Path folder;

    private String output;

    private int run(String... args) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        int code = new BookingApp(folder.resolve("bookings.txt")).run(new PrintStream(bytes), args);
        output = bytes.toString().replace("\r\n", "\n");
        return code;
    }

    @Test
    void booksAndListsRooms() throws IOException {
        assertEquals(0, run("book", "blue", "9", "11"));
        assertEquals("Booked 1: blue 9-11\n", output);
        assertEquals(0, run("book", "red", "9", "10"));
        assertEquals(0, run("list"));
        assertEquals("1: blue 9-11\n2: red 9-10\n", output);
    }

    @Test
    void refusesARoomThatIsTaken() throws IOException {
        run("book", "blue", "9", "11");
        assertEquals(1, run("book", "blue", "10", "12"));
        assertEquals("Room blue is taken\n", output);
    }

    @Test
    void allowsBookingsThatOnlyTouch() throws IOException {
        run("book", "blue", "9", "11");
        assertEquals(0, run("book", "blue", "11", "12"));
    }

    @Test
    void wrongUsageIsReported() throws IOException {
        assertEquals(2, run());
        assertEquals(2, run("book", "blue", "nine", "11"));
        assertEquals(2, run("book", "blue", "11", "9"));
    }
}
