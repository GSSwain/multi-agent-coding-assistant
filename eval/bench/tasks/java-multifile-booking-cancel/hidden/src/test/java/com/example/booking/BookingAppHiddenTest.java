package com.example.booking;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BookingAppHiddenTest {
    @TempDir Path folder;

    private String output;

    private int run(String... args) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        int code = new BookingApp(folder.resolve("bookings.txt")).run(new PrintStream(bytes), args);
        output = bytes.toString().replace("\r\n", "\n");
        return code;
    }

    private List<String> savedLines() throws IOException {
        return Files.readAllLines(folder.resolve("bookings.txt"));
    }

    @Test
    void cancelsABooking() throws IOException {
        run("book", "blue", "9", "11");
        assertEquals(0, run("cancel", "1"));
        assertEquals("Cancelled 1\n", output);
        assertEquals(0, run("list"));
        assertEquals("", output);
    }

    @Test
    void refusesToCancelAnUnknownOrCancelledBooking() throws IOException {
        run("book", "blue", "9", "11");
        assertEquals(1, run("cancel", "5"));
        assertEquals("No active booking 5\n", output);
        run("cancel", "1");
        List<String> before = savedLines();
        assertEquals(1, run("cancel", "1"));
        assertEquals("No active booking 1\n", output);
        assertEquals(before, savedLines());
    }

    @Test
    void cancelledBookingFreesItsRoom() throws IOException {
        run("book", "blue", "9", "11");
        run("cancel", "1");
        assertEquals(0, run("book", "blue", "10", "12"));
        assertEquals("Booked 2: blue 10-12\n", output);
        assertEquals(1, run("book", "blue", "11", "13"));
    }

    @Test
    void savesTheStatus() throws IOException {
        run("book", "blue", "9", "11");
        run("book", "red", "9", "10");
        run("cancel", "1");
        assertEquals(List.of("1;blue;9;11;cancelled", "2;red;9;10;active"), savedLines());
    }

    @Test
    void loadsFilesWithoutAStatus() throws IOException {
        Files.write(folder.resolve("bookings.txt"), List.of("1;blue;9;11", "2;red;9;10"));
        assertEquals(0, run("list"));
        assertEquals("1: blue 9-11\n2: red 9-10\n", output);
        assertEquals(0, run("cancel", "2"));
        assertEquals(List.of("1;blue;9;11;active", "2;red;9;10;cancelled"), savedLines());
    }

    @Test
    void listsCancelledBookingsOnRequest() throws IOException {
        run("book", "blue", "9", "11");
        run("book", "red", "9", "10");
        run("cancel", "1");
        assertEquals(0, run("list"));
        assertEquals("2: red 9-10\n", output);
        assertEquals(0, run("list", "--all"));
        assertEquals("1: blue 9-11 (cancelled)\n2: red 9-10\n", output);
    }

    @Test
    void neverUsesAnIdTwice() throws IOException {
        run("book", "blue", "9", "11");
        run("book", "red", "9", "10");
        run("cancel", "2");
        run("book", "green", "9", "10");
        assertEquals("Booked 3: green 9-10\n", output);
        run("cancel", "1");
        run("book", "blue", "9", "10");
        assertEquals("Booked 4: blue 9-10\n", output);
    }

    @Test
    void reportsWrongUsage() throws IOException {
        run("book", "blue", "9", "11");
        assertEquals(2, run("cancel"));
        assertEquals(2, run("cancel", "one"));
        assertEquals(2, run("cancel", "1", "2"));
        assertEquals(2, run("list", "--old"));
        assertEquals(2, run("list", "--all", "extra"));
        run("list");
        assertEquals("1: blue 9-11\n", output);
    }
}
