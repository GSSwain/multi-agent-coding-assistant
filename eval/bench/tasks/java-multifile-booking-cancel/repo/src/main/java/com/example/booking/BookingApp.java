package com.example.booking;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import java.util.List;

/** The command line. Exit codes: 0 for success, 1 for a refused request, 2 for wrong usage. */
public final class BookingApp {
    private final BookingStore store;

    public BookingApp(Path file) {
        this.store = new BookingStore(file);
    }

    public static void main(String[] args) throws IOException {
        System.exit(new BookingApp(Path.of("bookings.txt")).run(System.out, args));
    }

    public int run(PrintStream out, String... args) throws IOException {
        if (args.length == 4 && args[0].equals("book")) {
            try {
                return book(out, args[1], Integer.parseInt(args[2]), Integer.parseInt(args[3]));
            } catch (NumberFormatException e) {
                return usage(out);
            }
        }
        if (args.length == 1 && args[0].equals("list")) {
            store.load().forEach(out::println);
            return 0;
        }
        return usage(out);
    }

    private int book(PrintStream out, String room, int start, int end) throws IOException {
        if (!room.matches("[a-z]+") || start < 0 || end > 24 || start >= end) {
            return usage(out);
        }
        List<Booking> bookings = store.load();
        if (bookings.stream().anyMatch(b -> b.overlaps(room, start, end))) {
            out.println("Room " + room + " is taken");
            return 1;
        }
        Booking booking = new Booking(bookings.size() + 1, room, start, end);
        bookings.add(booking);
        store.save(bookings);
        out.println("Booked " + booking);
        return 0;
    }

    private static int usage(PrintStream out) {
        out.println("Usage: book <room> <start> <end> | list");
        return 2;
    }
}
