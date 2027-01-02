package com.example.booking;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Keeps bookings in a text file, one per line: {@code id;room;start;end;status}. Older files have no
 * status, and all their bookings are active.
 */
public final class BookingStore {
    private final Path file;

    public BookingStore(Path file) {
        this.file = file;
    }

    public List<Booking> load() throws IOException {
        List<Booking> bookings = new ArrayList<>();
        if (Files.exists(file)) {
            for (String line : Files.readAllLines(file)) {
                String[] fields = line.split(";");
                bookings.add(
                        new Booking(
                                Integer.parseInt(fields[0]),
                                fields[1],
                                Integer.parseInt(fields[2]),
                                Integer.parseInt(fields[3]),
                                fields.length > 4 && fields[4].equals("cancelled")));
            }
        }
        return bookings;
    }

    public void save(List<Booking> bookings) throws IOException {
        List<String> lines = new ArrayList<>();
        for (Booking b : bookings) {
            String status = b.cancelled() ? "cancelled" : "active";
            lines.add(b.id() + ";" + b.room() + ";" + b.start() + ";" + b.end() + ";" + status);
        }
        Files.write(file, lines);
    }
}
