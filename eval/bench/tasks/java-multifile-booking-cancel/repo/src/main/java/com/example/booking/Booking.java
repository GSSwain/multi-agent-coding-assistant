package com.example.booking;

/** A room booked from one full hour to another. */
public record Booking(int id, String room, int start, int end) {
    public boolean overlaps(String otherRoom, int otherStart, int otherEnd) {
        return room.equals(otherRoom) && start < otherEnd && otherStart < end;
    }

    @Override
    public String toString() {
        return id + ": " + room + " " + start + "-" + end;
    }
}
