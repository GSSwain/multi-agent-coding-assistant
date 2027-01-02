package com.example.booking;

/** A room booked from one full hour to another. */
public record Booking(int id, String room, int start, int end, boolean cancelled) {
    public Booking cancel() {
        return new Booking(id, room, start, end, true);
    }

    /** Whether this booking keeps the room from being booked for the given hours. */
    public boolean overlaps(String otherRoom, int otherStart, int otherEnd) {
        return !cancelled && room.equals(otherRoom) && start < otherEnd && otherStart < end;
    }

    @Override
    public String toString() {
        return id + ": " + room + " " + start + "-" + end + (cancelled ? " (cancelled)" : "");
    }
}
