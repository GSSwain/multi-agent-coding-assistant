package com.example;

/** Built once in the image, so that the packages the tasks need are stored there. */
public final class Greeting {
    private Greeting() {}

    public static String text() {
        return "hello";
    }
}
