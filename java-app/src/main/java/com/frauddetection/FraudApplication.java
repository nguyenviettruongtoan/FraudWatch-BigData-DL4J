package com.frauddetection;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class FraudApplication {
    public static void main(String[] args) {
        SpringApplication.run(FraudApplication.class, args);
        System.out.println("\n========================================");
        System.out.println("  FraudWatch DL4J App đang chạy!");
        System.out.println("  API:  http://localhost:8080/api");
        System.out.println("  UI:   http://localhost:8080");
        System.out.println("  DL4J: http://localhost:9000");
        System.out.println("========================================\n");
    }
}
