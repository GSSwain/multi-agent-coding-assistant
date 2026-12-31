"""Java/Kotlin (Maven & Gradle) and Spring Boot skill modules."""

from swainiti.tech_skills.base import TechSkill

JVM_SKILL = TechSkill(
    skill_id="jvm",
    display_name="Java / Kotlin (JVM)",
    languages=("java", "kotlin", "kt"),
    frameworks=("spring boot", "spring-boot", "springboot", "spring", "quarkus", "micronaut"),
    build_tools=("gradle", "maven", "mvn", "gradlew", "mvnw"),
    file_extensions=(".java", ".kt"),
    marker_files=(
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradlew",
        "mvnw",
    ),
    task_keywords=("java", "kotlin", "maven", "gradle", "pom.xml", "build.gradle", "junit"),
    role_instructions={
        "planner": (
            "- Follow standard `src/main/java/...` and `src/test/java/...` (or `kotlin`) directory layout.\n"
            "- Plan complete build and wrapper scaffolding: `build.gradle.kts`/`build.gradle`, "
            "`settings.gradle.kts`/`settings.gradle`, `gradlew`, `gradlew.bat`, "
            "`gradle/wrapper/gradle-wrapper.properties` for Gradle; or `pom.xml`, `mvnw`, `mvnw.cmd`, "
            "`.mvn/wrapper/maven-wrapper.properties` for Maven."
        ),
        "spec": (
            "- Specify exact package declarations, `src/main/java/...` and `src/test/java/...` paths, "
            "and complete Maven/Gradle wrapper files.\n"
            "- JAVA FILE RULE: EVERY `public` top-level class, interface, enum, or record MUST have its "
            "own `.java` file matching its exact type name (never combine two public types in one `.java` file)."
        ),
        "coder": (
            "- Follow standard `src/main/java/...` and `src/test/java/...` directory conventions and include "
            "complete Maven (`pom.xml`, `mvnw`, `mvnw.cmd`, `.mvn/wrapper/maven-wrapper.properties`) or "
            "Gradle (`build.gradle*`, `settings.gradle*`, `gradlew`, `gradlew.bat`, "
            "`gradle/wrapper/gradle-wrapper.properties`) build files.\n"
            "- JAVA FILE RULE: Every `public` top-level class, interface, enum, or record MUST be in its own "
            "`.java` file matching its exact type name. When extracting a type out of an existing `.java` file, "
            "ALWAYS re-emit the original `.java` file with the moved type removed so no duplicates remain.\n"
            '- For Gradle 9+ with JUnit 5, include `testRuntimeOnly("org.junit.platform:junit-platform-launcher")` '
            "in `build.gradle*` alongside `useJUnitPlatform()`."
        ),
        "verifier": (
            "- Verify build/wrapper files (`gradlew`/`gradlew.bat`/`gradle-wrapper.properties` for Gradle; "
            "`mvnw`/`mvnw.cmd`/`.mvn/wrapper/maven-wrapper.properties` for Maven) and planned tests are present.\n"
            "- Binary wrapper jars (`gradle-wrapper.jar`, `maven-wrapper.jar`) are never generated as text; "
            "do NOT flag their absence.\n"
            "- Verify every `public` top-level Java class/interface/enum/record is in a `.java` file matching its type name."
        ),
        "qa_test_plan": (
            "- Use JUnit 5 (`@Test`, `@ParameterizedTest`) with `Test command: `gradle test`` or "
            "`Test command: `mvn test`` matching the project build tool."
        ),
        "qa_test_gen": (
            "- Annotate every JUnit 5 test method with `@Test` (never leave `@DisplayName` without `@Test`).\n"
            '- For Gradle 9+ JUnit Platform projects, ensure `testRuntimeOnly("org.junit.platform:junit-platform-launcher")` '
            "is declared if `Failed to load JUnit Platform` occurs."
        ),
        "qa_diagnose": (
            "- Inspect `[JUnit XML Failure Details]` and `Caused by:` stack frames carefully; "
            "for Gradle 9+ `Failed to load JUnit Platform`, route to `CODER` to add "
            '`testRuntimeOnly("org.junit.platform:junit-platform-launcher")` to `build.gradle*`.'
        ),
        "reviewer": (
            "- Verify complete Maven/Gradle build & wrapper files (`gradlew*`/`gradle-wrapper.properties` "
            "or `mvnw*`/`maven-wrapper.properties`), one public top-level type per `.java` file, and "
            "real JUnit 5 `@Test` annotations across unit and integration tests."
        ),
    },
)

SPRING_BOOT_SKILL = TechSkill(
    skill_id="spring_boot",
    display_name="Spring Boot",
    languages=(),
    frameworks=("spring boot", "spring-boot", "springboot"),
    build_tools=(),
    file_extensions=(),
    marker_files=(),
    task_keywords=("spring boot", "springboot", "spring-boot", "@springbootapplication"),
    role_instructions={
        "planner": (
            "- Plan a `@SpringBootApplication` main entrypoint, layered packages (`controller`, `service`, "
            "`repository`, `model`/`entity`, `dto`, `exception`), `application.properties`/`application.yml`, "
            "and JUnit 5 unit + MockMvc integration tests."
        ),
        "spec": (
            "- Require a `@SpringBootApplication` main class, Jakarta Bean Validation (`jakarta.validation.*`), "
            "a `@RestControllerAdvice` error handler, and MockMvc/H2 integration tests."
        ),
        "coder": (
            "- Include a `@SpringBootApplication` entrypoint class in the root package so component scanning "
            "covers all controllers, services, and repositories.\n"
            "- Use `jakarta.*` namespaces (not legacy `javax.*`) for Spring Boot 3+ validation and JPA annotations."
        ),
        "verifier": (
            "- Verify a `@SpringBootApplication` main class exists in the root package alongside controllers, "
            "services, repositories, and unit/MockMvc tests."
        ),
        "qa_test_plan": (
            "- Plan both fast service unit tests (`@ExtendWith(MockitoExtension.class)`) and "
            "MockMvc / `@SpringBootTest` + `@AutoConfigureMockMvc` integration tests."
        ),
        "qa_test_gen": (
            "- Use JUnit 5 with MockMvc (`@SpringBootTest` + `@AutoConfigureMockMvc` or `@WebMvcTest`) "
            "and assert HTTP status codes and JSON payloads cleanly."
        ),
        "qa_diagnose": (
            "- Check Spring `Resolved Exception:` and MockMvc `Body = {...}` lines to distinguish "
            "JPA/H2 SQL or validation/mapping bugs (`CODER`) from incorrect MockMvc JSONPath/status expectations (`QA`)."
        ),
        "reviewer": (
            "- Verify `@SpringBootApplication` entrypoint, `jakarta.*` imports for Spring Boot 3+, "
            "proper `@RestControllerAdvice` error handling, and meaningful MockMvc integration tests."
        ),
    },
)
