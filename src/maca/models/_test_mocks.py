"""Test-only offline mock responses for MACA model clients (`MOCK_GEMMA_FALLBACK=true`).

This module exists strictly for automated unit tests and offline `--mock` CLI
smoke tests. Production model clients (`LocalGemmaClient`, `GeminiClient`,
`ClaudeClient`) delegate here only when `MOCK_GEMMA_FALLBACK` is explicitly enabled.
Contains zero hardcoded framework/runtime release versions.
"""

import json
import re
from typing import Any, Dict, List, Optional

from maca.clarifier import FrameworkBootstrapClarifier, _extract_version_from_prompt


def _extract_prompt_version(prompt: str, pattern: str, fallback: str) -> str:
    match = re.search(pattern, prompt, flags=re.IGNORECASE)
    if match:
        val = match.group(1).strip()
        if val and val.lower() not in {"latest", "latest lts", "unknown"}:
            return val
    return fallback


def _render_spring_boot_mock_files(prompt: str) -> str:
    prompt_lower = prompt.lower()
    boot_ver = _extract_prompt_version(
        prompt,
        r"(?:spring[_\s-]*boot[_\s-]*version|framework[_\s-]*version)\s*[:=]\s*([0-9]+(?:\.[0-9]+){1,2}(?:\.x)?)",
        "RELEASE",
    )
    java_ver = _extract_prompt_version(
        prompt,
        r"(?:java[_\s-]*version|language[_\s-]*version)\s*[:=]\s*(?:java\s*)?([0-9]+)",
        "",
    )
    gradle_ver = _extract_prompt_version(
        prompt,
        r"gradle[_\s-]*version\s*[:=]\s*([0-9]+(?:\.[0-9]+){1,2})",
        "latest",
    )

    if "gradle" in prompt_lower:
        toolchain_block = (
            f"\njava {{\n    toolchain {{\n        languageVersion = JavaLanguageVersion.of({java_ver})\n    }}\n}}\n"
            if java_ver
            else ""
        )
        build_files = f"""[FILE: build.gradle.kts]
```kotlin
plugins {{
    java
    id("org.springframework.boot") version "{boot_ver}"
    id("io.spring.dependency-management") version "latest.release"
}}

group = "com.example"
version = "0.0.1-SNAPSHOT"
{toolchain_block}
repositories {{
    mavenCentral()
}}

dependencies {{
    implementation("org.springframework.boot:spring-boot-starter-web")
    testImplementation("org.springframework.boot:spring-boot-starter-test")
}}

tasks.withType<Test> {{
    useJUnitPlatform()
}}
```

[FILE: settings.gradle.kts]
```kotlin
rootProject.name = "demo"
```

[FILE: gradle/wrapper/gradle-wrapper.properties]
```properties
distributionBase=GRADLE_USER_HOME
distributionPath=wrapper/dists
distributionUrl=https\\://services.gradle.org/distributions/gradle-{gradle_ver}-bin.zip
zipStoreBase=GRADLE_USER_HOME
zipStorePath=wrapper/dists
```

[FILE: gradlew]
```sh
#!/usr/bin/env sh
exec java -jar "$(dirname "$0")/gradle/wrapper/gradle-wrapper.jar" "$@"
```

[FILE: gradlew.bat]
```bat
@echo off
java -jar "%~dp0gradle\\wrapper\\gradle-wrapper.jar" %*
```"""
    else:
        java_prop = (
            f"\n    <properties>\n        <java.version>{java_ver}</java.version>\n    </properties>"
            if java_ver
            else ""
        )
        build_files = f"""[FILE: pom.xml]
```xml
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>
    <groupId>com.example</groupId>
    <artifactId>demo</artifactId>
    <version>0.0.1-SNAPSHOT</version>
    <parent>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>{boot_ver}</version>
        <relativePath/>
    </parent>{java_prop}
    <dependencies>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-web</artifactId>
        </dependency>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-test</artifactId>
            <scope>test</scope>
        </dependency>
    </dependencies>
</project>
```

[FILE: .mvn/wrapper/maven-wrapper.properties]
```properties
wrapperVersion=3
distributionType=only-script
```

[FILE: mvnw]
```sh
#!/usr/bin/env sh
exec mvn "$@"
```

[FILE: mvnw.cmd]
```bat
@echo off
mvn %*
```"""

    java_file = """[FILE: src/main/java/com/example/demo/DemoApplication.java]
```java
package com.example.demo;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

@SpringBootApplication
@RestController
public class DemoApplication {

    public static void main(String[] args) {
        SpringApplication.run(DemoApplication.class, args);
    }

    @GetMapping("/")
    public String hello() {
        return "Hello World from Spring Boot!";
    }
}
```"""
    return build_files + "\n\n" + java_file


def _render_spring_boot_mock_plan(prompt: str, label: Optional[str] = None) -> str:
    prompt_lower = prompt.lower()
    suffix = f" ({label})" if label else ""
    if "gradle" in prompt_lower:
        return f"""# Implementation Plan{suffix}
1. [NEW] Create `build.gradle.kts`, `settings.gradle.kts`, `gradlew`, `gradlew.bat`, and `gradle/wrapper/gradle-wrapper.properties` with Spring Boot dependencies.
2. [NEW] Create `src/main/java/com/example/demo/DemoApplication.java` with Spring Boot REST controller.
3. Verify application build with `./gradlew build`.
"""
    return f"""# Implementation Plan{suffix}
1. [NEW] Create `pom.xml`, `mvnw`, `mvnw.cmd`, and `.mvn/wrapper/maven-wrapper.properties` with Spring Boot dependencies.
2. [NEW] Create `src/main/java/com/example/demo/DemoApplication.java` with Spring Boot REST controller.
3. Verify application build with `./mvnw verify`.
"""


def _generate_mock_clarifier_json(task_description: str) -> str:
    framework = FrameworkBootstrapClarifier.detect_framework(task_description)
    if not framework:
        return json.dumps(
            {"is_bootstrap": False, "framework": None, "questions": [], "resolved_params": {}}
        )
    desc_lower = task_description.lower()
    resolved: Dict[str, str] = {}
    questions: List[Dict[str, Any]] = []
    if framework == "spring_boot":
        if "gradle" in desc_lower:
            resolved["build_tool"] = "Gradle (Kotlin DSL)"
        elif "maven" in desc_lower or "pom.xml" in desc_lower:
            resolved["build_tool"] = "Maven"
        explicit_java = _extract_version_from_prompt(
            task_description, (r"\bjava\s+(\d+)\b", r"\bjdk\s*(\d+)\b")
        )
        if explicit_java:
            resolved["java_version"] = explicit_java
        explicit_boot = _extract_version_from_prompt(
            task_description, (r"\bspring[\s-]*boot\s+v?(\d+\.\d+(?:\.\d+|\.x)?)\b",)
        )
        if explicit_boot:
            resolved["spring_boot_version"] = explicit_boot
        if "build_tool" not in resolved:
            questions.append(
                {
                    "key": "build_tool",
                    "question": "Spring Boot Build Tool",
                    "choices": ["1: Maven (Recommended)", "2: Gradle (Kotlin DSL)"],
                    "default": "Maven",
                }
            )
        if "java_version" not in resolved:
            questions.append(
                {
                    "key": "java_version",
                    "question": "Java Version",
                    "choices": ["1: latest LTS (Recommended)"],
                    "default": "latest LTS",
                }
            )
        if "spring_boot_version" not in resolved:
            questions.append(
                {
                    "key": "spring_boot_version",
                    "question": "Spring Boot Version",
                    "choices": ["1: latest (Recommended)"],
                    "default": "latest",
                }
            )
        return json.dumps(
            {
                "is_bootstrap": True,
                "framework": "Spring Boot",
                "resolved_params": resolved,
                "questions": questions,
            }
        )
    cfg = FrameworkBootstrapClarifier.clarify(task_description, interactive=False)
    if not cfg:
        return json.dumps(
            {"is_bootstrap": False, "framework": None, "questions": [], "resolved_params": {}}
        )
    fw_name = cfg.pop("framework", framework)
    return json.dumps(
        {
            "is_bootstrap": True,
            "framework": fw_name,
            "resolved_params": cfg,
            "questions": [],
        }
    )


def generate_test_mock_response(provider: str, prompt: str, system_instruction: str = "") -> str:
    """Return deterministic offline responses for unit tests and `--mock` mode."""
    prompt_lower = prompt.lower()
    sys_lower = system_instruction.lower()
    provider_l = (provider or "gemma").strip().lower()
    provider_label = {"gemma": "", "gemini": "Gemini Mocked", "claude": "Claude Mocked"}.get(
        provider_l, f"{provider} Mocked"
    )
    default_py_file = f"output_{provider_l}.py"

    is_spring_boot = any(kw in prompt_lower for kw in ["springboot", "spring boot", "spring-boot"])
    is_spring_framework = "spring" in prompt_lower and not is_spring_boot
    is_plain_java = "java" in prompt_lower and not (is_spring_boot or is_spring_framework)

    if "clarifier" in sys_lower:
        return _generate_mock_clarifier_json(prompt)

    if "compatibility" in sys_lower:
        return json.dumps(
            {
                "compatible": True,
                "compatible_build_tool_version": "",
                "issues": [],
                "recommended_adjustments": {},
                "notes": ["Mock test compatibility check passed."],
            }
        )

    if sys_lower.startswith("you are a senior qa engineer"):
        if "diagnos" in sys_lower:
            return json.dumps(
                {
                    "target": "CODER",
                    "root_cause": "Mock diagnosed failure in generated source code.",
                    "fix_instructions": "Fix the syntax or logic error reported in stderr.",
                }
            )
        if (
            "automated testing specification" in sys_lower
            or "reviewing a technical specification" in sys_lower
        ):
            if is_spring_boot or is_spring_framework or is_plain_java:
                return (
                    "## Automated Testing Specification\n"
                    "- Test Framework: JUnit 5\n"
                    "- Test command: `./mvnw test`\n"
                    "- Coverage: Verify application context startup and REST controller responses."
                )
            return (
                "## Automated Testing Specification\n"
                "- Test Framework: Python `unittest`\n"
                "- Test command: `python -m unittest discover -s . -v`\n"
                "- Testability Requirements: Keep modules importable without side effects and "
                "support isolated temporary directories / persistent in-memory SQLite connections.\n"
                "- Coverage: Verify happy paths, edge cases, and error handling."
            )
        if is_spring_boot or is_spring_framework or is_plain_java:
            return """[FILE: src/test/java/com/example/demo/DemoApplicationTests.java]
```java
package com.example.demo;

class DemoApplicationTests {
    void contextLoads() {}
}
```"""
        return """[FILE: test_generated.py]
```python
import unittest


class TestGeneratedSuite(unittest.TestCase):
    def test_generated_module_smoke(self):
        self.assertTrue(callable(unittest.TestCase))


if __name__ == "__main__":
    unittest.main()
```"""

    if "researcher" in sys_lower:
        return (
            "- Verified against official documentation and detected repository tech stack.\n"
            "- Use current stable LTS versions and idiomatic project layout.\n"
            "- Follow strict type annotations, clean error handling, and standard conventions."
        )

    if "technical specification" in sys_lower:
        header = (
            f"# Technical Specification ({provider_label})"
            if provider_label
            else "# Technical Specification"
        )
        if is_spring_boot:
            if "gradle" in prompt_lower:
                return f"""{header}

## Implementation Tasks
- **T1**: Scaffold Gradle build and wrapper files [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: build.gradle.kts, settings.gradle.kts, gradlew, gradlew.bat, gradle/wrapper/gradle-wrapper.properties]
  Create the Gradle Kotlin DSL build configuration and wrapper files.
- **T2**: Implement Spring Boot application and REST controller [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: src/main/java/com/example/demo/DemoApplication.java]
  Create DemoApplication with @SpringBootApplication and root @GetMapping endpoint.
"""
            return f"""{header}

## Implementation Tasks
- **T1**: Scaffold Maven build and wrapper files [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: pom.xml, mvnw, mvnw.cmd, .mvn/wrapper/maven-wrapper.properties]
  Create the Maven POM and wrapper scripts.
- **T2**: Implement Spring Boot application and REST controller [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: src/main/java/com/example/demo/DemoApplication.java]
  Create DemoApplication with @SpringBootApplication and root @GetMapping endpoint.
"""
        if is_spring_framework:
            build_item = "build.gradle" if "gradle" in prompt_lower else "pom.xml"
            return f"""{header}

## Implementation Tasks
- **T1**: Configure Spring Framework build file [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: {build_item}]
  Create {build_item} with spring-context dependency.
- **T2**: Implement Spring configuration class [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: src/main/java/com/example/demo/AppConfig.java]
  Create AppConfig with @Configuration and bean definitions.
"""
        if is_plain_java:
            return f"""{header}

## Implementation Tasks
- **T1**: Implement Java entry point [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: src/main/java/com/example/Main.java]
  Create Main class with main entrypoint.
"""
        return f"""{header}

## Implementation Tasks
- **T1**: Scaffold core module and configuration [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: {default_py_file}]
  Create initial module structure and helper definitions in `{default_py_file}`.
- **T2**: Wire core application logic [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: {default_py_file}]
  Finalize main entrypoint and application wiring in `{default_py_file}` building on T1.
"""

    if "reviewer" in sys_lower:
        header = f"Code Review ({provider_label})" if provider_label else "Code Review"
        return (
            '{"approved": true, '
            f'"summary": "{header}: Syntax and correctness checks passed.", '
            '"findings": []}'
        )

    if "coder" in sys_lower:
        if is_spring_boot:
            return _render_spring_boot_mock_files(prompt)
        if is_spring_framework:
            return """[FILE: pom.xml]
```xml
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
    <modelVersion>4.0.0</modelVersion>
    <groupId>com.example</groupId>
    <artifactId>demo-spring</artifactId>
    <version>1.0.0-SNAPSHOT</version>
    <dependencies>
        <dependency>
            <groupId>org.springframework</groupId>
            <artifactId>spring-context</artifactId>
            <version>RELEASE</version>
        </dependency>
    </dependencies>
</project>
```

[FILE: src/main/java/com/example/demo/AppConfig.java]
```java
package com.example.demo;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AppConfig {

    @Bean
    public String message() {
        return "Hello from Spring Framework!";
    }
}
```"""
        if is_plain_java:
            return """[FILE: src/main/java/com/example/Main.java]
```java
package com.example;

public class Main {
    public static void main(String[] args) {
        System.out.println("Hello from Java!");
    }
}
```"""
        return f"""[FILE: {default_py_file}]
```python
def main():
    print("Hello from test mock agent!")

if __name__ == "__main__":
    main()
```"""

    if is_spring_boot:
        return _render_spring_boot_mock_plan(prompt, label=provider_label or None)
    if is_spring_framework:
        build_item = "build.gradle" if "gradle" in prompt_lower else "pom.xml"
        header = (
            f"# Implementation Plan ({provider_label})"
            if provider_label
            else "# Implementation Plan"
        )
        return f"""{header}
1. [NEW] Create `{build_item}` with Spring Framework dependencies (spring-context).
2. [NEW] Create `src/main/java/com/example/demo/AppConfig.java` with Spring @Configuration.
3. Verify Spring context initialization.
"""
    if is_plain_java:
        header = (
            f"# Implementation Plan ({provider_label})"
            if provider_label
            else "# Implementation Plan"
        )
        return f"""{header}
1. [NEW] Create `src/main/java/com/example/Main.java` with application logic.
2. Run sanity check.
"""
    header = (
        f"# Implementation Plan ({provider_label})" if provider_label else "# Implementation Plan"
    )
    return f"""{header}
1. [NEW] Create `{default_py_file}` with code logic.
2. Run sanity check.
"""
