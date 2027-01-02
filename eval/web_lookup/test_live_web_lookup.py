"""Check version and documentation lookups against the real allowlisted websites.

Needs internet access, so it is not part of the unit tests. Run ``uv run poe web-test``.
"""

import unittest

from swainiti.agents.research_registry import _lookup_registry_release
from swainiti.tools.web_access import WebAccessTool, is_authoritative_url

# One lookup for each package registry used by the benchmark languages.
LOOKUPS = (
    ("pypi", "fastapi"),
    ("npm", "typescript"),
    ("maven", "org.springframework.boot:spring-boot"),
    ("go_proxy", "github.com/gin-gonic/gin"),
    ("crates", "serde"),
    ("endoflife", "python"),
)
# The npm address used by the product does not include a release date.
WITHOUT_RELEASE_DATE = {"npm"}


class TestLiveWebLookup(unittest.TestCase):
    def setUp(self):
        self.tool = WebAccessTool(interactive=False, timeout=15)

    def test_registries_return_a_version_and_release_date(self):
        for kind, package in LOOKUPS:
            with self.subTest(registry=kind, package=package):
                found = _lookup_registry_release(kind, package, self.tool)
                self.assertIsNotNone(found, "no answer: website down, or its format changed")
                self.assertRegex(found["version"], r"^\d+\.\d+")
                if kind not in WITHOUT_RELEASE_DATE:
                    self.assertRegex(found["release_date"], r"^\d{4}-\d{2}-\d{2}$")
                self.assertTrue(is_authoritative_url(found["url"]))

    def test_documentation_page_is_converted_to_markdown(self):
        page = self.tool.fetch_markdown("https://docs.python.org/3/library/pathlib.html")
        self.assertIsNotNone(page, "no answer from docs.python.org")
        self.assertEqual(page.domain, "docs.python.org")
        self.assertIn("pathlib", page.markdown)

    def test_website_off_the_allowlist_is_refused(self):
        with self.assertRaises(ValueError):
            self.tool.fetch_json("https://example.com/")


if __name__ == "__main__":
    unittest.main()
