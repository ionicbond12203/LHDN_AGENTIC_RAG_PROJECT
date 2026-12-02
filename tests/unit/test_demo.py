"""Small offline checks. The live evaluation uses the actual 8B index separately."""
import unittest

from langchain_core.documents import Document

from scripts.evaluate import metrics
from lhdn_rag.retrieval.filters import ruling_scope
from lhdn_rag.retrieval.retriever import pdf_sources
from lhdn_rag.tools.web_search import official_url


class DemoTests(unittest.TestCase):
    def test_page_lookup_is_scoped_to_one_edition(self):
        # The same page number can occur in many rulings. A page lookup needs an edition.
        self.assertEqual(ruling_scope("follow-up", "PR_2026_05", page=25),
                         {"$and": [{"lang": "en"}, {"pr_id": "PR_2026_05"}, {"page": 25}]})
        with self.assertRaises(ValueError):
            ruling_scope("follow-up", page=25)

    def test_named_ruling_includes_historical_editions(self):
        # Explicit citations can target superseded rulings. General queries default to active ones.
        self.assertEqual(ruling_scope("Under PR 4/2024, what changed?"),
                         {"$and": [{"lang": "en"}, {"pr_id": "PR_2024_04"}]})
        self.assertEqual(ruling_scope("individual tax")["$and"][1], {"status": "active"})

    def test_page_metrics_count_distinct_pages(self):
        # Two hits on page 5 still cover only one of the two expected pages.
        docs = [Document(page_content="passage", metadata={"pr_id": "other", "page": 6}),
                Document(page_content="one", metadata={"pr_id": "PR_2022_05", "page": 5}),
                Document(page_content="two", metadata={"pr_id": "PR_2022_05", "page": 5})]
        self.assertEqual(metrics(docs, {"pr_id": "PR_2022_05", "pages": [5, 6]}), (0.5, 0.5))

    def test_sources_use_stored_page_and_official_host(self):
        doc = Document(page_content="passage", metadata={"title": "Example", "pr_id": "PR_2022_05",
                       "page": 5, "status": "active", "issue_date": "2022", "superseded_by": "",
                       "source_url": "https://www.hasil.gov.my/example.pdf"})
        source = pdf_sources([doc])[0]
        self.assertTrue(official_url(source["url"]))
        self.assertTrue(source["url"].endswith("#page=5"))
        # An official-looking prefix can belong to a different domain.
        self.assertFalse(official_url("https://hasil.gov.my.example.org"))
