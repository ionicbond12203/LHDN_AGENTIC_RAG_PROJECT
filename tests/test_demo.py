"""Small offline checks. The live evaluation uses the actual 8B index separately."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import QUERY_TASK
from evaluate import metrics
from retrieval import bm25_search, pdf_sources, retrieve, ruling_scope
from tools import LABOUR_DOMAINS, official_url, web_search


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

    def test_bm25_preserves_numeric_references_and_excludes_nonmatches(self):
        exact = Document(page_content="See paragraph 7.2 for the EXEMPTION.")
        different = Document(page_content="Paragraph 7.3 covers another claim.")
        self.assertEqual(bm25_search("7.2 Exemption", [different, exact], 4), [exact])
        self.assertEqual(bm25_search("rebate", [different, exact], 4), [])

    def test_hybrid_recovers_lexical_hit_from_chroma_collection(self):
        question = "subsection 7.2"
        active = {"lang": "en", "status": "active", "pr_id": "PR_2026_05", "page": 2}
        ids = ["shared", *[f"dense-{i}" for i in range(9)], "lexical", "superseded"]
        texts = ["subsection guide", *[f"general income example {i}" for i in range(9)],
                 "Exemption under subsection 7.2", "subsection 7.2"]
        metadata = [active] * 10 + [{**active, "page": 3}, {**active, "status": "superseded"}]
        embeddings = Mock()
        embeddings.embed_documents.return_value = [
            [1.0, 0.0], *[[0.8, 0.2 + i / 20] for i in range(9)], [0.0, 1.0], [1.0, 0.0],
        ]
        embeddings.embed_query.return_value = [1.0, 0.0]
        store = Chroma(collection_name=f"hybrid_test_{uuid4().hex}", embedding_function=embeddings,
                       collection_configuration={"hnsw": {"space": "cosine"}})
        self.addCleanup(store.delete_collection)
        store.add_texts(texts, metadatas=metadata, ids=ids)
        with (
            patch("retrieval.Chroma", return_value=store),
            patch("retrieval.INFO") as info,
            patch("retrieval.ensure_model", return_value=("test-embedder", "test-instance")),
            patch("retrieval.embedding_client", return_value=embeddings),
        ):
            info.read_text.return_value = json.dumps({
                "model": "test-embedder", "instruction": QUERY_TASK, "dimension": 2,
            })
            baseline_ids = [doc.id for doc in retrieve(question)]
            hybrid_ids = [doc.id for doc in retrieve(question, hybrid=True)]
            page_ids = [doc.id for doc in retrieve(question, pr_id="PR_2026_05", page=3, hybrid=True)]
        self.assertNotIn("lexical", baseline_ids)
        self.assertEqual(hybrid_ids[:2], ["shared", "lexical"])
        self.assertEqual(len(set(hybrid_ids)), 4)
        self.assertNotIn("superseded", hybrid_ids)
        self.assertEqual(page_ids, ["lexical"])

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

    def test_labour_web_search_filters_out_tax_and_lookalike_sources(self):
        official = "https://lom.agc.gov.my/law.pdf"
        urls = [official, "https://www.hasil.gov.my/ruling.pdf", "https://jtksm.gov.my.example.org/rule.pdf"]
        with patch.dict("os.environ", {"TAVILY_API_KEY": "test-key"}), patch("tools.httpx.Client") as client:
            post = client.return_value.__enter__.return_value.post
            post.return_value.is_error = False
            post.return_value.json.return_value = {
                "results": [{"url": url, "title": "Example", "content": "Example passage"} for url in urls],
            }
            _, sources = web_search.func("employment law", SimpleNamespace(context={"corpus": "labour"}))
        self.assertEqual(post.call_args.kwargs["json"]["include_domains"], LABOUR_DOMAINS)
        self.assertEqual([source["url"] for source in sources], [official])
