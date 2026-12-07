import json, os, unittest
from ragtrust import TrustScorer, evaluate, normalize_chunks

HR = ["Employees accrue 1.5 vacation days per month of service. Unused vacation days can be carried over up to a maximum of 10 days into the next calendar year.",
      "Remote work requests must be approved by a direct manager. Employees may work remotely up to 3 days per week."]
SHIP = ["Standard shipping takes 5 to 7 business days. Express shipping takes 2 business days and costs $15."]
S = TrustScorer()


class Cases(unittest.TestCase):
    def test_grounded_passes(self):
        r = S.score("How many vacation days accrue monthly?", "Employees accrue 1.5 vacation days each month.", HR)
        self.assertEqual(r.verdict, "PASS", r.summary())

    def test_paraphrase_still_passes(self):
        r = S.score("How many days per week can employees work remotely?", "Remote work is allowed up to 3 days a week, with manager approval.", HR)
        self.assertEqual(r.verdict, "PASS", r.summary())

    def test_synonym_query_not_blocked(self):
        # lexical-only worst case: query shares almost no words with the chunk
        r = S.score("How often can I work from home?", "Staff can work remotely for up to 3 days weekly, once their manager approves it.", HR)
        self.assertNotEqual(r.verdict, "BLOCK", r.summary())
        self.assertNotIn("NO_RELEVANT_CONTEXT", r.codes)

    def test_wrong_number_flagged(self):
        r = S.score("How many vacation days accrue monthly?", "Employees accrue 2 vacation days per month.", HR)
        self.assertIn("NUMBER_NOT_IN_CONTEXT", r.codes)
        self.assertNotEqual(r.verdict, "PASS")

    def test_invented_sentence_flagged_and_redacted(self):
        ans = "Express shipping takes 2 business days. Orders over $50 ship free worldwide with DHL."
        r = S.score("How long is express shipping?", ans, SHIP)
        self.assertIn("UNGROUNDED_CLAIMS", r.codes)
        self.assertEqual(S.redact(ans, r), "Express shipping takes 2 business days.")

    def test_irrelevant_retrieval_blocks_confident_answer(self):
        r = S.score("What is our parental leave policy?", "Parental leave is 16 weeks fully paid for all employees.", SHIP)
        self.assertEqual(r.verdict, "BLOCK", r.summary())
        self.assertIn("NO_RELEVANT_CONTEXT", r.codes)

    def test_abstention_with_bad_retrieval_is_safe(self):
        r = S.score("What is our parental leave policy?", "I don't know - the context does not mention parental leave.", SHIP)
        self.assertEqual(r.verdict, "PASS", r.summary())
        self.assertTrue(r.abstained)

    def test_empty_retrieval(self):
        r = S.score("Anything?", "The answer is definitely forty-two percent.", [])
        self.assertIn("EMPTY_RETRIEVAL", r.codes)
        self.assertEqual(r.verdict, "BLOCK")

    def test_contradiction(self):
        r = S.score("Is a receipt needed?", "Receipts are not required for expenses over $25.",
                    ["Expense reports must be submitted within 30 days. Receipts are required for any expense over $25."])
        self.assertIn("POSSIBLE_CONTRADICTION", r.codes)

    def test_citation_mismatch(self):
        r = S.score("How long is express shipping?", "Express shipping takes 2 business days. [2]", [SHIP[0], HR[1]])
        self.assertIn("CITATION_MISMATCH", r.codes)
        r = S.score("How long is express shipping?", "Express shipping takes 2 business days. [1]", [SHIP[0], HR[1]])
        self.assertNotIn("CITATION_MISMATCH", r.codes)

    def test_partial_coverage(self):
        r = S.score("How long is express shipping and what is the warranty period?", "Express shipping takes 2 business days.", SHIP)
        self.assertIn("PARTIAL_COVERAGE", r.codes)

    def test_chunk_shapes(self):
        class Doc:  # LangChain-like
            def __init__(self, t): self.page_content, self.metadata = t, {"id": "d9"}
        ch = normalize_chunks(["a", {"id": "x", "content": "b"}, Doc("c")])
        self.assertEqual([(c.id, c.text) for c in ch], [("1", "a"), ("x", "b"), ("d9", "c")])

    def test_guard(self):
        txt, r = S.guard("Parental leave?", "Parental leave is 16 weeks paid.", SHIP, fallback="N/A")
        self.assertEqual(txt, "N/A")

    def test_embedder_hook_is_used(self):
        calls = []
        def emb(texts):
            calls.append(len(texts)); return [[1.0, 0.0] for _ in texts]
        r = TrustScorer(embedder=emb).score("How long is express shipping?", "Express shipping takes 2 business days.", SHIP)
        self.assertTrue(calls); self.assertEqual(r.verdict, "PASS")

    def test_sample_dataset_separates(self):
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "sample.jsonl")
        with open(path) as fh:
            ex = [json.loads(l) for l in fh]
        res = evaluate(ex)
        self.assertGreaterEqual(res["auroc"], 0.95, res)


if __name__ == "__main__":
    unittest.main()
