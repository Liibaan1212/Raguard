"""Run: python examples/demo.py"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ragtrust import TrustScorer

scorer = TrustScorer()

chunks = [
    {"id": "policy-7", "text": "Refunds are available within 14 days of purchase for monthly plans. "
                              "Annual plans can be refunded within 30 days."},
    {"id": "faq-2", "text": "Acme Sync stores backups for 90 days. Enterprise customers can extend retention to 365 days."},
]

cases = {
    "grounded":        ("What is the refund window for annual plans?", "Annual plans can be refunded within 30 days. [policy-7]"),
    "wrong number":    ("What is the refund window for annual plans?", "Annual plans can be refunded within 60 days. [policy-7]"),
    "extra claim":     ("How long are backups kept?", "Backups are kept for 90 days. Customers also get free phone support 24/7."),
    "bad citation":    ("How long are backups kept?", "Backups are kept for 90 days. [policy-7]"),
    "off-topic query": ("What is the CEO's favourite colour?", "The CEO's favourite colour is blue."),
}
for name, (q, a) in cases.items():
    text, rep = scorer.guard(q, a, chunks, fallback="(blocked: no reliable answer)")
    print(f"=== {name}\nshown to user: {text}\n{rep.summary()}\n")
