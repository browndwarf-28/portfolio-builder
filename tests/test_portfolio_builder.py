"""Acceptance tests for the ten documented local scenarios."""

import unittest
from pathlib import Path

import numpy as np
from langgraph.types import Command
from scipy.cluster.hierarchy import is_valid_linkage

from app.portfolio_graph import build_graph
from app.portfolio_tools import load_snapshot


class PortfolioBuilderScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "models" / "portfolio_builder.json.gz"
        cls.snapshot = load_snapshot(source)
        cls.latest = max(cls.snapshot["monthly"])

    def setUp(self):
        self.graph = build_graph(self.snapshot)
        self.config = {"configurable": {"thread_id": self.id()}}

    def run_request(self, *, as_of=None, variant="raw", tickers=None, limit=0.45):
        as_of = as_of or self.latest
        if tickers is None:
            tickers = self.snapshot["monthly"][as_of]["tickers"]
        return self.graph.invoke(
            {"as_of": as_of, "variant": variant, "tickers": tickers, "loss_limit": limit},
            config=self.config,
        )

    def test_s01_raw_allocations_and_crisis_metrics(self):
        state = self.run_request()
        self.assertEqual(set(state["allocations"]), {"hrp", "nco", "min_var", "equal_weight"})
        for weights in state["allocations"].values():
            self.assertEqual(len(weights), 20)
            self.assertGreaterEqual(min(weights.values()), 0)
            self.assertAlmostEqual(sum(weights.values()), 1)
        self.assertAlmostEqual(state["stress"]["2008"]["equal_weight"]["loss"], 0.3613413829491059)
        self.assertAlmostEqual(state["stress"]["2020"]["equal_weight"]["loss"], 0.25180653337557446)

    def test_s02_rmt_trace(self):
        state = self.run_request(variant="rmt")
        self.assertEqual(len(state["allocations"]), 4)
        self.assertEqual(state["trace"][0]["output"]["variant"], "rmt")

    def test_s03_earliest_universe(self):
        date = min(self.snapshot["monthly"])
        state = self.run_request(as_of=date)
        expected = self.snapshot["monthly"][date]["tickers"]
        self.assertEqual(len(expected), 16)
        for weights in state["allocations"].values():
            self.assertEqual(set(weights), set(expected))

    def test_s04_subset_tree(self):
        tickers = ["SPY", "SHY", "GLD"]
        state = self.run_request(tickers=tickers)
        explanation = state["explanation"]
        self.assertEqual(set(explanation["labels"]), set(tickers))
        self.assertEqual(set(explanation["clusters"]), set(tickers))
        self.assertTrue(is_valid_linkage(np.array(explanation["linkage"])))

    def test_s05_pause(self):
        state = self.run_request()
        self.assertEqual(state["status"], "review")
        self.assertEqual(state["eligible"], ["equal_weight"])
        self.assertIn("__interrupt__", state)

    def test_s06_approve(self):
        self.run_request()
        state = self.graph.invoke(Command(resume=["equal_weight"]), config=self.config)
        self.assertEqual(state["status"], "approved")
        self.assertEqual(state["approved"], ["equal_weight"])
        self.assertEqual(state["trace"][-1]["agent"], "Human review")

    def test_s07_decline(self):
        self.run_request()
        state = self.graph.invoke(Command(resume=[]), config=self.config)
        self.assertEqual(state["status"], "declined")
        self.assertEqual(state["approved"], [])

    def test_s08_unknown_ticker(self):
        with self.assertRaises(ValueError):
            self.run_request(tickers=["SPY", "SHY", "INVALID"])

    def test_s09_veto_override(self):
        self.run_request()
        with self.assertRaises(ValueError):
            self.graph.invoke(Command(resume=["min_var"]), config=self.config)

    def test_s10_all_vetoed(self):
        state = self.run_request(limit=0)
        self.assertEqual(state["status"], "blocked")
        self.assertEqual(state["eligible"], [])
        self.assertNotIn("__interrupt__", state)


if __name__ == "__main__":
    unittest.main()
