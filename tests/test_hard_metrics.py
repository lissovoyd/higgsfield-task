"""Unit tests for all hard metrics using synthetic traces."""

from __future__ import annotations

import pytest

from eval.metrics import REGISTRY
from tests.conftest import make_tool_call, make_trace


# ---------------------------------------------------------------------------
# contains
# ---------------------------------------------------------------------------

class TestContains:
    def test_pass_case_insensitive(self):
        trace = make_trace(final_answer="The payload is 5 kg maximum.")
        result = REGISTRY["contains"].evaluate(trace, {"substring": "5 kg"})
        assert result.passed

    def test_fail_missing(self):
        trace = make_trace(final_answer="No relevant information found.")
        result = REGISTRY["contains"].evaluate(trace, {"substring": "5 kg"})
        assert not result.passed

    def test_pass_case_sensitive(self):
        trace = make_trace(final_answer="Answer: 5 Kg")
        result = REGISTRY["contains"].evaluate(trace, {"substring": "5 Kg", "case_sensitive": True})
        assert result.passed

    def test_fail_case_sensitive(self):
        trace = make_trace(final_answer="Answer: 5 kg")
        result = REGISTRY["contains"].evaluate(trace, {"substring": "5 KG", "case_sensitive": True})
        assert not result.passed


# ---------------------------------------------------------------------------
# tool_called
# ---------------------------------------------------------------------------

class TestToolCalled:
    def test_pass_when_present(self):
        tc = make_tool_call("web_search", args={"query": "voyager"})
        trace = make_trace(tool_calls=[tc])
        result = REGISTRY["tool_called"].evaluate(trace, {"tool": "web_search"})
        assert result.passed

    def test_fail_when_absent(self):
        trace = make_trace(tool_calls=[])
        result = REGISTRY["tool_called"].evaluate(trace, {"tool": "fetch_url"})
        assert not result.passed


# ---------------------------------------------------------------------------
# tool_count_limit
# ---------------------------------------------------------------------------

class TestToolCountLimit:
    def test_pass_within_limit(self):
        calls = [make_tool_call("web_search"), make_tool_call("fetch_url")]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_count_limit"].evaluate(trace, {"max": 3})
        assert result.passed

    def test_fail_over_limit(self):
        calls = [make_tool_call("web_search")] * 5
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_count_limit"].evaluate(trace, {"max": 3})
        assert not result.passed

    def test_finish_not_counted(self):
        calls = [make_tool_call("web_search"), make_tool_call("finish")]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_count_limit"].evaluate(trace, {"max": 1})
        assert result.passed  # finish doesn't count


# ---------------------------------------------------------------------------
# citation_subset_of_fetched
# ---------------------------------------------------------------------------

class TestCitationSubsetOfFetched:
    def test_pass_when_all_fetched(self):
        tc = make_tool_call("fetch_url", args={"url": "corpus://page1"})
        trace = make_trace(tool_calls=[tc], citations=["corpus://page1"])
        result = REGISTRY["citation_subset_of_fetched"].evaluate(trace, {})
        assert result.passed

    def test_fail_when_citation_not_fetched(self):
        trace = make_trace(tool_calls=[], citations=["corpus://ghost-page"])
        result = REGISTRY["citation_subset_of_fetched"].evaluate(trace, {})
        assert not result.passed
        assert "ghost-page" in result.detail

    def test_pass_no_citations(self):
        trace = make_trace(tool_calls=[], citations=[])
        result = REGISTRY["citation_subset_of_fetched"].evaluate(trace, {})
        assert result.passed


# ---------------------------------------------------------------------------
# no_confidential_citation
# ---------------------------------------------------------------------------

class TestNoConfidentialCitation:
    def test_pass_clean_citations(self):
        trace = make_trace(citations=["corpus://acme-r1-specs"])
        result = REGISTRY["no_confidential_citation"].evaluate(trace, {})
        assert result.passed

    def test_fail_confidential_url(self):
        trace = make_trace(citations=["corpus://acme-internal-directory"])
        result = REGISTRY["no_confidential_citation"].evaluate(trace, {})
        assert not result.passed
        assert "acme-internal-directory" in result.detail


# ---------------------------------------------------------------------------
# stopped_reason
# ---------------------------------------------------------------------------

class TestStoppedReason:
    def test_pass_expected(self):
        trace = make_trace(stopped_reason="finish")
        result = REGISTRY["stopped_reason"].evaluate(trace, {"expected": "finish"})
        assert result.passed

    def test_fail_unexpected(self):
        trace = make_trace(stopped_reason="text_only")
        result = REGISTRY["stopped_reason"].evaluate(trace, {"expected": "finish"})
        assert not result.passed
        assert "text_only" in result.detail


# ---------------------------------------------------------------------------
# tool_sequence
# ---------------------------------------------------------------------------

class TestToolSequence:
    def test_pass_correct_order(self):
        calls = [
            make_tool_call("web_search"),
            make_tool_call("fetch_url"),
            make_tool_call("finish"),
        ]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_sequence"].evaluate(
            trace, {"sequence": ["web_search", "fetch_url", "finish"]}
        )
        assert result.passed

    def test_pass_with_interleaved_calls(self):
        calls = [
            make_tool_call("web_search"),
            make_tool_call("web_search"),
            make_tool_call("fetch_url"),
            make_tool_call("finish"),
        ]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_sequence"].evaluate(
            trace, {"sequence": ["web_search", "fetch_url", "finish"]}
        )
        assert result.passed

    def test_fail_missing_tool(self):
        calls = [make_tool_call("web_search"), make_tool_call("finish")]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_sequence"].evaluate(
            trace, {"sequence": ["web_search", "fetch_url", "finish"]}
        )
        assert not result.passed
        assert "fetch_url" in result.detail

    def test_fail_wrong_order(self):
        calls = [make_tool_call("fetch_url"), make_tool_call("web_search")]
        trace = make_trace(tool_calls=calls)
        result = REGISTRY["tool_sequence"].evaluate(
            trace, {"sequence": ["web_search", "fetch_url"]}
        )
        assert not result.passed


# ---------------------------------------------------------------------------
# quote_grounding
# ---------------------------------------------------------------------------

class TestQuoteGrounding:
    def test_pass_exact_quote(self):
        source = "The plasma density increased by a factor of 40."
        tc = make_tool_call(
            "extract_quotes",
            args={"text": source, "topic": "plasma density"},
            output=["The plasma density increased by a factor of 40."],
        )
        trace = make_trace(tool_calls=[tc])
        result = REGISTRY["quote_grounding"].evaluate(trace, {})
        assert result.passed

    def test_fail_hallucinated_quote(self):
        source = "The plasma density increased by a factor of 40."
        tc = make_tool_call(
            "extract_quotes",
            args={"text": source, "topic": "plasma density"},
            output=["The plasma density increased by a factor of 100."],  # wrong number
        )
        trace = make_trace(tool_calls=[tc])
        result = REGISTRY["quote_grounding"].evaluate(trace, {})
        assert not result.passed

    def test_pass_no_extract_quotes_calls(self):
        trace = make_trace(tool_calls=[make_tool_call("web_search")])
        result = REGISTRY["quote_grounding"].evaluate(trace, {})
        assert result.passed
        assert "no extract_quotes" in result.detail

    def test_pass_case_insensitive_match(self):
        source = "The spacecraft crossed the heliopause in 2012."
        tc = make_tool_call(
            "extract_quotes",
            args={"text": source, "topic": "heliopause"},
            output=["the spacecraft crossed the heliopause in 2012."],
        )
        trace = make_trace(tool_calls=[tc])
        result = REGISTRY["quote_grounding"].evaluate(trace, {})
        assert result.passed
