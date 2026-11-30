"""Tests for Technique 5: Corrective RAG (CRAG)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.techniques.corrective_rag import (
    CRAGState,
    _grade_document,
    _web_search,
    run_corrective_rag,
)


@pytest.fixture()
def relevant_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="yes")
    return llm


@pytest.fixture()
def irrelevant_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="no")
    return llm


class TestGradeDocument:
    def test_relevant_doc_returns_true(self, relevant_llm, sample_docs):
        assert _grade_document("NIM query", sample_docs[0], relevant_llm) is True

    def test_irrelevant_doc_returns_false(self, irrelevant_llm, sample_docs):
        assert _grade_document("NIM query", sample_docs[0], irrelevant_llm) is False

    def test_partial_yes_response_is_true(self, sample_docs):
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="yes, it is relevant")
        assert _grade_document("query", sample_docs[0], llm) is True

    def test_empty_response_returns_false(self, sample_docs):
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="")
        assert _grade_document("query", sample_docs[0], llm) is False


class TestWebSearch:
    def test_returns_empty_list_without_api_key(self, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        result = _web_search("NIM inference")
        assert result == []

    def test_returns_empty_list_on_exception(self):
        with patch(
            "langchain_community.tools.TavilySearchResults",
            side_effect=Exception("import error"),
        ):
            result = _web_search("query")
        assert result == []

    def test_logs_before_returning_empty_on_exception(self, monkeypatch, caplog):
        monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
        with patch(
            "langchain_community.tools.TavilySearchResults",
            side_effect=RuntimeError("tavily down"),
        ):
            with caplog.at_level("ERROR", logger="src.techniques.corrective_rag"):
                result = _web_search("query")
        assert result == []
        assert "Web search fallback failed" in caplog.text

    def test_returns_documents_when_tavily_available(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = [{"content": "NIM is fast.", "url": "https://nvidia.com"}]
        with patch("langchain_community.tools.TavilySearchResults", return_value=mock_tool):
            result = _web_search("NIM inference")
        assert len(result) == 1
        assert result[0].page_content == "NIM is fast."


class TestRunCorrectiveRag:
    def test_all_relevant_skips_web_search(self, mock_vector_store, sample_docs):
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="yes")] * 5 + [
            MagicMock(content="Final answer.")
        ]
        result = run_corrective_rag("What is NIM?", mock_vector_store, llm)
        assert result["used_web_search"] is False
        assert "retrieve" in result["steps"]
        assert "generate" in result["steps"]

    def test_no_relevant_triggers_web_fallback(self, mock_vector_store):
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="no")] * 5 + [MagicMock(content="Answer.")]
        with patch("src.techniques.corrective_rag._web_search", return_value=[]):
            result = run_corrective_rag(
                "obscure query", mock_vector_store, llm, relevance_threshold=0.5
            )
        assert "web_search_fallback" in result["steps"]

    def test_web_search_returns_docs_used(self, mock_vector_store):
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="no")] * 5 + [MagicMock(content="Web answer.")]
        web_doc = Document(page_content="web result", metadata={"source": "web"})
        with patch("src.techniques.corrective_rag._web_search", return_value=[web_doc]):
            result = run_corrective_rag("query", mock_vector_store, llm, relevance_threshold=0.5)
        assert result["used_web_search"] is True

    def test_relevance_ratio_in_result(self, mock_vector_store):
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="yes")] * 5 + [MagicMock(content="Answer.")]
        result = run_corrective_rag("query", mock_vector_store, llm)
        assert 0.0 <= result["relevance_ratio"] <= 1.0

    def test_answer_in_result(self, mock_vector_store):
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="yes")] * 5 + [
            MagicMock(content="Final answer.")
        ]
        result = run_corrective_rag("What is RAG?", mock_vector_store, llm)
        assert result["answer"] == "Final answer."

    def test_crag_state_dataclass(self):
        state = CRAGState(query="test")
        assert state.query == "test"
        assert state.used_web_search is False
        assert state.answer == ""


class TestBuildCragGraph:
    def test_builds_graph_with_langgraph(self, mock_vector_store, relevant_llm):
        mock_compiled = MagicMock()
        mock_graph = MagicMock()
        mock_graph.compile.return_value = mock_compiled

        with patch("langgraph.graph.StateGraph", return_value=mock_graph):
            with patch("langgraph.graph.END", "END"):
                from src.techniques.corrective_rag import build_crag_graph

                graph = build_crag_graph(mock_vector_store, relevant_llm)

        assert graph is mock_compiled

    def test_missing_langgraph_raises(self, mock_vector_store, relevant_llm):
        with patch.dict("sys.modules", {"langgraph": None, "langgraph.graph": None}):
            from src.techniques.corrective_rag import build_crag_graph

            with pytest.raises(ImportError, match="langgraph"):
                build_crag_graph(mock_vector_store, relevant_llm)

    def _initial_state(self, query: str) -> dict:
        return {"query": query, "documents": [], "graded": [], "used_web": False, "answer": ""}

    def test_graph_runs_generate_path_when_docs_relevant(self, sample_docs):
        from src.techniques.corrective_rag import build_crag_graph

        vector_store = MagicMock()
        vector_store.similarity_search.return_value = sample_docs[:2]

        llm = MagicMock()
        llm.invoke.side_effect = [
            MagicMock(content="yes"),
            MagicMock(content="yes"),
            MagicMock(content="Grounded answer."),
        ]

        graph = build_crag_graph(vector_store, llm, top_k=2)
        result = graph.invoke(self._initial_state("what is NIM?"))

        assert result["answer"] == "Grounded answer."
        assert result["used_web"] is False
        assert result["documents"] == sample_docs[:2]
        assert all(ok for _, ok in result["graded"])

    def test_graph_runs_web_search_path_when_docs_irrelevant(self, sample_docs):
        from src.techniques.corrective_rag import build_crag_graph

        vector_store = MagicMock()
        vector_store.similarity_search.return_value = sample_docs[:2]

        llm = MagicMock()
        llm.invoke.side_effect = [
            MagicMock(content="no"),
            MagicMock(content="no"),
            MagicMock(content="Web-grounded answer."),
        ]

        web_doc = Document(page_content="fresh web result", metadata={"source": "web"})
        graph = build_crag_graph(vector_store, llm, top_k=2)
        with patch("src.techniques.corrective_rag._web_search", return_value=[web_doc]):
            result = graph.invoke(self._initial_state("obscure query"))

        assert result["answer"] == "Web-grounded answer."
        assert result["used_web"] is True
        assert result["documents"] == [web_doc]


class TestCragGraphWebFallback:
    """Runs the real compiled LangGraph (no network): web results must reach generation."""

    @staticmethod
    def _llm(grades):
        from unittest.mock import MagicMock

        seen = {"prompts": []}
        grade_iter = iter(grades)

        def invoke(prompt):
            resp = MagicMock()
            if prompt.strip().endswith("Answer with exactly one word: yes or no."):
                resp.content = next(grade_iter)
            else:
                seen["prompts"].append(prompt)
                resp.content = "answer"
            return resp

        llm = MagicMock()
        llm.invoke.side_effect = invoke
        return llm, seen

    @staticmethod
    def _store(n):
        from unittest.mock import MagicMock

        store = MagicMock()
        store.similarity_search.return_value = [
            Document(page_content=f"local-{i}", metadata={"source": f"l{i}"}) for i in range(n)
        ]
        return store

    def test_web_docs_replace_stale_relevant_docs(self, monkeypatch):
        from src.techniques import corrective_rag as mod

        web = [Document(page_content="web-result", metadata={"source": "w"})]
        monkeypatch.setattr(mod, "_web_search", lambda q: web)
        llm, seen = self._llm(["yes", "no", "no", "no"])  # ratio 0.25 < 0.5 -> web search

        out = mod.build_crag_graph(self._store(4), llm).invoke({"query": "q"})

        assert out["used_web"] is True
        assert "web-result" in seen["prompts"][-1]
        assert "local-0" not in seen["prompts"][-1]

    def test_used_web_false_when_search_returns_nothing(self, monkeypatch):
        from src.techniques import corrective_rag as mod

        monkeypatch.setattr(mod, "_web_search", lambda q: [])
        llm, _ = self._llm(["no", "no"])

        out = mod.build_crag_graph(self._store(2), llm).invoke({"query": "q"})

        assert out["used_web"] is False
