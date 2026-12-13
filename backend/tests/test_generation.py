import uuid

import chromadb
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.core.config import Settings
from app.generation.answer import answer_question, extract_citations
from app.generation.prompt import NOT_FOUND_ANSWER, SYSTEM_PROMPT, build_messages
from app.retrieval.retriever import RetrievedChunk
from app.vectorstore import get_collection, replace_source_chunks

FAKE_EMBEDDINGS = DeterministicFakeEmbedding(size=16)

LEAVE = RetrievedChunk(
    text="Leave Policy > 3. How to Apply\nApply 2 weeks in advance.",
    source="02-leave-policy.pdf",
    page=2,
    section="3. How to Apply",
    score=0.82,
)
MATRIX = RetrievedChunk(
    text="Approval Matrix > Leave Approvals\nManager, then HR.",
    source="04-approval-matrix.md",
    page=None,
    section="Leave Approvals",
    score=0.77,
)


def test_prompt_numbers_sources_and_keeps_rules_separate():
    system, user = build_messages("When do I apply?", [LEAVE, MATRIX])

    assert system.content == SYSTEM_PROMPT
    assert "[1] Leave Policy > 3. How to Apply (02-leave-policy.pdf, page 2)" in user.content
    assert "[2] Approval Matrix > Leave Approvals (04-approval-matrix.md)" in user.content
    assert user.content.endswith("Question: When do I apply?")


def test_citations_map_numbers_to_chunks_and_ignore_invalid_ones():
    answer = "Apply 2 weeks ahead [1]. Manager then HR approve [2][1]. See also [7]."

    citations = extract_citations(answer, [LEAVE, MATRIX])

    assert [(c.number, c.source, c.page) for c in citations] == [
        (1, "02-leave-policy.pdf", 2),
        (2, "04-approval-matrix.md", None),
    ]  # [1] counted once; [7] doesn't exist, so it is ignored


def _collection_with_one_chunk():
    settings = Settings(chroma_collection=f"test-{uuid.uuid4().hex[:8]}", embedding_model="fake")
    collection = get_collection(chromadb.EphemeralClient(), settings)
    doc = Document(
        page_content=LEAVE.text,
        metadata={"source": LEAVE.source, "chunk_index": 0, "page": 2, "section": LEAVE.section},
    )
    replace_source_chunks(collection, LEAVE.source, [doc], FAKE_EMBEDDINGS, batch_size=10)
    return collection


def test_answer_question_returns_llm_answer_with_citations():
    # A fake LLM returns a fixed reply: no API call, so the test is fast, free and repeatable.
    llm = FakeListChatModel(responses=["Apply at least 2 weeks in advance [1]."])

    result = answer_question(
        "When do I apply?",
        collection=_collection_with_one_chunk(),
        embeddings=FAKE_EMBEDDINGS,
        llm=llm,
        top_k=3,
    )

    assert result.answer == "Apply at least 2 weeks in advance [1]."
    assert [c.source for c in result.citations] == ["02-leave-policy.pdf"]


def test_no_chunks_means_not_found_without_calling_the_llm():
    llm = FakeListChatModel(responses=[])  # would raise if it were called

    result = answer_question(
        "Anything?",
        collection=_collection_with_one_chunk(),
        embeddings=FAKE_EMBEDDINGS,
        llm=llm,
        top_k=3,
        sources=["file-that-does-not-exist.pdf"],
    )

    assert result.answer == NOT_FOUND_ANSWER
    assert result.citations == []


def test_chunks_below_min_score_mean_not_found_without_llm_call():
    llm = FakeListChatModel(responses=[])  # would raise if it were called

    # Fake vectors for different texts are unrelated (score far below 0.99).
    result = answer_question(
        "What is the capital of France?",
        collection=_collection_with_one_chunk(),
        embeddings=FAKE_EMBEDDINGS,
        llm=llm,
        top_k=3,
        min_score=0.99,
    )

    assert result.answer == NOT_FOUND_ANSWER
    assert (result.found, result.grounded) == (False, False)


def test_answer_without_citations_is_flagged_as_not_grounded():
    llm = FakeListChatModel(responses=["You get 12 days."])  # no [n] citation

    result = answer_question(
        "When do I apply?",
        collection=_collection_with_one_chunk(),
        embeddings=FAKE_EMBEDDINGS,
        llm=llm,
        top_k=3,
    )

    assert (result.found, result.grounded) == (True, False)


def test_llm_saying_not_found_is_marked_not_found():
    llm = FakeListChatModel(responses=[NOT_FOUND_ANSWER])

    result = answer_question(
        "What is the dress code?",
        collection=_collection_with_one_chunk(),
        embeddings=FAKE_EMBEDDINGS,
        llm=llm,
        top_k=3,
    )

    assert result.found is False


def test_quota_error_gets_a_clear_message():
    from app.generation.answer import LLM_ERROR_MESSAGE, QUOTA_ERROR_MESSAGE, _user_message

    assert _user_message(Exception("429 RESOURCE_EXHAUSTED")) == QUOTA_ERROR_MESSAGE
    assert _user_message(TimeoutError("read timed out")) == LLM_ERROR_MESSAGE
