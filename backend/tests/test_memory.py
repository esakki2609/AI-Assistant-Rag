from langchain_core.messages import AIMessage, HumanMessage

from app.generation.answer import search_query
from app.generation.prompt import build_messages
from tests.test_generation import LEAVE

HISTORY = [
    {"role": "user", "content": "How many sick leaves do I get?"},
    {"role": "assistant", "content": "You get 10 days of sick leave per year [2]."},
]


def test_follow_up_search_includes_previous_question():
    query = search_query("Can I carry them forward?", HISTORY)

    assert query == "How many sick leaves do I get?\nCan I carry them forward?"


def test_first_question_is_searched_as_is():
    assert search_query("How many sick leaves?", []) == "How many sick leaves?"


def test_prompt_contains_history_between_rules_and_new_question():
    messages = build_messages("Can I carry them forward?", [LEAVE], HISTORY)

    # system rules, old question, old answer, new question with sources
    assert [type(m) for m in messages[1:]] == [HumanMessage, AIMessage, HumanMessage]
    assert messages[1].content == "How many sick leaves do I get?"
    assert messages[-1].content.endswith("Question: Can I carry them forward?")


def test_old_citation_numbers_are_removed_from_previous_answers():
    messages = build_messages("Can I carry them forward?", [LEAVE], HISTORY)

    # "[2]" pointed to the OLD answer's sources; it would be misleading now.
    assert "[2]" not in messages[2].content
