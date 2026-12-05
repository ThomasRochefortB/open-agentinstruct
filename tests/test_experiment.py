import pytest

from open_agentinstruct.experiment import (
    ensure_disjoint,
    split_rows,
    tokenize_conversation,
)


def row(question, source):
    return {
        "metadata": {"source": source},
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "answer"},
        ],
    }


def test_pdf_splits_are_grouped_and_shared_prompts_are_rejected():
    rows = [row("q1", "one.pdf"), row("q2", "one.pdf"), row("q3", "two.pdf")]
    train, test = split_rows(rows, 0.5, 42)
    assert {row["metadata"]["source"] for row in train}.isdisjoint(
        row["metadata"]["source"] for row in test
    )
    with pytest.raises(ValueError, match="share"):
        ensure_disjoint(
            [row("Same question", "a.pdf")], [row("same  question", "b.pdf")], None
        )


def test_tokenization_only_supervises_assistant_content():
    class Tokenizer:
        bos_token_id = 1
        eos_token_id = 2

        @staticmethod
        def encode(text, *, add_special_tokens):
            return list(text.encode())

    ids, labels = tokenize_conversation(
        row("question", "a.pdf")["messages"], Tokenizer()
    )
    assert ids[0] == 1 and labels[0] == -100
    assert [value for value in labels if value != -100] == [*b"answer\n", 2]
