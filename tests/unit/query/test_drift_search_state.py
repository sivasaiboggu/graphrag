# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Non-string follow-ups from the model must not crash DRIFT search."""

import logging

import pytest
from graphrag.query.structured_search.drift_search.action import DriftAction
from graphrag.query.structured_search.drift_search.state import QueryState


def test_add_all_follow_ups_skips_non_string_items(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = QueryState()
    parent = DriftAction(query="parent question")
    state.add_action(parent)

    with caplog.at_level(logging.WARNING):
        state.add_all_follow_ups(
            parent,
            ["a valid follow-up question", 2023, DriftAction(query="another question")],  # type: ignore[list-item]
        )

    incomplete = state.find_incomplete_actions()
    assert [action.query for action in incomplete] == [
        "parent question",
        "a valid follow-up question",
        "another question",
    ]
    assert "Follow-up action is not a string" in caplog.text
