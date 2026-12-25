# Copyright 2026 XYZ AI Lab and contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared boxed-answer exact-match verifier."""

from __future__ import annotations

import pytest

from recipe.common.boxed_verifier import BoxedAnswerVerifier


def _score(label: str, answer: str) -> float:
    verifier = BoxedAnswerVerifier()
    return verifier.score(label, verifier.extract_answer(rf"The answer is \boxed{{{answer}}}."))


@pytest.mark.parametrize(
    ("label", "answer"),
    [
        ("-40", "40"),
        ("1989", "-1989"),
        ("-0.5", "0.5"),
        ("-.5", ".5"),
        ("-$40", "$40"),
        ("-40 degrees", "40 degrees"),
        ("(3, -4)", "(3, 4)"),
        ("x=-4", "x=4"),
    ],
)
def test_sign_of_a_number_matters(label: str, answer: str) -> None:
    assert _score(label, answer) == 0.0


@pytest.mark.parametrize(
    ("label", "answer"),
    [
        ("-40", "-40"),
        ("-40", "\u221240"),
        ("-40", "- 40"),
        ("(3, -4)", "3,-4"),
        ("well-known", "well known"),
        ("2019-2020", "2019 2020"),
        ("2019-2020", "2019 - 2020"),
        ("2019-2020", "2019 \u2013 2020"),
        ("COVID-19", "covid 19"),
    ],
)
def test_equivalent_answers_still_match(label: str, answer: str) -> None:
    assert _score(label, answer) == 1.0
