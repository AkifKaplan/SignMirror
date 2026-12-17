"""Öğretici modülü testleri."""

from __future__ import annotations

from modules.tutorial import (
    MAX_SIGN_HINT_LEVEL,
    MODE_READ,
    MODE_SIGN,
    WORD_BANK,
    TutorialEngine,
    answers_match,
)


def test_word_bank_only_supported_letters():
    engine = TutorialEngine(seed=1)
    for level, words in WORD_BANK.items():
        assert engine.word_bank[level] == list(words)


def test_answers_match_turkish_equivalents():
    assert answers_match("köpek", "KÖPEK")
    assert answers_match("kopek", "KÖPEK")  # Ö ile O aynı işaret
    assert answers_match("çiçek", "CICEK")
    assert not answers_match("kedi", "KEDİM")
    assert not answers_match("", "EV")


def test_read_mode_flow_and_hints():
    engine = TutorialEngine(seed=3)
    ch = engine.new_challenge(MODE_READ, word="kedi")
    assert ch.word == "KEDİ"
    assert ch.masked_word() == "_ _ _ _"
    assert ch.reveal_next_letter() == 0
    assert ch.masked_word() == "K _ _ _"
    assert not ch.check_answer("KEDA")
    assert ch.compare_letters("KEDA") == [True, True, True, False]
    assert ch.check_answer("kedi")
    pts = engine.complete_current()
    assert pts == 40 - 4 - 2
    assert engine.stats.solved == 1 and engine.stats.streak == 1


def test_sign_mode_hint_levels_and_skip():
    engine = TutorialEngine(seed=5)
    ch = engine.new_challenge(MODE_SIGN, difficulty="orta")
    assert ch.word in WORD_BANK["orta"]
    for _ in range(5):
        ch.escalate_sign_hint(0)
    assert ch.sign_hint_level(0) == MAX_SIGN_HINT_LEVEL
    assert ch.hints_used == MAX_SIGN_HINT_LEVEL
    engine.new_challenge(MODE_SIGN, difficulty="kolay")  # öncekini atlar
    assert engine.stats.skipped == 1 and engine.stats.streak == 0
