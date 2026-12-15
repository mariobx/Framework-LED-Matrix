import time
from typing import Set

import nltk
from nltk.corpus import words

from framework_led_matrix.core.led_commands import (
    log,
    reset_modules,
    start_animation,
    stop_animation,
)
from framework_led_matrix.utils.text_rendering import draw_text_vertical


def ensure_nltk_words() -> bool:
    """Ensure the NLTK 'words' corpus is downloaded without side effects at import time."""
    try:
        nltk.data.find("corpora/words")
        return True
    except (LookupError, AttributeError):
        log("NLTK 'words' corpus not found. Downloading...")
        return bool(nltk.download("words", quiet=True))


def draw_anagram_on_matrix(
    word: str,
    which: str = "both",
    animate: bool = True,
) -> None:
    """Draw all dictionary anagrams of ``word`` on the LED matrix."""
    log(f"draw_anagram_on_matrix: start word='{word}' which={which}")
    normalized = word.strip() if isinstance(word, str) else ""
    if not normalized:
        log("draw_anagram_on_matrix: empty word provided, skipping")
        return

    ensure_nltk_words()
    ana_set = anagrams(normalized)
    ana_set.add(normalized.lower())
    ana_lst = sorted(ana_set)
    log(f"draw_anagram_on_matrix: will render {len(ana_lst)} strings: {ana_lst}")
    for w in ana_lst:
        log(f"draw_anagram_on_matrix: rendering '{w}' on matrix (vertical)")
        draw_text_vertical(w, which=which)
        log(f"draw_anagram_on_matrix: rendered '{w}', toggling animation briefly")
        stop_animation()
        time.sleep(2)
        if animate:
            start_animation()
        else:
            stop_animation()
        time.sleep(5)
    log("draw_anagram_on_matrix: finished rendering all anagrams, resetting modules")
    reset_modules()


def anagrams(word: str) -> Set[str]:
    """Return case-insensitive dictionary anagrams for ``word``."""
    log(f"anagrams: finding anagrams for '{word}'")
    if not isinstance(word, str):
        return set()
    normalized = word.strip().lower()
    if not normalized:
        log("anagrams: empty word provided, returning empty set")
        return set()

    word_sorted = sorted(normalized)
    word_len = len(normalized)
    try:
        corpus_words = words.words()
    except LookupError:
        ensure_nltk_words()
        corpus_words = words.words()

    result = {
        w.lower()
        for w in corpus_words
        if len(w) == word_len and sorted(w.lower()) == word_sorted
    }
    log(f"anagrams: found {len(result)} candidates")
    return result
