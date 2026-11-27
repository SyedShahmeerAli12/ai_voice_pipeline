"""Fast unit tests for the text handling around STT and the LLM."""

from voice_pipeline.llm import clean_for_speech, speakable_chunks
from voice_pipeline.speech import ends_sentence, is_backchannel, remove_repetitions


def chunks(text: str) -> list[str]:
    return list(speakable_chunks(iter(text)))  # one character per "token"


def test_first_chunk_breaks_at_comma():
    assert chunks("Of course my friend, Lahore is sunny today. It is warm.") == [
        "Of course my friend,",
        "Lahore is sunny today.",
        "It is warm.",
    ]


def test_tiny_first_clause_merges():
    # under 12 characters: too short to be worth a separate TTS call
    assert chunks("Sure thing, it is sunny.") == ["Sure thing, it is sunny."]


def test_first_chunk_breaks_at_dash():
    assert chunks("I'm your friendly assistant—just call me Assistant.")[0] == "I'm your friendly assistant—"


def test_long_first_chunk_is_capped():
    first = chunks("Photosynthesis is the process by which green plants and some other organisms make food.")[0]
    assert len(first) <= 60


def test_short_sentences_merge():
    assert chunks("Okay. That works for me.") == ["Okay. That works for me."]


def test_repetition_loop_removed():
    text = "Please tell me what's going on I don't know what to say. I don't know what to say. I don't know"
    assert remove_repetitions(text) == "Please tell me what's going on I don't know what to say."


def test_distinct_sentences_kept():
    assert remove_repetitions("Hello how are you? I am fine.") == "Hello how are you? I am fine."


def test_backchannel_words():
    for word in ("Yeah.", "mm hmm", "Okay!", "uh-huh", ""):
        assert is_backchannel(word), word
    assert not is_backchannel("Wait, stop.")


def test_sentence_end_detection():
    assert ends_sentence("What's your name?")
    assert not ends_sentence("My number is")


def test_clean_for_speech():
    assert clean_for_speech("**Bold** and [a link](http://x.y) now") == "Bold and a link now"
