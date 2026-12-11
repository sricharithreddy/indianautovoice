from voiceq.llm import early_fields


def test_early_fields_waits_for_closed_say():
    assert early_fields('{"emotion": "warm", "lang": "hi-IN", "say": "कब तक') is None
    out = early_fields('{"emotion": "cheerful", "lang": "hi-IN", "say": "कब तक \\"Creta\\" लेनी है?", "end_')
    assert out == {"say": 'कब तक "Creta" लेनी है?', "emotion": "cheerful", "lang": "hi-IN"}


def test_early_fields_without_emotion():
    assert early_fields('{"say": "ok", ') == {"say": "ok"}
