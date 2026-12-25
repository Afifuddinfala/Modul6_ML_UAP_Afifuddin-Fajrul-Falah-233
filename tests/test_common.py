from src.common import GRU_LEN, LABELS, BiGRU, clean, encode_gru


def test_clean():
    assert clean("Visit http://a.com   NOW") == "visit url now"


def test_model_output():
    ids = encode_gru(["you are nice", ""], {"you": 2})
    assert ids.shape == (2, GRU_LEN)
    assert BiGRU(10)(ids).shape == (2, len(LABELS))