from .s3tokenizer import (
    S3_SR,
    S3_HOP,
    S3_TOKEN_HOP,
    S3_TOKEN_RATE,
    SPEECH_VOCAB_SIZE,
    S3Tokenizer,
)


SOS = SPEECH_VOCAB_SIZE
EOS = SPEECH_VOCAB_SIZE + 1



def drop_invalid_tokens(x):
    """Drop SoS, EoS, and any id outside the speech vocabulary.

    T3 samples from ``speech_tokens_dict_size`` = 8194 classes, but S3Gen's
    ``nn.Embedding`` only has ``SPEECH_VOCAB_SIZE`` = 6561 rows. The slice
    below removes SoS/EoS but not ids in [6563, 8193], and those reach S3Gen as
    an out-of-range index. On CUDA that is a ``device-side assert``
    (``srcIndex < srcSelectDimSize``) which poisons the context, so every later
    generation in the process fails too. Rare (~1 in 900 generations) and
    data-dependent, hence easy to miss in a short run.
    """
    assert len(x.shape) == 1 or (len(x.shape) == 2 and x.shape[0] == 1), "only batch size of one allowed for now"
    if SOS in x:
        s = (x == SOS).nonzero(as_tuple=True)[0].squeeze(0) + 1
    else:
        s = 0

    if EOS in x:
        e = (x == EOS).nonzero(as_tuple=True)[0].squeeze(0)
    else:
        e = None

    x = x[s: e]
    return x[x < SPEECH_VOCAB_SIZE]


def _demo():
    """Self-check: no id may survive at or above SPEECH_VOCAB_SIZE."""
    import torch

    sos, eos = SPEECH_VOCAB_SIZE, SPEECH_VOCAB_SIZE + 1
    # 7000 is a valid T3 class (< 8194) but not an S3Gen input.
    x = torch.tensor([sos, 5, 7000, 6, eos])
    out = drop_invalid_tokens(x).tolist()
    assert out == [5, 6], out
    # A clean sequence is untouched.
    assert drop_invalid_tokens(torch.tensor([sos, 1, 2, eos])).tolist() == [1, 2]
    assert drop_invalid_tokens(torch.tensor([1, 2])).tolist() == [1, 2]
    print("drop_invalid_tokens: ok")


if __name__ == "__main__":
    _demo()
