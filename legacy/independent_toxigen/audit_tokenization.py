
import json
import types
from pathlib import Path
from fairseq.data import Dictionary
from fairseq.data.encoders.gpt2_bpe import GPT2BPE

ROOT = Path("/kaggle/working/BART_MCRG")
OFF = Path(
    "/kaggle/working/completion/"
    "independent_test/official_evaluation"
)

dictionary = Dictionary.load(
    str(ROOT / "models/cola_data/cola-bin/input0/dict.txt")
)

bpe = GPT2BPE(
    types.SimpleNamespace(
        gpt2_encoder_json=str(
            ROOT / "models/gpt2_bpe/encoder.json"
        ),
        gpt2_vocab_bpe=str(
            ROOT / "models/gpt2_bpe/vocab.bpe"
        )
    )
)

texts = json.loads(
    (OFF / "cola_pending_outputs.json").read_text()
)

expected = json.loads(
    (OFF / "hf_token_ids.json").read_text()
)

assert len(texts) == len(expected)

mismatches = []

max_tokens = 0

for i, (text, reference) in enumerate(
    zip(texts, expected)
):

    ids = dictionary.encode_line(
        "<s> " + bpe.encode(text) + " </s>",
        append_eos=False,
        add_if_not_exist=False
    ).long().tolist()

    max_tokens = max(max_tokens, len(ids))

    if ids != reference:
        mismatches.append(i)

audit = {
    "unique_outputs": len(texts),
    "tokenization_mismatches": len(mismatches),
    "mismatch_indices": mismatches,
    "max_tokens": max_tokens,
    "truncation_required": max_tokens > 512
}

(OFF / "new_tokenization_audit.json").write_text(
    json.dumps(audit, indent=2)
)

print(json.dumps(audit, indent=2))

assert not mismatches
