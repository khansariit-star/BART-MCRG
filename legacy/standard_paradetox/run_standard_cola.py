
import os
import gc
import sys
import json
import time
import types
import hashlib
from pathlib import Path

import numpy as np
import torch

from fairseq import tasks
from fairseq.data.data_utils import collate_tokens
from fairseq.data.encoders.gpt2_bpe import GPT2BPE

ROOT = Path("/kaggle/working/BART_MCRG")
OUT = Path('/kaggle/working/completion/recent_baselines/standard_paradetox/official_evaluation')

BATCH_SIZE = 8

EXPECTED_HASH = (
    "83e4eeb52a3b76ce57c00f52d3da225c7"
    "e7dbcf7800f49b9a7abb4532138a35e"
)

def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)

def detok(x):
    return (
        x.replace(" .", ".")
         .replace(" ,", ",")
         .replace(" !", "!")
         .replace(" ?", "?")
         .replace(" )", ")")
         .replace("( ", "(")
    )

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

assert torch.cuda.is_available()

device = torch.device("cuda:0")

checkpoint = ROOT / "models/cola/checkpoint_best.pt"

assert sha256_file(checkpoint) == EXPECTED_HASH

print("Checkpoint hash verified.", flush=True)

print("Loading official checkpoint...", flush=True)

ck = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=False
)

args = ck["args"]

args.data = str(
    ROOT / "models/cola_data/cola-bin"
)

task = tasks.setup_task(args)
model = task.build_model(args)

result = model.load_state_dict(
    ck["model"],
    strict=True
)

assert not result.missing_keys
assert not result.unexpected_keys

del ck
gc.collect()

model = model.float().eval().to(device)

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

print("Strict model loading successful.", flush=True)

print("GPU:", torch.cuda.get_device_name(0), flush=True)

def score_batch(texts):

    tokens = [
        task.source_dictionary.encode_line(
            "<s> " + bpe.encode(t) + " </s>",
            append_eos=False,
            add_if_not_exist=False
        ).long()
        for t in texts
    ]

    batch = collate_tokens(
        tokens,
        pad_idx=1
    )[:, :512].to(device)

    with torch.inference_mode():

        logits, _ = model(
            batch,
            features_only=True,
            classification_head_name=
                "sentence_classification_head"
        )

        assert torch.isfinite(logits).all()

        scores = 1 - logits.argmax(dim=1)

    return scores.cpu().tolist()

# Phase 1: Verify historical scores
with open(
    OUT / "cola_verification_inputs.jsonl",
    encoding="utf-8"
) as f:
    reference = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

verification = []

for i in range(0, len(reference), BATCH_SIZE):

    group = reference[i:i+BATCH_SIZE]

    predictions = score_batch([
        x["output"] for x in group
    ])

    for row, prediction in zip(group, predictions):

        verification.append({
            "output": row["output"],
            "expected_FL": row["expected_FL"],
            "new_FL": prediction,
            "match": prediction == row["expected_FL"]
        })

mismatches = sum(
    not row["match"] for row in verification
)

agreement = 1 - mismatches / len(verification)

save_json(
    OUT / "cola_verification_results.json",
    verification
)

audit = {
    "checkpoint_sha256": EXPECTED_HASH,
    "strict_load": True,
    "torch": torch.__version__,
    "numpy": np.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "precision": "float32",
    "batch_size": BATCH_SIZE,
    "verification_samples": len(verification),
    "mismatches": mismatches,
    "agreement": agreement
}

save_json(
    OUT / "cola_verification_audit.json",
    audit
)

print("Verification samples:", len(verification), flush=True)
print("Mismatches:", mismatches, flush=True)
print("Agreement:", agreement, flush=True)

assert mismatches == 0, (
    "Historical FL reproduction failed. "
    "Inspect verification results before continuing."
)

print("COLA VERIFICATION PASSED", flush=True)

# Phase 2: Score remaining outputs
with open(OUT / "cola_pending_outputs.json") as f:
    pending = json.load(f)

checkpoint_file = OUT / "fresh_FL_scores.json"

if checkpoint_file.exists():

    with open(checkpoint_file) as f:
        completed = json.load(f)

else:
    completed = {}

assert set(completed).issubset(set(pending))
assert all(v in [0, 1] for v in completed.values())

remaining = [
    text for text in pending
    if text not in completed
]

start = time.perf_counter()

for i in range(0, len(remaining), BATCH_SIZE):

    group = remaining[i:i+BATCH_SIZE]

    scores = score_batch(group)

    completed.update(zip(group, scores))

    save_json(checkpoint_file, completed)

    if i % (BATCH_SIZE * 10) == 0:
        print(
            "FL progress:",
            len(completed), "/", len(pending),
            flush=True
        )

assert set(completed) == set(pending)

torch.cuda.synchronize()

audit["new_unique_scores"] = len(completed)
audit["elapsed_current_run_seconds"] = (
    time.perf_counter() - start
)
audit["complete"] = True

save_json(
    OUT / "cola_verification_audit.json",
    audit
)

print("Fresh FL scores:", len(completed), flush=True)
print("OFFICIAL COLA EVALUATION COMPLETED", flush=True)
