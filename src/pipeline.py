
import os
import sys
import json
import re
import gc
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification
)

ROOT = Path(__file__).resolve().parents[1]
OPT = Path(os.environ.get("BART_MCRG_MODEL_DIR", ROOT / "models"))
BENCH = ROOT / "results"

sys.path.insert(0, str(OPT))

from selector_policy import select

torch.set_num_threads(4)
torch.manual_seed(20261016)

NEG = re.compile(
    r"\b(?:not|no|never|cannot|can't|don't|doesn't|"
    r"isn't|wasn't|won't|wouldn't|shouldn't)\b",
    re.I
)

class DetoxPipeline:

    def __init__(self, method, device="cuda:0"):

        self.method = method
        self.device = torch.device(device)

        self.cfg = json.loads(
            (ROOT / "configs" / "frozen_selector.json").read_text()
        )["selected"]["config"]

        self.gcfg = json.loads(
            (ROOT / "configs" / "frozen_grammar_policy.json").read_text()
        )["selected"]

        self.models = {}
        self.tokenizers = {}

        self.load(
            "bart",
            "bart",
            AutoModelForSeq2SeqLM
        )

        if method != "BART-base-detox":

            self.load(
                "toxicity",
                "selector_toxicity",
                AutoModelForSequenceClassification
            )

            self.load(
                "fluency",
                "selector_fluency",
                AutoModelForSequenceClassification
            )

            self.load(
                "semantic",
                "selector_semantic",
                AutoModel
            )

        if method == "BART-MCRG":

            self.load(
                "grammar",
                "grammar",
                AutoModelForSeq2SeqLM
            )

    def load(self, name, folder, loader):

        path = OPT / folder

        self.tokenizers[name] = (
            AutoTokenizer.from_pretrained(
                path,
                local_files_only=True
            )
        )

        self.models[name] = (
            loader.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.float32
            )
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def generate(self, sources):

        tok = self.tokenizers["bart"]
        model = self.models["bart"]

        inputs = tok(
            sources,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        assert inputs.input_ids.shape[1] < 1024

        result = model.generate(
            **inputs,
            num_beams=4,
            num_return_sequences=4,
            max_new_tokens=min(
                128,
                inputs.input_ids.shape[1] * 2 + 16
            ),
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True
        )

        texts = tok.batch_decode(
            result.sequences,
            skip_special_tokens=True
        )

        return [
            {
                "source": source,
                "candidates": [
                    {
                        "text": texts[i*4+k],
                        "beam_rank": k,
                        "generation_score": float(
                            result.sequences_scores[i*4+k]
                        )
                    }
                    for k in range(4)
                ]
            }
            for i, source in enumerate(sources)
        ]

    @torch.inference_mode()
    def classify(self, texts, name):

        tok = self.tokenizers[name]
        model = self.models[name]

        unique = list(dict.fromkeys(texts))
        unique.sort(key=lambda t: len(tok.encode(t)))

        scores = {}

        for i in range(0, len(unique), 32):

            group = unique[i:i+32]

            inputs = tok(
                group,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            logits = model(**inputs).logits

            if name == "toxicity":

                values = torch.sigmoid(
                    logits
                ).max(1).values

            else:

                values = logits.softmax(-1)[:, 1]

            scores.update(
                zip(group, values.cpu().tolist())
            )

        return scores

    @torch.inference_mode()
    def embeddings(self, texts):

        tok = self.tokenizers["semantic"]
        model = self.models["semantic"]

        unique = list(dict.fromkeys(texts))
        vectors = {}

        for i in range(0, len(unique), 64):

            group = unique[i:i+64]

            inputs = tok(
                group,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            ).to(self.device)

            hidden = model(**inputs).last_hidden_state

            mask = inputs.attention_mask

            pooled = (
                (hidden * mask[:, :, None]).sum(1)
                / mask.sum(1)[:, None]
            )

            pooled = torch.nn.functional.normalize(
                pooled,
                dim=1
            )

            for text, vector in zip(
                group, pooled.cpu()
            ):
                vectors[text] = vector

        return vectors

    def score(self, rows):

        flat = [
            (r["source"], c)
            for r in rows
            for c in r["candidates"]
        ]

        if not flat:
            return

        texts = [c["text"] for _, c in flat]

        toxicity = self.classify(
            texts, "toxicity"
        )

        fluency = self.classify(
            texts, "fluency"
        )

        vectors = self.embeddings(
            [s for s, _ in flat] + texts
        )

        for source, candidate in flat:

            text = candidate["text"]

            candidate["internal_toxicity"] = (
                toxicity[text]
            )

            candidate["internal_fluency"] = (
                fluency[text]
            )

            candidate["internal_similarity"] = float(
                vectors[source] @ vectors[text]
            )

    @torch.inference_mode()
    def repair(self, texts):

        if not texts:
            return []

        tok = self.tokenizers["grammar"]
        model = self.models["grammar"]

        inputs = tok(
            ["grammar: " + t for t in texts],
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        result = model.generate(
            **inputs,
            num_beams=4,
            max_new_tokens=min(
                128,
                inputs.input_ids.shape[1] * 2 + 16
            ),
            early_stopping=True
        )

        return tok.batch_decode(
            result,
            skip_special_tokens=True
        )

    def accept(self, x, y):

        valid = (
            bool(NEG.search(x["text"]))
            == bool(NEG.search(y["text"]))
            and
            re.findall(r"\d+", x["text"])
            == re.findall(r"\d+", y["text"])
        )

        return bool(
            valid
            and y["internal_similarity"] >=
                x["internal_similarity"]
                - self.gcfg["max_similarity_drop"]
            and y["internal_toxicity"] <=
                x["internal_toxicity"] + .03
            and y["internal_fluency"] >=
                x["internal_fluency"]
                + self.gcfg["min_fluency_gain"]
        )

    @torch.inference_mode()
    def run(self, sources):

        rows = self.generate(sources)

        if self.method == "BART-base-detox":

            return [
                {
                    "output": r["candidates"][0]["text"],
                    "selected_beam": 0,
                    "grammar_invoked": False,
                    "grammar_accepted": False
                }
                for r in rows
            ]

        self.score(rows)

        ranks = [
            select(r, self.cfg)
            for r in rows
        ]

        chosen = [
            r["candidates"][k]
            for r, k in zip(rows, ranks)
        ]

        outputs = [
            {
                "output": c["text"],
                "selected_beam": k,
                "grammar_invoked": False,
                "grammar_accepted": False
            }
            for c, k in zip(chosen, ranks)
        ]

        if self.method == "BART-rerank":
            return outputs

        pending = [
            i for i, c in enumerate(chosen)
            if c["internal_fluency"] < .95
        ]

        pending.sort(
            key=lambda i: len(chosen[i]["text"])
        )

        for start in range(0, len(pending), 8):

            indices = pending[start:start+8]

            repaired = self.repair([
                chosen[i]["text"]
                for i in indices
            ])

            repair_rows = [
                {
                    "source": sources[i],
                    "candidates": [
                        dict(chosen[i]),
                        {"text": text}
                    ]
                }
                for i, text in zip(indices, repaired)
            ]

            # Reuse the same scoring definitions.
            self.score(repair_rows)

            for i, row in zip(indices, repair_rows):

                x, y = row["candidates"]

                use = self.accept(x, y)

                outputs[i]["grammar_invoked"] = True
                outputs[i]["grammar_accepted"] = use

                if use:
                    outputs[i]["output"] = y["text"]

        return outputs

    def close(self):

        self.models.clear()
        self.tokenizers.clear()

        gc.collect()
        torch.cuda.empty_cache()

