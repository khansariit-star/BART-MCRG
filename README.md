# BART-MCRG

Research code for BART-Based Multi-Candidate Reranking and Grammatical Refinement for Text Detoxification.

This release candidate preserves the frozen selection policy and recorded experimental scores. The generator is not retrained. Four BART beams are scored for toxicity, similarity and acceptability; a semantic floor and lexical penalties guide selection, followed by conditional T5 correction.

## Reproduce aggregate results

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_tables.py
```

This reaggregates 6,490 recorded scores (11 method/dataset combinations), not fresh inference. The 650-source set is nested in the 671-source set. The data folder contains identifiers and numerical scores only; raw text and outputs are withheld pending redistribution review. Joint is the mean of per-source products.

## Neural inference

`src/pipeline.py` is a path-adapted copy of the archived pipeline; the adaptation has not been GPU tested. Install inference dependencies separately. Download the pinned models in `configs/model_sources.json` into matching subfolders of `models/`; also obtain `s-nlp/bart-base-detox` revision `c1d588a40fbf320594b16f53cc99bfdf9cd8aa40` into `models/bart`. Use `BART_MCRG_MODEL_DIR` to override that directory. Original stage scripts in `src/` require their historical data and directory layout; legacy evaluator scripts retain Kaggle paths and require official evaluator assets and a separate fairseq environment.

## Evidence and limitations

Standard ParaDetox Joint: 0.724812; filtered ParaDetox: 0.724368; ToxiGen: 0.697526. The standard gain over BART is significant after Holm correction; the gains over XDetox and reranking alone are not. Recorded paired tests and cost measurements are in `results/`. Full clean-environment inference, raw-output redistribution, and human evaluation are not certified by this package.

## Before public release

Confirm ownership and upstream licenses, select a code license, document lawful dataset retrieval and source mapping, supply permitted per-example outputs, test GPU inference and official evaluation, and archive a tagged version with Zenodo. No DOI or publication is claimed. No weights or private annotations are included. Research datasets may contain offensive language.
