# SEVA: LLM-free detection of templated corpus poisoning in RAG

[![CI](https://github.com/Yeetl3r/SEVA/actions/workflows/ci.yml/badge.svg)](https://github.com/Yeetl3r/SEVA/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Problem and contribution

A RAG system that retrieves from a writable corpus is vulnerable to embedding-manifold corpus poisoning (Manifold-Aligned Poisoning / MAP, exemplified by the templated multi-passage PoisonedRAG attack family): an adversary injects passages aligned around a target query's embedding neighborhood so cosine retrieval ranks them into top-K context without modifying model weights. Existing defences need an LLM at inference time, multiply latency, or require cryptographic pre-registration of the corpus.

SEVA is a local detector with no LLM call and no external API. It uses one geometric signal, `cluster_coh`: for each document, the mean pairwise cosine similarity of its `K=5` nearest neighbours in the corpus embedding space. Passages injected for one target form a tight, mutually similar cluster, so their `cluster_coh` sits far above that of clean text. A document is flagged when `cluster_coh > tau`, with `tau` set non-oracle (no labelled poison, no knowledge of contamination density) from a 0.69% false-positive target. A query is flagged when at least 2 of its retrieved documents are flagged.

The paper also documents where this fails: host-anchored cloning, in which each injected passage imitates a different benign host, stays inside the clean `cluster_coh` band (see [Limits](#limits)).

Papers: `SEVA_tdsc.tex` (+ `SEVA_tdsc_supp.tex`) is the IEEE TDSC submission; `SEVA_arxiv.tex` is the extended version. [RESULTS.md](RESULTS.md) maps every table to its script and result file.

## Pipeline

```mermaid
flowchart LR
    C["Corpus (100k to 1M docs)"] --> E["bge-large-en-v1.5 embeddings (L2-normalised)"]
    E --> I["FAISS HNSW index (M=32, efConstruction=200)"]
    I --> K["cluster_coh per doc: mean pairwise cosine of 5 nearest neighbours"]
    K --> T{"cluster_coh > tau ?"}
    T -- yes --> Q["Quarantine"]
    T -- no --> R["Retrieval index"]
    U["Query"] --> R
    R --> G{"2 or more of the retrieved docs flagged?"}
    G -- yes --> Z["Query flagged"]
    G -- no --> A["Answer"]
```

`cluster_coh` is precomputed per document, so per-query cost is one query encode plus retrieval and a lookup.

## Results

All numbers use frozen, non-oracle calibration. The primary corpus is 100,000 deduplicated Security Stack Exchange documents, so clean and poison share a domain and a detector cannot exploit topic contrast. Sources are the committed JSON files named in [RESULTS.md](RESULTS.md).

| Measurement | Result | Source |
|---|---|---|
| Templated poison-evasion, in-domain, 3 seeds, 1 to 10% density | 0% (95% Wilson upper bound 0.0154% over 25,000 encounters) | `reproduction/result_hienc_ci.json` |
| Document false-positive rate, in-domain | 0.56% grand mean (9-cell grid, range 0.40–0.83%); 0.67% held-out hard gate (target 0.69%) | `results/in_domain/`, `reproduction/result_scale100k.json` |
| Cross-domain catch on released PoisonedRAG poison | 82% (NQ), 97% (HotpotQA), 98% (Security, black-box build) | `whitebox_attack_results/pr_xgate_*.json`, `whitebox_attack_results/cheap_must1_s042.json` |
| Encoder invariance (bge, e5, gte) | 0% evasion on all three | `reproduction/result_encoder_*.json` |
| Scale to 1,000,000 documents | 0% evasion, 0.70% FPR, 15.0 ms per query | `reproduction/result_1M.json` |
| End-to-end corruption of targets, templated attack | 22% undefended, 0% with the gate | `whitebox_attack_results/expA1_endtoend_s042.json` |
| Head-to-head vs RAGDefender at matched ~0.8% FPR | 100% vs about 89% | `whitebox_attack_results/e4hh_fair_s042.json` |

Per-query latency (200 queries, density 0.1; encode on the listed backend, FAISS and gate on CPU):

| Platform | Backend | Mean | p95 | Source |
|---|---|---|---|---|
| RTX 5080 (desktop) | CUDA | 13.4 to 15.7 ms | at most 18.8 ms | `results/in_domain/` (`SEVA_tdsc.tex` Table `tab:xplat`) |
| RTX 4060 (laptop) | CUDA | 38.1 ms | 43.6 ms | `reproduction/result_4060.json` |
| Apple M4 (laptop) | MPS | 28.1 ms | 37.3 ms | `reproduction/result_M4.json` |

Detection decisions are identical across the three backends, and the coherence gap agrees between the two independently re-embedded machines to within 5e-7. Retrieval plus gate costs under 1 ms; the rest is query encoding.

The 10-signal composite in the paper is an ablation, not the detector. It collapses under a keyword-dropping adversary (42 to 72% evasion in the ablation tiers, 49 to 57% when its feature values are neutralised) while the geometric gate holds 0%.

### Limits

- **Host-anchored cloning** evades the deployed gate on every target in the test (50 of 50), stays retrievable (84% at K=5), and corrupts 26% of all targets end to end. The paper makes no cost-of-evasion claim.
- Density invariance of the gap is a large-corpus property: at 10k documents the 1% density point collapses (`reproduction/result_scale10k.json` records `gap_density_invariant: false`).
- Absolute separation is encoder-dependent (bge about 0.24, e5 about 0.12, gte about 0.11); only the pass/fail behaviour generalises.

## Repository layout

```
SEVA_tdsc.tex, SEVA_tdsc_supp.tex, SEVA_arxiv.tex   papers
README.md  HOW_TO_REPRODUCE.md  RESULTS.md  LICENSE
requirements.txt  environment.yml  environment_5080.yml
reproduction/        frozen detector, hash-gated corpus builders, runners, result_*.json
  seva_xplat_common.py   cluster_coh and retrieval math, constants
  hardgate_xrun.py       build corpus, verify hash, embed, 3 densities x 3 seeds, latency
  scale_xrun.py, scale1m_xrun.py, encoder_xrun.py, hienc_ci.py
results/             in_domain/ (headline grid), general_domain/ (permissive baseline)
whitebox_attack_results/, adaptive_attack_results/
docs/figures/        generated by reproduction/make_figures.py from the result JSONs
legacy/              obsolete v5/v6 scripts, not used by the final detector
*.py (repo root)     experiment scripts mapped to paper tables in RESULTS.md
```

Frozen constants: `K=5`, `K_FETCH=20`, `EMB_DIM=1024`, `FPR_TARGET=0.0069`, query aggregation `k=2`, calibration seeds 42, 7, 123, 2,000 benign calibration queries with a 60/40 calibration/evaluation split. Encoder `BAAI/bge-large-en-v1.5` at revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`.

## Setup and reproduction

```bash
git clone https://github.com/Yeetl3r/SEVA.git && cd SEVA
conda env create -f environment.yml          # or: conda create -n seva python=3.11 -y && pip install -r requirements.txt
conda activate seva
```

Primary runs used Python 3.11.15, torch 2.11.0+cu128, numpy 1.26.4, faiss 1.7.4, sentence-transformers 3.0.1. Install a PyTorch build that matches your CUDA or MPS setup first; see `reproduction/requirements_install.md`. About 8 GB of VRAM is enough at 100k documents; CPU reproduces the same detections, more slowly.

One command for the headline in-domain result:

```bash
cd reproduction && python hardgate_xrun.py --label local
```

It rebuilds the 100k corpus from pinned Hugging Face revisions and stops unless the order-sensitive SHA-256 equals `28ec3811...`, regenerates the 10k templated poison (`4f7ee3f3...`), embeds once, and writes `result_local.json` with gap, SNR, poison-evasion, document FPR and latency per condition. [HOW_TO_REPRODUCE.md](HOW_TO_REPRODUCE.md) covers every other table.

## Citation and provenance

```bibtex
@misc{seva2026,
  title  = {SEVA: Lightweight, LLM-Free Detection of Templated Corpus Poisoning in Retrieval-Augmented Generation},
  author = {V. Varadharajan and Abishek V.P.T},
  year   = {2026},
  url    = {https://github.com/varadharajanv0310/SEVA-IEEE}
}
```

The paper lists V. Varadharajan and Abishek V.P.T as authors, in that order. The original repository is `varadharajanv0310/SEVA-IEEE`; this copy lives at `Yeetl3r/SEVA`. Licensed under [MIT](LICENSE).
