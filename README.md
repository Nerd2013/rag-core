# rag-core

A production-grade, verifiable Retrieval-Augmented Generation (RAG) engine.

## Features
- Deterministic retrieval → generation → verification pipeline
- Explicit claim extraction and citation validation
- Pluggable retrievers, LLMs, and entailment checkers
- LLM used only for generation and semantic verification
- Fully testable without an LLM

## Installation

```bash
pip install rag-core