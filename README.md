# DomainTune

**A financial reasoning system built around a fine-tuned language model and deterministic program execution.**

DomainTune explores how a domain-adapted LLM can answer questions about financial reports more reliably by generating executable reasoning programs instead of relying only on free-form text generation.

## Architecture

```text
Financial report + question
          |
          v
Context and financial table extraction
          |
          v
Fine-tuned Qwen2.5-3B-Instruct
          |
          v
FinQA program generation
          |
          v
Program and financial reasoning validation
          |
          v
Deterministic FinQA interpreter
          |
          v
Validated numerical or categorical answer