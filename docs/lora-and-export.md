# LoRA Fine-Tuning & `.litertlm` Export Guide

This guide describes the offline training-to-edge workflow used by fine-tuning examples in `finetune/` and specialized workflows in `workflows/` and `infra/`.

## Responsibility Split

Model fine-tuning and quantization happen offline in Python (locally on a GPU workstation or on Google Colab). Runtime inference, grammar-constrained decoding, tool dispatch, evaluation harnesses, and delta distribution happen in Go using `litertlm-go`.

```text
Synthetic / Domain Dataset (JSONL)
        │
        ▼
Python / Colab LoRA Fine-Tuning (PEFT / TRL + QAT or PTQ)
        │
        ▼
litert-torch export_hf -> domain-model.litertlm
        │
        ▼
Go Evaluation & Runtime Serving (litertlm-go, CGO_ENABLED=0)
```

## Export and Packaging Workflow

1. **Prepare a clean synthetic or curated dataset:** Keep training prompts aligned with the target model's chat template (for example Gemma 4 control tokens `<|turn>`, `<|think|>`, and `<|tool>`). Include negative and refusal examples alongside positive tool or schema extraction examples.
2. **Train a compact LoRA adapter:** Fine-tune a small base checkpoint such as Gemma 3 1B or Gemma 4 E2B using PEFT LoRA. Use Quantization-Aware Training (QAT) when targeting 4-bit integer edge weights to preserve extraction and tool-calling accuracy after quantization.
3. **Export to `.litertlm`:** Merge adapter weights (or package LoRA weights according to target runtime support) and convert the Hugging Face checkpoint to `.litertlm` using Google's `litert-torch export_hf` tooling.
4. **Inspect before serving:** Verify detected modalities, context limits, sampler defaults, and backend compatibility without booting an engine:

```go
info, err := litertlm.InspectModel(ctx, modelPath)
```

## Runtime LoRA Configuration in `litertlm-go`

When loading models that use runtime LoRA configuration, pass the adapter rank parameters on `litertlm.New` (or through a shared `config.json` loaded with `litertlm.WithConfigFile`):

```go
client, err := litertlm.New(ctx,
	litertlm.WithLib(libDir),
	litertlm.WithModel(modelPath),
	litertlm.WithLoRARank(8),
	litertlm.WithAudioLoRARank(8),
)
```

## Evaluating Base vs. Fine-Tuned Models in Go

Every fine-tuning module under `finetune/` includes a deterministic Go evaluation CLI that runs a held-out test set against both the base `.litertlm` checkpoint and the fine-tuned `.litertlm` checkpoint, reporting:

- Exact field accuracy or tool-call match rate.
- Schema conformance under `GenerateData[T]` and `WithConstraint(ConstraintJSONSchema, ...)`.
- Prefill and decode throughput from `Response.Benchmark()`.

## Shipping Fine-Tuned Updates Over Constrained Links

Re-exporting a fine-tuned model often leaves unchanged sections inside the `.litertlm` container. Use `litertlm.PlanModelSync` and `litertlm.SyncModelCache` against an HTTP server supporting `Range:` requests to download only changed tensor blocks and retain offline fallback when the network is unavailable.
