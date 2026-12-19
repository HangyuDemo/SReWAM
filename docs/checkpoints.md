# Checkpoints and Qwen metadata

SReWAM reconstructs its pretrained components from separate local sources. The Qwen directory has
the native Transformers config and tokenizer. The upstream base VLM has `config.json` and
`checkpoints/latest-checkpoint.pt`. The policy run has the following layout.

```text
run/
├── config.json
├── dataset_statistics.json
└── checkpoints/
    └── best-validation-checkpoint.pt
```

An upstream JEPA-WAM policy checkpoint initializes TTT training. For evaluation, point to a trained
SReWAM checkpoint and keep the architecture and observation stride from its own run config. Pass the
actual local asset locations with `BASE_VLM_RUN`, `QWEN_PATH`, and `VJEPA_CKPT`. Directory names in
an existing cache may be retained when the configured paths resolve.

## Migrate an older alias-based release

Keep the original run and metadata as a backup. The old Transformers shim subclassed native Qwen2
and registered a nonstandard `model_type` and fast tokenizer class. The current loader relies on the
native Transformers registry. The original alias-based Hugging Face metadata therefore fails to
resolve until corrected. The upstream JEPA-WAM base VLM config already uses `qwen25-0_5b-pure`.

1. Prefer the official `Qwen/Qwen2.5-0.5B` snapshot when the older run used those weights and the
   original vocabulary. If it used a customized snapshot, use a copy of that snapshot and retain
   its vocabulary, added-token table, special-token IDs, embedding dimensions, and tensor files.
2. In the copied language-model `config.json`, use `"model_type": "qwen2"` and
   `"architectures": ["Qwen2ForCausalLM"]`. If `tokenizer_config.json` specifies the old alias
   class, use `"tokenizer_class": "Qwen2TokenizerFast"` for the fast tokenizer metadata.
   Only change these fields after confirming the existing weights came from the text-only Qwen2
   implementation. If there is a custom tokenizer or `auto_map`, verify its origin and token IDs
   before substituting the native classes.
3. In the copied base VLM `config.json`, set `model.llm_backbone_id` to `qwen25-0_5b-pure`.
   For an old recorded training config, the LoRA flag now uses `vla.train_qwen_lora` (CLI
   `--vla.train_qwen_lora`). Keep the same Boolean. Supply asset paths through the launcher if a
   recorded `base_vlm` or `llm_checkpoint_path` points to a different machine.
4. Retain the policy's original TTT architecture, LoRA target modules, tokenizer, normalization
   statistics, and tensor files. Load the copied run with strict tensor-loading behavior in the
   original loader and check one known observation before resuming training or benchmarking.

This refactor retains tensor names and shapes and changes how the language-model classes are resolved.
Tiny native Qwen configurations can exercise the loader. A historical weight file still needs a real
load and forward check to establish compatibility. Files containing pickled objects from a deleted
Python module need to be re-exported as state dictionaries in the environment that originally saved them.
