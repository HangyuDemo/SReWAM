"""Qwen2.5 text backbone using the native Transformers Qwen2 implementation."""

from typing import Optional, Sequence, Type

import torch
from transformers import AutoConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from prismatic.models.backbones.llm.base_llm import HFCausalLLMBackbone
from prismatic.models.backbones.llm.prompting.base_prompter import PromptBuilder
from prismatic.models.backbones.llm.prompting.qwen_prompter import QwenPromptBuilder

QWEN25_MODELS = {
    "qwen25-0_5b-pure": {
        "llm_family": "qwen2.5",
        "llm_cls": Qwen2ForCausalLM,
        "hf_hub_path": "Qwen/Qwen2.5-0.5B",
    },
}


class Qwen25LLMBackbone(HFCausalLLMBackbone):
    def __init__(
        self,
        llm_backbone_id: str,
        llm_max_length: int = 2048,
        llm_path: Optional[str] = None,
        hf_token: Optional[str] = None,
        inference_mode: bool = False,
        use_flash_attention_2: bool = True,
        num_extra_tokens: int = 0,
    ) -> None:
        model = QWEN25_MODELS[llm_backbone_id]
        source = model["hf_hub_path"] if llm_path is None else llm_path
        try:
            config = AutoConfig.from_pretrained(source, token=hf_token)
        except ValueError as exc:
            raise ValueError(
                f"Cannot load the Qwen2.5 config from {source!r}. Use a native Qwen2 config "
                "or follow docs/checkpoints.md for legacy metadata."
            ) from exc
        if type(config) is not Qwen2Config:
            raise ValueError(f"Expected text-only Qwen2 config at {source!r}, got {config.model_type!r}.")
        super().__init__(
            llm_backbone_id,
            llm_path=llm_path,
            llm_max_length=llm_max_length,
            hf_token=hf_token,
            inference_mode=inference_mode,
            use_flash_attention_2=use_flash_attention_2,
            **model,
        )

        # add some more special tokens
        if num_extra_tokens > 0:
            added = self.tokenizer.add_tokens([f"<|extra_{i}|>" for i in range(num_extra_tokens)])
            assert added == num_extra_tokens, f"Added {added} of {num_extra_tokens} extra tokens to tokenizer!"
            print(f"Added {num_extra_tokens} extra tokens.")

        self.llm.config.pad_token_id = self.tokenizer.pad_token_id
        self.llm.resize_token_embeddings(len(self.tokenizer), pad_to_multiple_of=64)

    @property
    def prompt_builder_fn(self) -> Type[PromptBuilder]:
        return QwenPromptBuilder

    @property
    def transformer_layer_cls(self) -> Type[torch.nn.Module]:
        return Qwen2DecoderLayer

    @property
    def half_precision_dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def last_layer_finetune_modules(self) -> Sequence[torch.nn.Module]:
        # TODO not sure that this works
        return (self.llm.model.embed_tokens, self.llm.model.layers[-1], self.llm.lm_head)
