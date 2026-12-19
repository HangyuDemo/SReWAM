import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen2TokenizerFast
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from prismatic.models.backbones.llm.qwen25 import QWEN25_MODELS, Qwen25LLMBackbone
from prismatic.models.materialize import LLM_BACKBONE_ID, get_llm_backbone_and_tokenizer


def test_native_qwen_checkpoint_and_prompt(tmp_path):
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab, [], unk_token="<|endoftext|>")),
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    tokenizer.save_pretrained(tmp_path)
    config = Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=0,
    )
    reference = Qwen2ForCausalLM(config)
    reference.save_pretrained(tmp_path)

    assert QWEN25_MODELS[LLM_BACKBONE_ID]["hf_hub_path"] == "Qwen/Qwen2.5-0.5B"
    assert type(AutoConfig.from_pretrained(tmp_path)) is Qwen2Config
    assert type(AutoModelForCausalLM.from_config(config)) is Qwen2ForCausalLM
    backbone, loaded_tokenizer = get_llm_backbone_and_tokenizer(
        LLM_BACKBONE_ID, inference_mode=True, custom_hf_path=str(tmp_path),
    )
    assert type(backbone.llm) is Qwen2ForCausalLM
    assert type(loaded_tokenizer) is Qwen2TokenizerFast
    assert backbone.transformer_layer_cls is Qwen2DecoderLayer

    pretrained = Qwen25LLMBackbone(LLM_BACKBONE_ID, llm_path=str(tmp_path), use_flash_attention_2=False)
    assert reference.state_dict().keys() == pretrained.llm.state_dict().keys()
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(pretrained.llm.state_dict()[name], expected)

    prompt = backbone.prompt_builder_fn("prismatic")
    prompt.add_turn("human", "Pick up the bowl.")
    prompt.add_turn("gpt", "")
    text = prompt.get_prompt()
    assert text.startswith("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud.")
    assert "<|im_start|>user\nPick up the bowl.<|im_end|>\n<|im_start|>assistant\n" in text
    tokens = loaded_tokenizer(text, return_tensors="pt")
    assert tokens.input_ids[0, 0].item() == vocab["<|im_start|>"]
    assert backbone(**tokens).logits.shape == (*tokens.input_ids.shape, 64)


def test_non_qwen_config_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Expected text-only Qwen2 config"):
        Qwen25LLMBackbone(LLM_BACKBONE_ID, llm_path=str(tmp_path), inference_mode=True)
