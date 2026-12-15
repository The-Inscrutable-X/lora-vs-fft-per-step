from typing import TypedDict
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel
import torch

model_loadstring_dict = {
    # Qwen3 models (smallest first)
    "Qwen3-0.6B": "Qwen",
    "Qwen3-0.6B-Base": "Qwen",
    "Qwen3-1.7B": "Qwen",
    "Qwen3-1.7B-Base": "Qwen",
    "Qwen3-4B": "Qwen",
    "Qwen3-4B-Base": "Qwen",
    "Qwen3-8B": "Qwen",
    "Qwen3-8B-Base": "Qwen",

    # Qwen2.5 models
    "Qwen2.5-0.5B": "Qwen",
    "Qwen2.5-0.5B-Instruct": "Qwen",
    "Qwen2.5-1.5B": "Qwen",
    "Qwen2.5-1.5B-Instruct": "Qwen",
    "Qwen2.5-3B": "Qwen",
    "Qwen2.5-3B-Instruct": "Qwen",
    "Qwen2.5-7B": "Qwen",
    "Qwen2.5-7B-Instruct": "Qwen",

    # GPT-2
    "gpt2": "openai-community",
    "gpt2-medium": "openai-community",
    "gpt2-large": "openai-community",
    "gpt2-xl": "openai-community",

    # Llama
    "Llama-2-7b-hf": "meta-llama",
    "Meta-Llama-3-8B": "meta-llama",
    "Meta-Llama-3-8B-Instruct": "meta-llama",
    "Llama-3.1-8B-Instruct": "meta-llama",
    "Llama-3.2-1B": "meta-llama",

    # SmolLM2 (Llama architecture)
    "SmolLM2-360M": "HuggingFaceTB",
}


class ModelInfo(TypedDict):
    """This class (a dict) has the attributes: model, tokenizer"""
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer


def get_basemodel_loadstring(engine, handle_model_paths=True):
    """Convert model name to HuggingFace loadstring (org/model)."""
    if handle_model_paths:
        engine = engine.split("/")[-1]
    else:
        if "/" in engine:
            raise ValueError("Engine cannot be a path when handle_model_paths=False")

    if "+" in engine:
        base_model_name = engine.split("+")[0].split("_")[0]
    else:
        base_model_name = engine.split("_")[0]

    loadstring = model_loadstring_dict[base_model_name] + "/" + base_model_name
    return loadstring


def load_model(
    engine: str,
    device_map: str = "auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code: bool = True,
    verbose: bool = False,
) -> ModelInfo:
    """
    Load a model and tokenizer.

    Args:
        engine: Model name (e.g., "Qwen3-0.6B")
        device_map: Device mapping strategy
        torch_dtype: Torch dtype for model weights
        trust_remote_code: Whether to trust remote code
        verbose: Print parameter devices

    Returns:
        ModelInfo dict with 'model' and 'tokenizer' keys
    """
    loadstring = get_basemodel_loadstring(engine)

    print(f"Loading model from {loadstring} with {torch_dtype=}")

    model = AutoModelForCausalLM.from_pretrained(
        loadstring,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        loadstring,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded: {type(model)}")

    unique_dtypes = set()
    for name, param in model.named_parameters():
        unique_dtypes.add(param.dtype)
        if verbose:
            print(f"{name}: {param.device}")
    print(f"Activation dtypes: {unique_dtypes}")

    return {"model": model, "tokenizer": tokenizer}


def load_model_pair(
    engine: str,
    device: str = "cuda",
    torch_dtype=torch.bfloat16,
) -> tuple[PreTrainedModel, PreTrainedModel, PreTrainedTokenizer]:
    """
    Load two copies of the same model (for LoRA vs FFT comparison).

    Returns:
        Tuple of (lora_model, fft_model, tokenizer)
    """
    loadstring = get_basemodel_loadstring(engine)

    print(f"Loading model pair from {loadstring}")

    tokenizer = AutoTokenizer.from_pretrained(loadstring, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_model = AutoModelForCausalLM.from_pretrained(
        loadstring,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)

    fft_model = AutoModelForCausalLM.from_pretrained(
        loadstring,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)

    print(f"Loaded model pair: {type(lora_model)}")

    return lora_model, fft_model, tokenizer
