import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)

PROMPT = (
    "Explain how modern GPU architectures execute neural network "
    "inference, including matrix multiplication, memory transfers, "
    "parallel computation, and autoregressive token generation. "
)

def main():
    assert torch.cuda.is_available(), "CUDA unavailable"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to("cuda:0").eval()

    encoded = tokenizer(
        PROMPT * 30,
        add_special_tokens=False,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"][:, :128].cuda()
    attention_mask = torch.ones_like(input_ids)

    print("Starting generation: 128 prompt tokens, 64 output tokens")

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            min_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()

    generated = output.shape[1] - input_ids.shape[1]
    assert generated == 64, f"Expected 64 tokens, got {generated}"

    print(f"Generation completed: {generated} tokens")
    print("E2 capture workload completed successfully.")

if __name__ == "__main__":
    main()
