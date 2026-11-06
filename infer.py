from transformers import AutoModelForCausalLM, pipeline

model_name = "Qwen/Qwen2.5-0.5B"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code = True,
    device_map = "auto"
)

generator = pipeline('text-generation', model = model_name)

prompt = "Hello, can you introduce yourself"

generated_text = generator(prompt, max_length = 50, num_return_sequences = 1)

print(generated_text[0]["generated_text"])