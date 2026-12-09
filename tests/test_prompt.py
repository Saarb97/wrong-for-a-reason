import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd

df = pd.read_csv('runs/imdb_1_static/auditor_labels_qwen3.5-9B_fewshot.csv')
failed = df[df['auditor_label'] == -1]
test_text = df.loc[failed.index[500], 'text']

model_name = "Qwen/Qwen3.5-9B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

messages = [
    {"role": "system", "content": "You are a helpful classification assistant. You can think step-by-step in <think> tags, but your reasoning MUST be extremely brief (under 50 words). DO NOT summarize the plot. Focus ONLY on extracting the sentiment/category. You MUST put your final answer inside <label> and </label> tags. The label must be exactly one of the allowed classes."}
]
messages.extend([
    {"role": "user", "content": "Classify the following text as either 'positive' or 'negative'.\n\nText: This movie was an absolute delight! The acting was superb and the plot kept me engaged.\n\nAnswer:"},
    {"role": "assistant", "content": "<think>\nThe text expresses strong approval with phrases like \"absolute delight\" and \"superb\". This indicates positive sentiment.\n</think>\n<label>positive</label>"},
    {"role": "user", "content": "Classify the following text as either 'positive' or 'negative'.\n\nText: I regret wasting two hours of my life on this garbage. The script was terrible.\n\nAnswer:"},
    {"role": "assistant", "content": "<think>\nThe text uses strong negative words like \"wasting\", \"garbage\", and \"terrible\". This indicates negative sentiment.\n</think>\n<label>negative</label>"},
    {"role": "user", "content": f"Classify the following text as either 'positive' or 'negative'.\n\nText: {test_text}\n\nAnswer:"}
])

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.0, do_sample=False)
result = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print("--- NEW PROMPT OUTPUT ---")
print(result)
