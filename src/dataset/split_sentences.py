#!/usr/bin/env python3
import os
import json
import math
import argparse
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch


# ---------------------------
# Argument Parsing
# ---------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--num_chunks", type=int, required=True,
                    help="Total number of chunks the dataset is split into")
parser.add_argument("--chunk_id", type=int, required=True,
                    help="Chunk ID for this job (0-indexed)")
parser.add_argument(
    "--output_dir",
    type=str,
    default="data/processed/sentence_splits",
    help="Directory to save output chunks",
)
parser.add_argument(
    "--input_file",
    type=str,
    default="data/intermediate/all_disease_sentences.json",
    help="Input JSON file containing the disease/finding sentences to split",
)
args = parser.parse_args()

num_chunks = args.num_chunks
chunk_id = args.chunk_id
output_dir = args.output_dir

assert 0 <= chunk_id < num_chunks, "chunk_id must be within [0, num_chunks-1]"

os.makedirs(output_dir, exist_ok=True)


# ---------------------------
# Load dataset
# ---------------------------
with open(args.input_file, "r") as f:
    # all_disease_sentences = [line.strip() for line in f.readlines()]
    all_disease_sentences = json.load(f) # should be a list of strings

total_samples = len(all_disease_sentences)
chunk_size = math.ceil(total_samples / num_chunks)

start_idx = chunk_id * chunk_size
end_idx = min(start_idx + chunk_size, total_samples)

chunk_sentences = all_disease_sentences[start_idx:end_idx]

print(f"[Chunk {chunk_id}] Processing {len(chunk_sentences)} sentences "
      f"from index {start_idx} to {end_idx-1} (total={total_samples})")


# ---------------------------
# Model Setup
# ---------------------------
model_id = "google/medgemma-27b-text-it"

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "left"   # important for decoder-only batching

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)


# ---------------------------
# Prompt Templates
# ---------------------------
SYSTEM_PROMPT = """
You are a radiology text normalization assistant.
Your task is to split disease/finding sentences into multiple sentences, each with exactly one disease.
Rules:
Each sentence must be full, grammatically correct, and self-contained.
Preserve negation accurately ("no", "absent", "without").
Do not create redundant or overlapping sentences.
Do not invent new diseases or anatomy.
Output always as a JSON list of strings.
"""


USER_PROMPT = '''
Example 1:
Input: "heart size is normal, no mediastinal vein dilatation or vascular engorgement."
Output: [
  "Heart size is normal.",
  "There is no mediastinal vein dilatation.",
  "There is no vascular engorgement."
]

Example 2:
Input: "Cardiomegaly is present."
Output: [
  "Cardiomegaly is present."
]

Example 3:
Input: "no edema/effusion, atelectasis or infiltrate"
Output: [
  "No edema.",
  "No effusion.", => left lung, right lung
  "No atelectasis.",
  "No infiltrate."
]

no effusion => left lung
no effusion => right lung






Example 4:
Input: "there are patchy basilar opacities in the retrocardiac region of the left lower lobe."
Output: [
  "There are patchy basilar opacities in the retrocardiac region of the left lower lobe."
]

Now process the following input.
Input sentence:
"{DISEASE_SENTENCE}"

Output the result ONLY in the following JSON format:
[
  "sentence 1",
  "sentence 2",
  ...
]'''


# ---------------------------
# Batch Generation
# ---------------------------
batch_size = 32
generated = []

for start in tqdm(range(0, len(chunk_sentences), batch_size),
                  desc=f"Chunk {chunk_id} generating"):
    batch_items = chunk_sentences[start:start + batch_size]

    # build prompts
    batch_prompts = []
    for item in batch_items:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(
                DISEASE_SENTENCE=item
            )}
        ]
        prompt = pipe.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        batch_prompts.append(prompt)

    # generation
    outputs = pipe(
        batch_prompts,
        max_new_tokens=512,
        batch_size=len(batch_prompts),
        do_sample=True,
        temperature=0.1,
        top_p=0.9,
    )

    # Extract results
    for prompt, out in zip(batch_prompts, outputs):
        # pipeline output format: {"generated_text": "..."}
        gen = out[0]["generated_text"][len(prompt):]
        generated.append(gen)


# ---------------------------
# Write output file
# ---------------------------
# output_path = os.path.join(output_dir, f"chunk_{chunk_id}.txt")
# with open(output_path, "w") as f:
#     for line in generated:
#         f.write(line.strip() + "\n")


output_path = os.path.join(output_dir, f"chunk_{chunk_id}.jsonl")
with open(output_path, "w", encoding="utf-8") as f:
    for inp, out in zip(chunk_sentences, generated):
        record = {
            "input": inp,
            "raw_output": out
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"[Chunk {chunk_id}] ✅ Finished. Saved {len(generated)} results to {output_path}")
