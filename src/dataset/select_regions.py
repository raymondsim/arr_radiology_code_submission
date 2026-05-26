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
    default="data/processed/selected_regions",
    help="Directory to save output chunks",
)
parser.add_argument(
    "--input_file",
    type=str,
    default="data/intermediate/all_disease_sentences.json",
    help="Input JSON file containing the sentences that should be mapped to anatomy regions",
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
# Read txt file and split into chunks
with open(args.input_file, 'r', encoding='utf-8') as f:
    all_disease_sentences = json.load(f)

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
You are a radiology reasoning assistant.
Your task is to analyze a disease description or clinical finding, and determine which anatomical structures must be evaluated to confirm the presence or absence of the condition.
Only select anatomy parts from the provided list.
Do not infer additional anatomy or add parts that are not explicitly listed.
If the disease is too vague to map to anatomy, return an empty list.
Be concise and deterministic.
If an anatomy part is not in the list, do not include it under any circumstance.
"""

ANATOMY_LIST = ['Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula',
                'Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis',
                'Heart', 'Aorta', 'Facies Diaphragmatica', 'Mediastinum', 'Weasand', 'Spine']

USER_PROMPT = '''Disease description:  "{DISEASE_SENTENCE}"  

 Available anatomy parts: {ANATOMY_LIST}  

 Output the result ONLY in the following JSON format:  {{"disease": ["{DISEASE_SENTENCE}"], "required_anatomy_parts": [ ... ], "reasoning": "Short explanation of why these parts are needed"  }}'''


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
                DISEASE_SENTENCE=item,
                ANATOMY_LIST=", ".join(ANATOMY_LIST)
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
# output_path = os.path.join(output_dir, f"v2a_chunk_{chunk_id}.txt")
# with open(output_path, "w") as f:
#     for line in generated:
#         f.write(line.strip() + "\n")

output_path = os.path.join(output_dir, f"v2a_chunk_{chunk_id}.jsonl")
with open(output_path, "w", encoding="utf-8") as f:
    for inp, out in zip(chunk_sentences, generated):
        record = {
            "input": inp,
            "raw_output": out
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"[Chunk {chunk_id}] ✅ Finished. Saved {len(generated)} results to {output_path}")
