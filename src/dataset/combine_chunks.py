# Given path and num_chunks, combine all chunked json files into one json file
import argparse
import os
import json
from tqdm import tqdm

def combine_chunks(input_json_dir, output_json_path, num_chunks):
    combined_data = []
    for chunk_id in tqdm(range(num_chunks)):
        chunk_file = os.path.join(input_json_dir, f"chunk_{chunk_id}.json")
        with open(chunk_file, 'r') as f:
            chunk_data = json.load(f)
            combined_data.extend(chunk_data)
    with open(output_json_path, 'w') as f:
        json.dump(combined_data, f, indent=4)
    
    # get values of all dicts and flatten into a list
    flattened_data = []

    for item in tqdm(combined_data):
        if isinstance(item, dict):
            flattened_data.extend(item.values())
        else:
            flattened_data.append(item)
    
    flattened_output_path = output_json_path.replace('.json', '_flattened.json')
    with open(flattened_output_path, 'w') as f:
        json.dump(flattened_data, f, indent=4)

if __name__ == "__main__":
    # argument parsing
    
    parser = argparse.ArgumentParser(description="Combine chunked JSON files into one JSON file")
    parser.add_argument("--input_json_dir", type=str, required=True, help="Directory containing chunked JSON files")
    parser.add_argument("--output_json_path", type=str, required=True, help="Output path for combined JSON file")
    parser.add_argument("--num_chunks", type=int, required=True, help="Number of chunked JSON files to combine")
    args = parser.parse_args()

    input_json_dir = args.input_json_dir
    output_json_path = args.output_json_path
    num_chunks = args.num_chunks
    combine_chunks(input_json_dir, output_json_path, num_chunks)