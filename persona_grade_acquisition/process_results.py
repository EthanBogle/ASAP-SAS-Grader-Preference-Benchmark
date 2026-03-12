import json
import csv
from pathlib import Path

# --- CONSTANTS ---
PROJECT_ROOT = Path(__file__).parent.parent

# Input files
INPUT_FILE = PROJECT_ROOT / "persona_grade_acquisition" / "output" / "results.jsonl"
DATASET_FILE = PROJECT_ROOT / "data" / "merged_dataset" / "merged_dataset.tsv"

# Output file
OUTPUT_FILE = PROJECT_ROOT / "data" / "merged_dataset" / "model_scores.tsv" 

# Define the number of valid personas for each task (personas are 1-indexed)
PERSONA_COUNTS = {
    1: 7, 2: 7, 3: 7, 4: 5, 5: 6,
    6: 7, 7: 10, 8: 5, 9: 7, 10: 8,
}

def get_expected_triples(dataset_path):
    """
    Reads the student response dataset and creates a cartesian product of 
    (task_id, response_id) with the valid persona_ids for that specific task.
    """
    expected_triples = set()
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            # Map 'EssaySet' to task_id and 'Id' to response_id
            task_id = int(row['EssaySet'])
            response_id = int(row['Id'])
            
            # Get the number of personas for this task, defaulting to 0 if not found
            num_personas = PERSONA_COUNTS.get(task_id, 0)
            
            # Personas are 1-indexed (e.g., 1 to 7 for task 1)
            for p_id in range(1, num_personas + 1):
                expected_triples.add((task_id, p_id, response_id))
                
    return expected_triples


def process_results(input_jsonl_path, output_tsv_path, expected_triples=None):
    """
    Parses a JSONL file of LLM grading results, sorts them, 
    and exports a clean TSV for data analysis.
    
    If expected_triples is provided, it alerts on unexpected triples 
    and injects null entries for missing ones.
    """
    results = []
    seen_triples = set()
    
    # 1. Read the JSONL file
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            data = json.loads(line)
            
            task_id = data.get('task_id')
            persona_id = data.get('persona_id')
            response_id = data.get('response_id')
            
            current_triple = (task_id, persona_id, response_id)
            
            # Check for unexpected triples
            if expected_triples is not None and current_triple not in expected_triples:
                print(f"WARNING: Unexpected triple found in data: {current_triple}")
                
            seen_triples.add(current_triple)
            
            # 2. Extract only the relevant fields for analysis
            processed_data = {
                'task_id': task_id,
                'persona_id': persona_id,
                'response_id': response_id,
                'score': data.get('score'),
                'explanation': data.get('explanation')
            }
            results.append(processed_data)
            
    # 3. Handle missing expected triples
    missing_triples = set()
    if expected_triples is not None:
        missing_triples = expected_triples - seen_triples
        for triple in missing_triples:
            t_id, p_id, r_id = triple
            results.append({
                'task_id': t_id,
                'persona_id': p_id,
                'response_id': r_id,
                'score': None,
                'explanation': None
            })
            
    # 4. Sort the results logically
    results.sort(key=lambda x: (
        x['task_id'] if x['task_id'] is not None else 0,
        x['persona_id'] if x['persona_id'] is not None else 0,
        x['response_id'] if x['response_id'] is not None else 0
    ))
    
    # 5. Write out to a single TSV
    fieldnames = ['task_id', 'persona_id', 'response_id', 'score', 'explanation']
    
    # Ensure the output directory exists
    output_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_tsv_path, 'w', newline='', encoding='utf-8') as f:
        # Delimiter set to tab for TSV output
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
        
        writer.writeheader()
        writer.writerows(results)
        
    print(f"Successfully processed {len(results)} records.")
    
    # 6. Print out the missing expected triples, if any
    if expected_triples is not None:
        print(f"Found {len(missing_triples)} missing expected triples. They have been added as null entries.")
        if missing_triples:
            print("\nThe following triples had null entries added:")
            # Sort the output for easier reading in the console
            for t_id, p_id, r_id in sorted(missing_triples):
                print(f"  - Task ID: {t_id} | Persona ID: {p_id} | Response ID: {r_id}")
                
    print(f"\nOutput saved to: {output_tsv_path}")


if __name__ == "__main__":
    print("Loading expected triples from dataset...")
    try:
        expected = get_expected_triples(DATASET_FILE)
        print(f"Loaded {len(expected)} expected triples.")
    except FileNotFoundError:
        print(f"Dataset file not found at {DATASET_FILE}. Please ensure the path is correct.")
        expected = None
    except KeyError as e:
        print(f"Missing expected column in TSV: {e}. Please check your column headers (expecting 'Id' and 'EssaySet').")
        expected = None

    print("\nProcessing results...")
    process_results(INPUT_FILE, OUTPUT_FILE, expected_triples=expected)