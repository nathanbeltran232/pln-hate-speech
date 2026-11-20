import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAPPING = {
    "hatespeech": 0,
    "hate speech": 0,
    "normal": 1,
    "offensive": 2
}

def extract_majority_label(annotators):
    mapped_votes = []
    for entry in annotators:
        raw_label = str(entry.get("label", "")).lower().strip()
        if raw_label in LABEL_MAPPING:
            mapped_votes.append(LABEL_MAPPING[raw_label])
            
    if not mapped_votes:
        return -1

    label_counts = {0: 0, 1: 0, 2: 0}
    for vote in mapped_votes:
        label_counts[vote] += 1
        
    sorted_votes = sorted(label_counts.items(), key=lambda item: item[1], reverse=True)
    
    # Require at least 2 matching votes for consensus
    if sorted_votes[0][1] >= 2:
        return sorted_votes[0][0]
    return -1

def process_local_dataset(input_json_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    with open(input_json_path, "r", encoding="utf-8") as file_stream:
        raw_data = json.load(file_stream)
        
    records = []
    for post_id, content in raw_data.items():
        tokens = content.get("post_tokens", [])
        text = " ".join(tokens)
        majority_label = extract_majority_label(content.get("annotators", []))
        
        if majority_label != -1:
            records.append({
                "post_id": post_id,
                "text": text,
                "label": majority_label
            })
            
    dataset_frame = pd.DataFrame(records)
    
    # 70% train, 15% validation, 15% test
    train_val_split, test_split = train_test_split(
        dataset_frame,
        test_size=0.15,
        stratify=dataset_frame["label"],
        random_state=42
    )
    
    train_split, val_split = train_test_split(
        train_val_split,
        test_size=0.1765,
        stratify=train_val_split["label"],
        random_state=42
    )
    
    train_split.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_split.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_split.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    print("Dataset processed successfully:")
    print(f"Total valid samples: {len(dataset_frame)}")
    print(f"Train samples: {len(train_split)}")
    print(f"Validation samples: {len(val_split)}")
    print(f"Test samples: {len(test_split)}")

if __name__ == "__main__":
    process_local_dataset("data/raw/dataset.json", "data/processed")