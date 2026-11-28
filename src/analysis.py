import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

RESULTS_DIR = "C:/Users/Nate/Documents/pln-hate-speech/results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

MODEL_KEYS = ["distilbert", "llm_zero_shot", "llm_few_shot", "lora"]
MODEL_NAMES = ["DistilBERT", "LLM Zero-Shot", "LLM Few-Shot", "LLM PEFT (LoRA)"]
CLASS_LABELS = ["hate speech", "normal", "offensive"]

def load_metrics_table():
    summary_records = []
    
    for key, name in zip(MODEL_KEYS, MODEL_NAMES):
        json_filepath = os.path.join(RESULTS_DIR, f"{key}_metrics.json")
        with open(json_filepath, "r", encoding="utf-8") as file_stream:
            data = json.load(file_stream)
            
        report = data["report"]
        macro_f1 = data["macro_f1"]
        hate_recall = report["hate speech"]["recall"]
        hate_precision = report["hate speech"]["precision"]
        hate_f1 = report["hate speech"]["f1-score"]
        normal_f1 = report["normal"]["f1-score"]
        offensive_f1 = report["offensive"]["f1-score"]
        
        summary_records.append({
            "Model": name,
            "Macro-F1": round(macro_f1, 4),
            "Hate Recall": round(hate_recall, 4),
            "Hate Precision": round(hate_precision, 4),
            "Hate F1": round(hate_f1, 4),
            "Normal F1": round(normal_f1, 4),
            "Offensive F1": round(offensive_f1, 4)
        })
        
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "comparative_metrics_table.csv"), index=False)
    print("--- Comparative Metrics Table ---")
    print(summary_df.to_string(index=False))
    return summary_df

def plot_consolidated_confusion_matrices():
    test_df = pd.read_csv("C:/Users/Nate/Documents/pln-hate-speech/data/processed/test.csv")
    ground_truth = test_df["label"].tolist()
    
    distilbert_df = pd.read_csv(os.path.join(RESULTS_DIR, "distilbert_predictions.csv"))
    icl_df = pd.read_csv(os.path.join(RESULTS_DIR, "llm_icl_predictions.csv"))
    lora_df = pd.read_csv(os.path.join(RESULTS_DIR, "lora_predictions.csv"))
    
    predictions_map = {
        "DistilBERT": distilbert_df["predicted_label"].tolist(),
        "LLM Zero-Shot": icl_df["pred_zero_shot"].tolist(),
        "LLM Few-Shot": icl_df["pred_few_shot"].tolist(),
        "LLM PEFT (LoRA)": lora_df["predicted_label"].tolist()
    }
    
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    
    for axis, (model_title, preds) in zip(axes, predictions_map.items()):
        cm = confusion_matrix(ground_truth, preds, normalize="true")
        sns.heatmap(
            cm, 
            annot=True, 
            fmt=".2f", 
            cmap="Blues", 
            cbar=False, 
            ax=axis,
            xticklabels=["Hate", "Norm", "Offn"],
            yticklabels=["Hate", "Norm", "Offn"]
        )
        axis.set_title(model_title, fontsize=12, fontweight="bold")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True Ground")
        
    plt.tight_layout()
    output_plot_path = os.path.join(FIGURES_DIR, "all_models_confusion_matrices.png")
    plt.savefig(output_plot_path, dpi=300)
    plt.close()
    print(f"Consolidated figure saved to: {output_plot_path}")

def extract_qualitative_error_cases():
    test_df = pd.read_csv("data/processed/test.csv")
    distilbert_df = pd.read_csv(os.path.join(RESULTS_DIR, "distilbert_predictions.csv"))
    lora_df = pd.read_csv(os.path.join(RESULTS_DIR, "lora_predictions.csv"))
    
    merged_data = pd.DataFrame({
        "post_id": test_df["post_id"],
        "text": test_df["text"],
        "ground_truth": test_df["label"],
        "pred_distilbert": distilbert_df["predicted_label"],
        "pred_lora": lora_df["predicted_label"]
    })
    
    # False Negatives: True is Hate Speech (0), but predicted as Normal (1)
    false_negatives = merged_data[
        (merged_data["ground_truth"] == 0) & (merged_data["pred_lora"] == 1)
    ].head(5)
    
    # False Positives: True is Normal (1), but predicted as Hate Speech (0)
    false_positives = merged_data[
        (merged_data["ground_truth"] == 1) & (merged_data["pred_lora"] == 0)
    ].head(5)
    
    # Ambiguous / Sarcastic: Both models disagree with Ground Truth
    systematic_errors = merged_data[
        (merged_data["pred_distilbert"] == merged_data["pred_lora"]) & 
        (merged_data["pred_lora"] != merged_data["ground_truth"])
    ].head(5)
    
    false_negatives.to_csv(os.path.join(RESULTS_DIR, "false_negatives_hate.csv"), index=False)
    false_positives.to_csv(os.path.join(RESULTS_DIR, "false_positives_hate.csv"), index=False)
    systematic_errors.to_csv(os.path.join(RESULTS_DIR, "systematic_errors.csv"), index=False)
    print("Qualitative error cases exported successfully.")

if __name__ == "__main__":
    load_metrics_table()
    plot_consolidated_confusion_matrices()
    extract_qualitative_error_cases()