import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def compute_classification_metrics(true_labels, predicted_labels):
    target_names = ["hate speech", "normal", "offensive"]
    macro_f1 = f1_score(true_labels, predicted_labels, average="macro")
    detailed_report = classification_report(
        true_labels, 
        predicted_labels, 
        target_names=target_names, 
        output_dict=True
    )
    return {
        "macro_f1": float(macro_f1),
        "report": detailed_report
    }

def save_confusion_matrix(true_labels, predicted_labels, output_image_path):
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    class_names = ["hate speech", "normal", "offensive"]
    matrix = confusion_matrix(true_labels, predicted_labels, normalize="true")
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300)
    plt.close()

def save_metrics_to_json(metrics_dict, output_json_path):
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as file_stream:
        json.dump(metrics_dict, file_stream, indent=4)