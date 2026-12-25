"""Print the already-generated held-out evaluation without retraining on test data."""
import json
from config import load_config, artifact_dir

def main():
    report = json.loads((artifact_dir(load_config()) / "evaluation.json").read_text())
    print("Synthetic chronological held-out evaluation:")
    print(f"{'Variant':34s} {'AP':>7} {'Precision':>10} {'Recall':>7} {'F1':>7} {'Cost INR':>10}")
    for name, result in report["variants"].items():
        r=result["test"]
        print(f"{name:34s} {r['average_precision']:7.3f} {r['precision']:10.3f} "
              f"{r['recall']:7.3f} {r['f1']:7.3f} {r['estimated_error_cost_inr']:10,d}")

if __name__ == "__main__":
    main()
