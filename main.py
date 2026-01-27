import argparse
from detectors.decision_engine import decide

parser = argparse.ArgumentParser()
parser.add_argument("--path", required=True, help="Image or Video Path")
parser.add_argument("--type", required=True, choices=["image", "video"])

args = parser.parse_args()

result = decide(args.path, args.type)

print("\n--- DeepGuard Unified Result ---")
print("Type:", result["type"])
print("Label:", result["label"])
print("Confidence:", result["confidence"], "%")
