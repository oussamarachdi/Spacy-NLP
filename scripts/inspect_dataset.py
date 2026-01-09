import json
from collections import Counter

label_counter = Counter()
total = 0

with open("data/Entity Recognition in Resumes.json", encoding="utf-8") as f:
    for line in f:
        total += 1
        record = json.loads(line)
        for ann in record["annotation"]:
            if ann.get("label"):
                for l in ann["label"]:
                    label_counter[l] += 1

print("Total resumes:", total)
print("\nLabel distribution:")
for label, count in label_counter.most_common():
    print(f"{label:25s} -> {count}")
