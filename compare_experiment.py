import json

with open("experiment_v1.jsonl", "r", encoding="utf-8") as file:
    # content = file.read()
    # k3 = json.loads(content)

    k3 = json.load(file)

with open("experiment_v2.jsonl", "r", encoding="utf-8") as file:
    # content = file.read()
    # k2 = json.loads(content)

    k2 = json.load(file)


with open("experiment_v3.jsonl", "r", encoding="utf-8") as file:
    # content = file.read()
    # k1 = json.loads(content)

    k1 = json.load(file)


print("\n=================== All Experiments ==================\n")

print(
    f"{'metric' :<22}"
    f"{'k = 3'  :<10}"
    f"{'k = 2'  :<10}"
    f"{'k = 1'  :<10}"
    )
print("-"*55)

for metric in k3["metrics"]:
    score_k3 = k3["metrics"][metric]
    score_k2 = k2["metrics"][metric]
    score_k1 = k1["metrics"][metric]

    print(
        f"{metric.replace("_", " ").title() :<22}"
        f"{score_k3:<10.2f}"
        f"{score_k2:<10.2f}"
        f"{score_k1:<10.2f}"
    )

print("-"*55)
print("\n")