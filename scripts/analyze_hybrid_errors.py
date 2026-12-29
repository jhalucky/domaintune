import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = ROOT / "experiments/evaluation/hybrid_evaluation.json"
DATA_PATH = ROOT / "data/processed/test.jsonl"


def load_data():
    results = json.loads(RESULTS_PATH.read_text())["results"]

    records = {}
    with DATA_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record

    return results, records


def get_question(record):
    for message in record["messages"]:
        if message["role"] == "user":
            content = message["content"]
            marker = "\n\nQuestion:\n"
            if marker in content:
                return content.rsplit(marker, 1)[1].strip()
    return "Question unavailable"


def main():
    results, records = load_data()

    failed = [r for r in results if r["status"] == "failed"]
    incorrect = [
        r for r in results
        if r["status"] == "success" and not r["correct"]
    ]

    correct = sum(r["correct"] for r in results)
    print("\n========== ERROR ANALYSIS ==========")
    print(f"Total records:       {len(results)}")
    print(f"Correct:             {correct}")
    print(f"Incorrect:           {len(incorrect)}")
    print(f"Failed inference:    {len(failed)}")
    print(f"End-to-end accuracy: {correct / len(results) * 100:.2f}%")

    print("\n========== FAILURE REASONS ==========")
    errors = Counter(r.get("error") or "Unknown error" for r in failed)

    for error, count in errors.most_common(15):
        print(f"{count:4} | {error[:250]}")

    print("\n========== INCORRECT BY ANSWER TYPE ==========")
    types = Counter(r.get("answer_type") for r in incorrect)

    for answer_type, count in types.items():
        print(f"{answer_type}: {count}")

    print("\n========== INCORRECT EXAMPLES ==========")
    for result in incorrect[:25]:
        record = records.get(result["id"], {})
        print("\nID:", result["id"])
        print("Question:", get_question(record))
        print("Expected:", result["expected"])
        print("Predicted:", result["predicted_text"])

    print("\n========== FAILED EXAMPLES ==========")
    for result in failed[:15]:
        record = records.get(result["id"], {})
        print("\nID:", result["id"])
        print("Question:", get_question(record))
        print("Error:", result.get("error"))


if __name__ == "__main__":
    main()
