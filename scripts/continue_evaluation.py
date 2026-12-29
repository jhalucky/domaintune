"""Continue DomainTune evaluation without overwriting existing results."""

import argparse
import json
import time

import evaluate_hybrid as evaluator


def load_existing_results():
    path = evaluator.OUTPUT_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Existing evaluation not found: {path}\n"
            "Run the original evaluator first."
        )

    with path.open(encoding="utf-8") as file:
        saved_data = json.load(file)

    if "results" not in saved_data:
        raise ValueError("Evaluation file has no 'results' field.")

    return saved_data["results"]


def build_result(record, expected_raw):
    answer_type, expected = evaluator.parse_expected(expected_raw)

    return {
        "id": record["id"],
        "status": "failed",
        "answer_type": answer_type,
        "expected": expected_raw,
        "predicted_text": None,
        "predicted_numeric": None,
        "predicted_categorical": None,
        "correct": False,
        "latency_seconds": None,
        "error": None,
    }


def evaluate_record(record, expected_raw):
    result = build_result(record, expected_raw)

    answer_type, expected = evaluator.parse_expected(expected_raw)

    if expected is None:
        result["status"] = "skipped"
        result["error"] = "Missing expected answer"
        return result

    try:
        context, question = evaluator.extract_context_and_question(record)

        start_time = time.perf_counter()
        prediction = evaluator.submit_prediction(context, question)
        latency = time.perf_counter() - start_time

        result["latency_seconds"] = round(latency, 3)
        result["predicted_text"] = prediction
        result["status"] = "success"

        if answer_type == "numeric":
            predicted = evaluator.extract_number(prediction)
            result["predicted_numeric"] = predicted

            if predicted is not None:
                result["correct"] = evaluator.answers_match(
                    predicted, expected
                )

        elif answer_type == "categorical":
            predicted = evaluator.extract_categorical(prediction)
            result["predicted_categorical"] = predicted

            if predicted is not None:
                result["correct"] = predicted == expected

    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"

    return result


def continue_evaluation(delay=1.5):
    processed = evaluator.load_processed_records()
    expected_answers = evaluator.load_expected_answers()
    existing_results = load_existing_results()

    # Validate the source dataset.
    processed_by_id = {}

    for record in processed:
        record_id = record.get("id")

        if not record_id:
            raise ValueError("A processed dataset record has no ID.")

        if record_id in processed_by_id:
            raise ValueError(f"Duplicate dataset ID: {record_id}")

        processed_by_id[record_id] = record

    # Validate saved results before changing anything.
    existing_ids = set()

    for result in existing_results:
        record_id = result.get("id")

        if not record_id:
            raise ValueError("An existing result has no ID.")

        if record_id in existing_ids:
            raise ValueError(
                f"Duplicate ID in existing results: {record_id}"
            )

        if record_id not in processed_by_id:
            raise ValueError(
                f"Unexpected result ID not found in dataset: {record_id}"
            )

        existing_ids.add(record_id)

    missing_records = [
        record
        for record in processed
        if record["id"] not in existing_ids
    ]

    total = len(processed)

    print("\n========== DOMAINTUNE CONTINUATION ==========")
    print(f"Dataset records:             {total}")
    print(f"Existing results preserved:  {len(existing_results)}")
    print(f"Missing records to evaluate: {len(missing_records)}")
    print("Duplicate IDs:               0")
    print("Unexpected IDs:              0")
    print("=============================================\n")

    if not missing_records:
        print("All dataset records already have evaluation results.")
        return

    results = list(existing_results)

    for index, record in enumerate(missing_records, start=1):
        record_id = record["id"]
        expected_raw = expected_answers.get(record_id)

        result = evaluate_record(record, expected_raw)
        results.append(result)

        # Save the entire result set after every attempt.
        summary = evaluator.build_summary(results, total)
        evaluator.save_results(results, summary)

        status = (
            "CORRECT"
            if result["status"] == "success" and result["correct"]
            else "INCORRECT"
            if result["status"] == "success"
            else "SKIPPED"
            if result["status"] == "skipped"
            else "FAILED"
        )

        print(
            f"[{index}/{len(missing_records)}] {status} | "
            f"ID: {record_id} | "
            f"Expected: {expected_raw} | "
            f"Predicted: {result['predicted_text']} | "
            f"Latency: {result['latency_seconds']} | "
            f"Error: {result['error']}"
        )

        if index < len(missing_records) and delay > 0:
            time.sleep(delay)

    summary = evaluator.build_summary(results, total)

    print("\n========== CONTINUATION SUMMARY ==========")
    evaluator.print_summary(summary)
    print(f"\nResults saved to: {evaluator.OUTPUT_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Continue DomainTune evaluation without overwriting results."
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay between inference requests (default: 1.5 seconds).",
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative.")

    continue_evaluation(delay=args.delay)


if __name__ == "__main__":
    main()
PY