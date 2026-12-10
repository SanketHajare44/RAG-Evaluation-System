import json
import time

from rag_evaluation_system.rag1.agent import ask
from langchain_google_genai.chat_models import GoogleRateLimitError


INPUT_FILE = "eval_dataset.jsonl"
OUTPUT_FILE = "results3.jsonl"

MAX_RETRIES = 5


def ask_with_retry(question):

    for attempt in range(MAX_RETRIES):

        try:
            return ask(question)

        except GoogleRateLimitError:

            if attempt == MAX_RETRIES - 1:
                raise

            wait_time = 20 * (2 ** attempt)

            print(
                f"Rate limit reached. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


# Load evaluation dataset
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    test_cases = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


total_cases = len(test_cases)

print(f"Total test cases: {total_cases}")

completed = 0
failed = 0

# Process test cases
with open(OUTPUT_FILE, "w", encoding="utf-8") as output_file:

    for index, test_case in enumerate(test_cases, start=1):

        question = test_case["question"]
        expected_answer = test_case["expected_answer"]

        print(f"\n[{index}/{total_cases}] Question: {question}")

        try:

            rag_result = ask_with_retry(question)

            result = {
                "question": question,
                "expected_answer": expected_answer,
                "actual_answer": rag_result["answer"],
                "context": rag_result["context"]
            }

            completed += 1

            print(f"Answer: {rag_result['answer']}")

        except Exception as error:

            failed += 1

            print(f"Failed: {error}")

            result = {
                "question": question,
                "expected_answer": expected_answer,
                "actual_answer": None,
                "context": None,
                "error": str(error)
            }

        # Save each result immediately
        output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        output_file.flush()

        # Delay between questions
        time.sleep(5)


print("\n========== EVALUATION SUMMARY ==========")
print(f"Total questions : {total_cases}")
print(f"Completed       : {completed}")
print(f"Failed          : {failed}")
print(f"Results saved   : {OUTPUT_FILE}")
print("========================================")