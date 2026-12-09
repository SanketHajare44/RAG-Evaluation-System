import json
import os
import time
import re

from dotenv import load_dotenv
from google.genai.errors import ServerError, ClientError

from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval
)
from deepeval.models import GeminiModel


load_dotenv()


# Load evaluation dataset
with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]


evaluated_results = []


# Configure Gemini
gemini_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY")
)


# Retry mechanism
def measure_with_retry(metric, test_case, max_retries=5):

    for attempt in range(max_retries):

        try:
            metric.measure(test_case=test_case)
            return

        except (ServerError, ClientError) as error:

            error_message = str(error)

            if "503" in error_message:
                wait_time = min(10 * (2 ** attempt), 120)

            elif "429" in error_message:

                match = re.search(
                    r"retry in (\d+(?:\.\d+)?)s",
                    error_message,
                    re.IGNORECASE
                )

                if match:
                    wait_time = float(match.group(1)) + 5
                else:
                    wait_time = min(60 * (2 ** attempt), 300)

            else:
                raise

            if attempt == max_retries - 1:
                raise

            print(
                f"Gemini API error. "
                f"Retrying in {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)

# Evaluation loop
for i, result in enumerate(results, start=1):

    print(f"\nEvaluating test {i}/{len(results)}")

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=[result["context"]]
    )

    # Configure metrics
    answer_relevancy = AnswerRelevancyMetric(
        threshold=0.7,
        model=gemini_model
    )

    faithfulness = FaithfulnessMetric(
        threshold=0.7,
        model=gemini_model
    )

    context_relevancy = ContextualRelevancyMetric(
        threshold=0.7,
        model=gemini_model
    )

    correctness = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually correct "
            "based on the expected output."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        threshold=0.7,
        model=gemini_model
    )

    # Execute metrics
    measure_with_retry(answer_relevancy, test_case)
    measure_with_retry(faithfulness, test_case)
    measure_with_retry(context_relevancy, test_case)
    measure_with_retry(correctness, test_case)

    # Collect results
    evaluated_result = {
        **result,

        "answer_relevancy": answer_relevancy.score,
        "faithfulness": faithfulness.score,
        "context_relevancy": context_relevancy.score,
        "correctness": correctness.score,

        "passed": {
            "answer_relevancy": answer_relevancy.is_successful(),
            "faithfulness": faithfulness.is_successful(),
            "context_relevancy": context_relevancy.is_successful(),
            "correctness": correctness.is_successful()
        }
    }

    evaluated_results.append(evaluated_result)

    # Save after every completed test
    with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:

        for item in evaluated_results:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Display scores
    print("Answer Relevancy  :", answer_relevancy.score)
    print("Faithfulness      :", faithfulness.score)
    print("Context Relevancy :", context_relevancy.score)
    print("Correctness       :", correctness.score)

    time.sleep(5)


print("\nEvaluation completed!")
print("Results saved to evaluated_results1.jsonl")