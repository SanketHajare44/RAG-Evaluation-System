import os
from dotenv import load_dotenv
from deepeval.metrics import GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
import json

load_dotenv()

# Configure Gemini as the evaluation judge
gemini_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY")
)

metric = GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output is factually correct based on the expected output"
    ),
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    threshold=0.7,
    model=gemini_model
)

test_case = LLMTestCase(
    input="Why can't penguins fly?",
    actual_output="Penguins have wings that evolved into strong, Home and eat the burger.",
    expected_output="Penguins have wings that evolved into strong, stiff flippers adapted for swimming rather than flying."
)

metric.measure(test_case=test_case)

print("Score  :", metric.score)
print("Reason :", metric.reason)
print("Passed :", metric.is_successful())

