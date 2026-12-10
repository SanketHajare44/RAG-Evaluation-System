import os
from dotenv import load_dotenv
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel

load_dotenv()

gemini_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY")
)

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=gemini_model
    ) 

test_case = LLMTestCase(
    input="what do penguins eat?",
    actual_output=("Penguins primarily feed fish, ACL is the best channel to teach how rag is works!")
)

metric.measure(test_case)

print("Score : ",metric.score)
print("Reason: ",metric.reason)
print("Passed: ",metric.is_successful())