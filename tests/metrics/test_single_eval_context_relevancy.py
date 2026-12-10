import os
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

gemini_model = GeminiModel(
    model   = "gemini-3.5-flash-lite",
    api_key = os.getenv("GOOGLE_API_KEY")
)

metric = ContextualRelevancyMetric(
    threshold = 0.7,
    model     = gemini_model
) 

test_case = LLMTestCase(
    input             = "Where do penguins live?", 
    actual_output     = "Penguins live in the Southern Hemisphere in a wide range of environments, including the icy coasts of Antarctica, the cool shores of South America and southern Africa, and the Galapagos Islands near the equator.", 
    retrieval_context = ["Penguins are flightless seabirds that are specially adapted for life in the Southern Hemisphere.  Although people often associate them only with Antarctica, penguins live in a wide range of  environments, including the icy coasts of Antarctica, the cool shores of South America and  southern Africa, and even the Galapagos Islands near the equator."]
)

metric.measure(test_case)

print("Score : ",metric.score)
print("Reason: ",metric.reason)
print("Passed: ",metric.is_successful())