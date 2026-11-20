"""
Sanity check for LettuceDetect: CUDA available, model loads, a wrong number is flagged.

    python tests/test_lettucedetect.py
"""

import torch
from lettucedetect.models.inference import HallucinationDetector

print("CUDA:", torch.cuda.is_available())

detector = HallucinationDetector(
    method="transformer",
    model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1",
)

contexts = ["France is a country in Europe. The capital of France is Paris. "
            "The population of France is 67 million."]
question = "What is the capital of France? What is the population of France?"
answer = "The capital of France is Paris. The population of France is 69 million."

# Predict hallucinated spans in the answer based on the context and question
preds = detector.predict(context=contexts, question=question, answer=answer, output_format="spans") 


print("=" * 50)
print(preds)