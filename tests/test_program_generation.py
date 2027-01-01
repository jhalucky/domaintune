from domaintune.inference.hybrid_predictor import _generate_program
from domaintune.inference.model_loader import load_model

model, tokenizer = load_model()

context = """
Revenue was 800 million.
Net income was 120 million.
"""

question = "What is the net profit margin?"

program = _generate_program(
    model=model,
    tokenizer=tokenizer,
    context=context,
    question=question,
)

print("\nGenerated FinQA program:")
print(program)
