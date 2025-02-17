import openai

# Initialize OpenAI API key
openai.api_key = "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"

def get_gpt_solution(error_message):
    # Using the new API for openai >= 1.0.0
    response = openai.completions.create(
        model="gpt-3.5-turbo",  # Or gpt-3.5-turbo, depending on your use case
        prompt=f"Here is the error message: {error_message}. What is the possible solution to fix this error?",
        max_tokens=150
    )
    return response['choices'][0]['text'].strip()

# Example usage
error_message = "TypeError: 'NoneType' object is not callable"
solution = get_gpt_solution(error_message)
print(solution)
