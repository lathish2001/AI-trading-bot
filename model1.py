from transformers import pipeline

# Load the pre-trained zero-shot classification model
intent_recognizer = pipeline("zero-shot-classification")

# Load GPT-2 for conversational responses
nlp = pipeline("text-generation", model="gpt2")

# Function to generate advanced response based on user input
def generate_response(prompt):
    # Limit the response to make it more relevant
    response = nlp(prompt, max_length=50, num_return_sequences=1)[0]['generated_text']
    return response.strip()

# Function to handle user input and determine intent
def handle_user_input(user_input):
    global last_action, last_command

    # Recognize the intent of the user input
    intent = intent_recognizer(user_input, candidate_labels=["launch_application", "search_file", "search_folder", "download", "greeting"])[
        "labels"][0]
    print(f"Recognized Intent: {intent}")

    # Check for the 'greeting' intent
    if intent == "greeting":
        print("Bot: Hello! How can I assist you today?")
        last_action = "conversation"
        last_command = user_input

    # Handle actions like download, open application, search, etc.
    elif intent == "download":
        search_term = " ".join(user_input.split()[1:]).strip()  # Get software name
        if search_term:
            print(f"Starting the download process for: {search_term}")
            download_software(search_term)
        else:
            print("Error: No software name provided for download.")
        
        # Update context
        last_action = intent
        last_command = search_term

    elif intent in ["launch_application", "search_file", "search_folder"]:
        search_term = " ".join(user_input.split()[1:]).strip()
        if search_term:
            open_application_or_file(search_term)
        else:
            print("Error: No search term provided.")
        
        # Update context
        last_action = intent
        last_command = search_term

    else:
        # For intents where GPT-2 should respond
        if last_action != "download" and last_action != "launch_application":
            gpt_response = generate_response(user_input)
            print(f"Bot (generated response): {gpt_response}")
            last_action = "conversation"
            last_command = user_input
        else:
            print("Please provide a specific action or request (e.g., 'download chrome', 'open chrome').")

# Main logic to run the program
if __name__ == "__main__":
    while True:
        user_input = input("Enter a command (e.g., 'download chrome', 'open chrome', 'find report', 'exit'): ").strip().lower()
        if user_input in ["exit", "quit"]:
            print("Exiting the program...")
            break
        else:
            handle_user_input(user_input)
