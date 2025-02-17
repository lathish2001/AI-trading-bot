from transformers import pipeline
import subprocess
import os
import win32com.client
import mimetypes

# Initialize the NLP model for intent recognition (e.g., using Hugging Face's BERT)
intent_recognizer = pipeline("zero-shot-classification")

# Dictionary to map app names to their full executable paths
applications = {
    "chrome": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "notepad": "C:\\Windows\\System32\\notepad.exe",
    # Add more applications
}

def recognize_intent(user_input):
    """
    Recognizes the user's intent (e.g., launching an app, searching for a file).
    """
    labels = ["launch_application", "search_file", "search_folder"]
    return intent_recognizer(user_input, candidate_labels=labels)["labels"][0]

def launch_application(app_name):
    app_name = app_name.lower()
    if app_name in applications:
        app_path = applications[app_name]
        try:
            subprocess.Popen(app_path)
            print(f"Launching {app_name.capitalize()}...")
        except FileNotFoundError:
            print(f"Error: Could not find the application at {app_path}")
    else:
        print(f"Error: Application '{app_name}' is not in the list of supported apps.")

def search_and_open(item_name, search_path="C:\\"):
    item_name_lower = item_name.lower()
    matches = []
    paths = []
    
    # Search files and folders (same as before)
    for root, dirs, files in os.walk(search_path):
        for name in dirs + files:
            if item_name_lower in name.lower():
                matches.append(name)
                paths.append(os.path.join(root, name))

    if not matches:
        print(f"Error: '{item_name}' not found.")
        return

    # If matches found, display them and open based on user selection
    for idx, match in enumerate(matches, start=1):
        print(f"{idx}. {match}")
    
    choice = int(input(f"Choose a file to open (1-{len(matches)}): "))
    selected_item = paths[choice - 1]
    subprocess.Popen(['explorer', selected_item])
    print(f"Opening {selected_item} in File Explorer...")

def main():
    user_input = input('Enter a command (e.g., "open chrome" or "find my report"): ')
    
    intent = recognize_intent(user_input)
    
    if intent == "launch_application":
        app_name = user_input.split()[-1]  # Assume last word is the app name
        launch_application(app_name)
    elif intent in ["search_file", "search_folder"]:
        search_and_open(user_input)
    else:
        print("Unable to recognize the command.")

# Run the main function
main()
