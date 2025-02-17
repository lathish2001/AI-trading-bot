import os
import subprocess
from fuzzywuzzy import fuzz
from transformers import pipeline
import win32com.client  # For resolving .lnk files

# Initialize the NLP model for intent recognition
intent_recognizer = pipeline("zero-shot-classification")

def recognize_intent(user_input):
    """
    Recognizes the user's intent (e.g., launching an app, searching for a file).
    """
    labels = ["launch_application", "search_file", "search_folder"]
    return intent_recognizer(user_input, candidate_labels=labels)["labels"][0]

def resolve_shortcut(path):
    """
    Resolves a .lnk file to its target path.
    """
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortcut(path)
    return shortcut.TargetPath

def search_item(item_name, search_path="C:\\", extensions=None):
    """
    Searches for an application or file in the given directory.
    Optionally filters by extensions (e.g., ['.exe', '.lnk'] for applications).
    """
    item_name_lower = item_name.lower()
    matches = []
    paths = []
    threshold = 80  # Fuzzy matching threshold

    for root, dirs, files in os.walk(search_path):
        for name in dirs + files:
            if extensions and not any(name.lower().endswith(ext) for ext in extensions):
                continue
            match_ratio = fuzz.partial_ratio(item_name_lower, name.lower())
            if match_ratio >= threshold:
                matches.append(name)
                paths.append(os.path.join(root, name))

    return matches, paths

def open_application_or_file(item_name):
    """
    Tries to open the item first as an application. If not found, it searches for the item as a file.
    """
    # Step 1: Search for the item as an application
    print(f"Searching for the application '{item_name}'...")
    app_matches, app_paths = search_item(item_name, extensions=['.exe', '.lnk'])

    if app_matches:
        if len(app_matches) == 1:
            app_path = app_paths[0]
            if app_path.endswith('.lnk'):
                app_path = resolve_shortcut(app_path)
            subprocess.Popen(app_path)
            print(f"Opening application: {app_matches[0]}")
            return
        else:
            print("Multiple applications found:")
            for idx, match in enumerate(app_matches, start=1):
                print(f"{idx}. {match}")
            try:
                choice = int(input(f"Choose an application to open (1-{len(app_matches)}): "))
                app_path = app_paths[choice - 1]
                if app_path.endswith('.lnk'):
                    app_path = resolve_shortcut(app_path)
                subprocess.Popen(app_path)
                print(f"Opening application: {app_matches[choice - 1]}")
                return
            except (ValueError, IndexError):
                print("Invalid choice. No action taken.")
                return

    # Step 2: If no application is found, search for the item as a file
    print(f"Application not found. Searching for the file '{item_name}'...")
    file_matches, file_paths = search_item(item_name)

    if file_matches:
        if len(file_matches) == 1:
            subprocess.Popen(['explorer', file_paths[0]])
            print(f"Opening file: {file_matches[0]}")
        else:
            print("Multiple files found:")
            for idx, match in enumerate(file_matches, start=1):
                print(f"{idx}. {match}")
            try:
                choice = int(input(f"Choose a file to open (1-{len(file_matches)}): "))
                subprocess.Popen(['explorer', file_paths[choice - 1]])
                print(f"Opening file: {file_matches[choice - 1]}")
            except (ValueError, IndexError):
                print("Invalid choice. No action taken.")
    else:
        print(f"Error: '{item_name}' not found as an application or file.")

def handle_user_input(user_input):
    """
    Handles user input to determine if it's an application or file/folder.
    """
    intent = recognize_intent(user_input)
    print(f"Recognized Intent: {intent}")
    
    # Extract the relevant search term from user input
    search_term = " ".join(user_input.split()[1:]).strip()  # Remove the first word (command)

    if intent in ["launch_application", "search_file", "search_folder"]:
        if search_term:
            open_application_or_file(search_term)
        else:
            print("Error: No search term provided.")
    else:
        print("Unable to recognize the command.")

def main():
    while True:
        user_input = input("Enter a command (e.g., 'open chrome', 'find my report', 'exit'): ").strip().lower()
        if user_input in ["exit", "quit"]:
            print("Exiting the program...")
            break
        handle_user_input(user_input)

# Run the main function
main()
