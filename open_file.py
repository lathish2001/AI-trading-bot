import subprocess
import os
import win32com.client  # This is needed to handle .lnk (shortcut) files

# Define file categories based on extensions
VIDEO_EXTENSIONS = ['.mp4', '.mkv', '.avi', '.mov', '.flv']
TEXT_EXTENSIONS = ['.txt', '.docx', '.pdf', '.pptx', '.xlsx', '.rtf']
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.svg']
AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.aac']
SHORTCUT_EXTENSION = '.lnk'  # Define shortcut extension

def categorize_file(file_name):
    """
    Categorizes a file based on its extension.
    Returns the category as a string.
    """
    file_ext = os.path.splitext(file_name)[1].lower()  # Get the file extension
    
    # Check if it's a shortcut (.lnk)
    if file_ext == SHORTCUT_EXTENSION:
        return "Shortcut"
    
    if file_ext in VIDEO_EXTENSIONS:
        return "Video"
    elif file_ext in TEXT_EXTENSIONS:
        return "Text"
    elif file_ext in IMAGE_EXTENSIONS:
        return "Image"
    elif file_ext in AUDIO_EXTENSIONS:
        return "Audio"
    else:
        return "Other"

def resolve_shortcut(shortcut_path):
    """
    Resolves a shortcut (.lnk file) to its target file path.
    Returns the target file path.
    """
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortCut(shortcut_path)
    return shortcut.TargetPath

def search_and_open(item_name, search_path="C:\\"):
    """
    Searches the entire system from the given search path for a file or folder
    with the name `item_name`, categorizes the files/folders, and presents multiple
    options if there are many matches. Opens the selected one in File Explorer.
    """
    item_name_lower = item_name.lower()  # Make search case-insensitive
    matches = []  # List to store all matching results
    paths = []    # List to store the corresponding full paths
    categories = []  # List to store file categories
    
    # Recursively walk through directories
    for root, dirs, files in os.walk(search_path):
        for name in dirs + files:
            if item_name_lower in name.lower():  # Case-insensitive search
                found_path = os.path.join(root, name)
                matches.append(name)  # Add only the name
                paths.append(found_path)  # Store the full path
                categories.append(categorize_file(name))  # Categorize the file/folder
    
    # If there are no matches
    if not matches:
        print(f"Error: '{item_name}' not found on the system.")
        return
    
    # If only one match is found, open it directly
    if len(matches) == 1:
        print(f"Found: {matches[0]} ({categories[0]})")
        selected_item = paths[0]
        
        if categories[0] == "Shortcut":
            # If it's a shortcut, resolve and open the target
            resolved_path = resolve_shortcut(selected_item)
            file_ext = os.path.splitext(resolved_path)[1].lower()  # Check the target file extension
            if file_ext in VIDEO_EXTENSIONS:
                print(f"Resolved shortcut to video file: {resolved_path}")
                subprocess.Popen(['explorer', resolved_path])  # Open the resolved target
            else:
                subprocess.Popen(['explorer', resolved_path])  # Open the resolved target
                print(f"Opening resolved shortcut in File Explorer: {resolved_path}")
        else:
            subprocess.Popen(['explorer', selected_item])  # Use the full path
        print(f"Opening {matches[0]} in File Explorer...")
        return
    
    # If multiple matches are found, ask the user to choose one
    print("Multiple matches found. Please choose one to open:")
    for idx, (match, category) in enumerate(zip(matches, categories), start=1):
        print(f"{idx}. {match} ({category})")  # Show name and category
    
    # Get user selection
    while True:
        try:
            choice = int(input(f"Enter the number of the item you want to open (1-{len(matches)}): "))
            if 1 <= choice <= len(matches):
                selected_item = paths[choice - 1]  # Get the full path from the selected index
                if categories[choice - 1] == "Shortcut":
                    # If it's a shortcut, resolve and open the target
                    resolved_path = resolve_shortcut(selected_item)
                    file_ext = os.path.splitext(resolved_path)[1].lower()  # Check the target file extension
                    if file_ext in VIDEO_EXTENSIONS:
                        print(f"Resolved shortcut to video file: {resolved_path}")
                        subprocess.Popen(['explorer', resolved_path])
                    else:
                        subprocess.Popen(['explorer', resolved_path])
                    print(f"Opening resolved shortcut in File Explorer: {resolved_path}")
                else:
                    subprocess.Popen(['explorer', selected_item])
                    print(f"Opening {selected_item} in File Explorer...")
                break
            else:
                print("Invalid choice. Please select a number between 1 and", len(matches))
        except ValueError:
            print("Invalid input. Please enter a valid number.")

# Get user input for the file or folder name to search
user_input = input('Enter the name of the folder/file to search and open: ')

# Call the function to search and open
search_and_open(user_input)
