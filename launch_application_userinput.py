import subprocess
import os

# Dictionary to map app names to their full executable paths
applications = {
    "chrome": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "notepad": "C:\\Windows\\System32\\notepad.exe",
    "explorer": "C:\\Windows\\explorer.exe",
    "firefox": "C:\\Program Files\\Mozilla Firefox\\firefox.exe",
    "edge": "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"
}
import subprocess
import os

def search_and_open(item_name, search_path="C:\\"):
    """
    Searches the entire system from the given search path for a file or folder
    with the name `item_name` and opens it in File Explorer.
    """
    for root, dirs, files in os.walk(search_path):
        # Check if the item_name matches any directory or file in this path
        if item_name.lower() in dirs or item_name.lower() in files:
            # If found, get the full path
            found_path = os.path.join(root, item_name)
            print(f"Found: {found_path}")
            # Open the file or directory in File Explorer
            try:
                subprocess.Popen(['explorer', found_path])
                print(f"Opening {found_path} in File Explorer...")
                return
            except Exception as e:
                print(f"Error opening {found_path}: {e}")
                return
    print(f"Error: {item_name} not found on the system.")

# Get user input for the file or folder name to search
user_input = input('Enter the name of the folder/file to search and open: ')

# Call the function to search and open
search_and_open(user_input)


# Get user input to choose whether they want to launch an app or open a file/folder
action = input("Enter 'app' to launch an application or 'file' to open a file/folder: ").lower()

if action == "app":
    # Get user input for the application name
    user_input = input("Enter the name of the application you want to launch (e.g., chrome, notepad, explorer): ")
    launch_application(user_input)

elif action == "file":
    # Get user input for the file or folder name
    user_input = input('Enter the name of the folder/file to open: ')
    open_in_explorer(user_input)

else:
    print("Error: Invalid choice. Please enter either 'app' or 'file'.")
