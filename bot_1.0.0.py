import time
import os
import platform
import requests
import subprocess
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from fuzzywuzzy import fuzz
from transformers import pipeline
import win32com.client  # For resolving .lnk files
import ctypes  # To check for admin rights
import getpass  # For user input to handle password prompts
import spacy
from spacy.matcher import PhraseMatcher

# Initialize the NLP model for intent recognition
intent_recognizer = pipeline("zero-shot-classification")

# Load the spaCy model for better preprocessing and command extraction
nlp = spacy.load("en_core_web_sm")

# Initialize context tracking
last_action = None
last_command = None

# Function to initialize Selenium WebDriver
def init_driver():
    options = webdriver.ChromeOptions()
    options.headless = True  # Run in headless mode (no GUI)
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    return driver

# Function to save the page as an HTML file
def save_page_as_html(url, filename="saved_page.html"):
    driver = init_driver()
    driver.get(url)

    try:
        WebDriverWait(driver, 20).until(EC.presence_of_element_located((By.TAG_NAME, "a")))  # Wait for an <a> tag
        time.sleep(5)  # Allow the page to settle after loading

        page_source = driver.page_source
        with open(filename, 'w', encoding='utf-8') as file:
            file.write(page_source)

        print(f"Page saved as {filename}")

    except Exception as e:
        print("Error:", e)

    driver.quit()

# Function to get the official site link
def get_official_site_link(query):
    driver = init_driver()
    search_url = f"https://www.google.com/search?q={query}+download"
    driver.get(search_url)
    time.sleep(2)  # Allow the page to load

    # Extract the first search result's URL
    first_result = driver.find_element(By.CSS_SELECTOR, 'h3')
    official_site_link = first_result.find_element(By.XPATH, '..').get_attribute('href')

    driver.quit()
    return official_site_link

# AI-enhanced logic to identify download buttons based on label heuristics
def find_download_buttons(driver, official_site):
    download_buttons = []
    elements = driver.find_elements(By.XPATH, "//a[contains(@href, '.exe') or contains(@href, '.msi') or contains(@href, 'download')]")

    for element in elements:
        href = element.get_attribute('href')
        text = element.text.lower()
        if 'download' in text or 'get' in text or 'install' in text:
            download_buttons.append(urljoin(official_site, href))

    return download_buttons

# Function to download the software
def download_software(software_name):
    print(f"Searching for {software_name} download link...")

    # Get official site
    official_site = get_official_site_link(software_name)
    print(f"Official site found: {official_site}")

    driver = init_driver()
    driver.get(official_site)
    time.sleep(5)

    download_links = find_download_buttons(driver, official_site)

    if not download_links:
        print("No download buttons found. Saving the page as HTML and searching again...")

        save_page_as_html(official_site, "saved_page.html")

        with open("saved_page.html", 'r', encoding='utf-8') as file:
            page_content = file.read()

        soup = BeautifulSoup(page_content, 'html.parser')
        download_links = soup.find_all('a', href=True)

        for link in download_links:
            href = link['href']
            if 'win64' in href or 'win32' in href:
                download_links.append(href)

    if download_links:
        system_arch = platform.architecture()[0]
        print(f"System Architecture: {system_arch}")

        download_url = None
        for link in download_links:
            if link.startswith("//"):
                link = "https:" + link
            elif not link.startswith("https://"):
                link = "https://" + link

            if '64' in link and system_arch == '64bit':
                download_url = link
                break
            elif '32' in link and system_arch == '32bit':
                download_url = link
                break

        if not download_url:
            download_url = download_links[0]

        downloads_folder = os.path.join(os.getcwd(), 'downloads')
        if not os.path.exists(downloads_folder):
            os.makedirs(downloads_folder)

        file_name = download_url.split("/")[-1].split("?")[0]
        file_name = file_name.replace("&", "_").replace("=", "_").replace("?", "_")
        download_path = os.path.join(downloads_folder, file_name)

        print(f"Downloading from: {download_url}")
        download_response = requests.get(download_url)

        with open(download_path, 'wb') as file:
            file.write(download_response.content)
        print(f"Download complete: {file_name}")
        
        install_software(download_path)
    else:
        print("No valid .exe or .msi download links found on the official site.")

# Function to check if the script is running with admin privileges
def is_admin():
    try:
        return ctypes.windll.shell32.IsUserAnAdmin() != 0
    except Exception as e:
        return False

# Function to install the software
def install_software(file_path):
    print(f"Installing {file_path}...")

    if not is_admin():
        print("Administrator privileges are required for installation.")
        user_choice = input("Do you want to provide authorization details to proceed? (yes/no): ").strip().lower()
        if user_choice == "yes":
            admin_password = getpass.getpass(prompt="Enter Administrator password: ")
            subprocess.run(f'runas /user:Administrator "{file_path}"', shell=True)
        else:
            print("Proceeding without admin privileges. Installation might fail.")
    else:
        subprocess.run([file_path], check=True)
        print("Installation complete.")

# Function to resolve a .lnk file to its target path
def resolve_shortcut(path):
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortcut(path)
    return shortcut.TargetPath

# Function to search for a file or application
def search_item(item_name, search_path="C:\\", extensions=None):
    item_name_lower = item_name.lower()
    matches = []
    paths = []
    threshold = 80

    for root, dirs, files in os.walk(search_path):
        for name in dirs + files:
            if extensions and not any(name.lower().endswith(ext) for ext in extensions):
                continue
            match_ratio = fuzz.partial_ratio(item_name_lower, name.lower())
            if match_ratio >= threshold:
                matches.append(name)
                paths.append(os.path.join(root, name))

    return matches, paths

# Function to open application or file
def open_application_or_file(item_name):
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

# Function to handle user input and determine intent
def handle_user_input(user_input):
    global last_action, last_command
    
    intent = intent_recognizer(user_input, candidate_labels=["launch_application", "search_file", "search_folder", "download"])[
        "labels"][0]
    print(f"Recognized Intent: {intent}")
    
    search_term = " ".join(user_input.split()[1:]).strip()

    # Context handling: Check if user is asking to continue the last action
    if last_action == intent and last_command:
        search_term = last_command  # Continue with previous action if context matches

    if intent in ["launch_application", "search_file", "search_folder"]:
        if search_term:
            open_application_or_file(search_term)
        else:
            print("Error: No search term provided.")
        
        # Update context
        last_action = intent
        last_command = search_term
        
    elif intent == "download":
        software_name = search_term
        download_software(software_name)

    else:
        print("Unable to recognize the command.")

# Main logic to run the program
if __name__ == "__main__":
    while True:
        user_input = input("Enter a command (e.g., 'download chrome', 'open chrome', 'find report', 'exit'): ").strip().lower()
        if user_input in ["exit", "quit"]:
            print("Exiting the program...")
            break
        else:
            handle_user_input(user_input)

