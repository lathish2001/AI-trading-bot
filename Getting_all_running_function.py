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

    # Wait for the page to load by looking for any <a> tag (you can adjust this if needed)
    try:
        WebDriverWait(driver, 20).until(EC.presence_of_element_located((By.TAG_NAME, "a")))  # Wait for an <a> tag to appear
        time.sleep(5)  # Allow the page to settle after loading

        # Save the page source (HTML) to a file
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
    # Try to identify button-like elements that may correspond to download links
    download_buttons = []
    elements = driver.find_elements(By.XPATH, "//a[contains(@href, '.exe') or contains(@href, '.msi') or contains(@href, 'download')]")
    
    # Heuristic: Prioritize elements with download-related text
    for element in elements:
        href = element.get_attribute('href')
        text = element.text.lower()
        
        # Check if the link text contains "download", "install", "get", etc.
        if 'download' in text or 'get' in text or 'install' in text:
            download_buttons.append(urljoin(official_site, href))
            
    return download_buttons

# Function to download the software
def download_software(software_name):
    print(f"Searching for {software_name} download link...")

    # Get official site
    official_site = get_official_site_link(software_name)
    print(f"Official site found: {official_site}")

    # Initialize the browser to fetch dynamically generated content
    driver = init_driver()
    driver.get(official_site)
    time.sleep(5)  # Allow time for dynamic content to load

    # Try to find download buttons using AI-enhanced logic
    download_links = find_download_buttons(driver, official_site)

    if not download_links:
        print("No download buttons found. Saving the page as HTML and searching again...")
        save_page_as_html(official_site, "saved_page.html")

        # Open the saved HTML file and parse it
        with open("saved_page.html", 'r', encoding='utf-8') as file:
            page_content = file.read()

        # Use BeautifulSoup to parse the HTML and extract the download link
        soup = BeautifulSoup(page_content, 'html.parser')
        download_links = soup.find_all('a', href=True)

        # Look for Windows download links (win64 or win32)
        for link in download_links:
            href = link['href']
            if 'win64' in href or 'win32' in href:  # Look for Windows download links
                download_links.append(href)

    if download_links:
        # Check for system architecture (32-bit or 64-bit)
        system_arch = platform.architecture()[0]
        print(f"System Architecture: {system_arch}")

        # Select appropriate link based on system architecture
        download_url = None
        for link in download_links:
            # Ensure the URL is valid (if it starts with //, add https:)
            if link.startswith("//"):
                link = "https:" + link
            elif not link.startswith("https://"):
                link = "https://" + link  # Ensure the URL starts with https://

            if '64' in link and system_arch == '64bit':
                download_url = link
                break
            elif '32' in link and system_arch == '32bit':
                download_url = link
                break

        if not download_url:
            download_url = download_links[0]  # Fallback if no specific architecture match

        # Set download path to 'downloads' folder
        downloads_folder = os.path.join(os.getcwd(), 'downloads')
        if not os.path.exists(downloads_folder):
            os.makedirs(downloads_folder)

        # Sanitize the filename to remove invalid characters
        file_name = download_url.split("/")[-1].split("?")[0]  # Remove query parameters
        file_name = file_name.replace("&", "_").replace("=", "_").replace("?", "_")  # Replace special characters
        download_path = os.path.join(downloads_folder, file_name)

        # Download the file
        print(f"Downloading from: {download_url}")
        download_response = requests.get(download_url)

        with open(download_path, 'wb') as file:
            file.write(download_response.content)
        print(f"Download complete: {file_name}")
        
        # Install the downloaded software
        install_software(download_path)
    else:
        print("No valid .exe or .msi download links found on the official site.")

# Function to install the software
def install_software(file_path):
    print(f"Installing {file_path}...")

    # Install the downloaded software (admin privileges might be required)
    if platform.system() == 'Windows':
        subprocess.run([file_path], check=True)  # Run the installer
    else:
        print("Installation on non-Windows OS is not supported in this script.")

    print("Installation complete.")

# Main logic
if __name__ == "__main__":
    software_name = input("Enter the software name: ")
    download_software(software_name)
