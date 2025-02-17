import time
import os
import platform
import requests
import subprocess
import logging
import ctypes
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import re  # For AI-driven filtering

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Initialize Selenium WebDriver with disabled popups
def init_driver():
    options = webdriver.ChromeOptions()
    options.headless = True  # Run in headless mode
    
    # Disable popups and notifications
    prefs = {
        "profile.default_content_setting_values.notifications": 2,  # Disable notifications
        "download.prompt_for_download": False,  # Disable download prompt
        "download.directory_upgrade": True,  # Automatically download files
        "safebrowsing.enabled": True,  # Enable safe browsing
    }
    options.add_experimental_option("prefs", prefs)
    
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    return driver

# Save the page as HTML for parsing
def save_page_as_html(url, filename="saved_page.html"):
    try:
        driver = init_driver()
        driver.get(url)
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.TAG_NAME, "a")))  # Wait for links to load
        page_source = driver.page_source
        with open(filename, 'w', encoding='utf-8') as file:
            file.write(page_source)
        driver.quit()
        logging.info(f"Page saved as {filename}")
    except Exception as e:
        logging.error(f"Error saving page as HTML: {e}")
        driver.quit()

# Detect valid download links in a page
def extract_download_links(page_content, base_url):
    soup = BeautifulSoup(page_content, 'html.parser')
    links = []

    # Find all <a> tags with hrefs
    for tag in soup.find_all(['a', 'button'], href=True):
        href = tag['href']
        text = tag.get_text(strip=True).lower()
        # Look for download-related keywords
        if any(keyword in href.lower() or keyword in text for keyword in ['download', 'setup', 'installer', 'exe', 'msi', 'dmg', 'mac', 'win64', 'win32']):
            full_url = urljoin(base_url, href)
            links.append(full_url)

    return links

# Get the official site link
def get_official_site_link(query):
    try:
        driver = init_driver()
        search_url = f"https://www.google.com/search?q={query}+download"
        driver.get(search_url)
        time.sleep(2)  # Wait for the page to load

        first_result = driver.find_element(By.CSS_SELECTOR, 'h3')
        official_site_link = first_result.find_element(By.XPATH, '..').get_attribute('href')

        driver.quit()
        return official_site_link
    except Exception as e:
        logging.error(f"Error fetching official site link: {e}")
        driver.quit()
        return None

# AI-based Decision to filter the download links based on context
def ai_based_filtering(links, os_type, system_arch):
    # Example heuristic-based AI filtering: prioritize based on keywords and compatibility
    logging.info("AI-based filtering in action...")

    filtered_links = []

    for link in links:
        if os_type == 'Windows':
            if 'win' in link.lower() and (('64' in link and system_arch == '64bit') or ('32' in link and system_arch == '32bit')):
                filtered_links.append(link)
        elif os_type == 'Darwin':  # macOS
            if 'mac' in link.lower():
                filtered_links.append(link)

    # Further AI filtering based on 'free' keyword
    free_links = [link for link in filtered_links if 'free' in link.lower()]
    if free_links:
        logging.info(f"Free links identified: {free_links}")
        return free_links  # Prioritize free versions
    return filtered_links  # If no free version, return filtered results

# Check if download is free
def is_download_free(driver):
    try:
        # Check if there are any 'free' indicators on the page
        free_indicator = driver.find_elements(By.XPATH, "//*[contains(text(), 'free') or contains(text(), 'download now')]")
        return len(free_indicator) > 0
    except Exception as e:
        logging.error(f"Error checking for free download: {e}")
        return False

# Download software
def download_software(software_name):
    # Detect OS and architecture
    os_type = platform.system()
    system_arch = platform.architecture()[0]
    
    logging.info(f"OS: {os_type}, Architecture: {system_arch}")
    
    # Adjust the search query based on OS
    if os_type == 'Windows':
        search_query = f"{software_name} Windows download"
    elif os_type == 'Darwin':  # macOS
        search_query = f"{software_name} macOS download"
    else:
        search_query = f"{software_name} download"  # Default search query for unknown OS
    
    logging.info(f"Searching for: {search_query}")
    
    official_site = get_official_site_link(search_query)
    if not official_site:
        logging.error("Could not find the official site. Exiting.")
        return

    logging.info(f"Official site found: {official_site}")

    # Save the page and parse HTML for download links
    save_page_as_html(official_site, "saved_page.html")
    try:
        with open("saved_page.html", 'r', encoding='utf-8') as file:
            page_content = file.read()

        download_links = extract_download_links(page_content, official_site)

        if not download_links:
            logging.error("No download links found on the page.")
            return

        logging.info(f"Found download links: {download_links}")

        # AI-based filtering for appropriate download links
        filtered_links = ai_based_filtering(download_links, os_type, system_arch)

        if not filtered_links:
            logging.error("No valid download links found.")
            return

        logging.info(f"Filtered and selected links: {filtered_links}")

        # Initialize WebDriver to check the download links for 'free' status
        driver = init_driver()
        driver.get(official_site)
        time.sleep(2)  # Wait for the page to load and dynamic content to render
        
        if not is_download_free(driver):
            logging.warning("The download may not be free. Searching for a free version.")
            filtered_links = [link for link in filtered_links if 'free' in link.lower()]

            if not filtered_links:
                logging.error("No free download link found.")
                return

            logging.info(f"Free download link found: {filtered_links[0]}")
        
        driver.quit()

        # Select appropriate download link from filtered list
        download_url = filtered_links[0]  # Selecting the first filtered link

        logging.info(f"Selected download URL: {download_url}")

        # Define the downloads folder
        downloads_folder = os.path.join(os.getcwd(), 'downloads')
        if not os.path.exists(downloads_folder):
            os.makedirs(downloads_folder)

        # Determine the download file name
        file_name = download_url.split("/")[-1].split("?")[0]
        file_name = file_name.replace("&", "_").replace("=", "_").replace("?", "_")
        download_path = os.path.join(downloads_folder, file_name)

        # Download the file
        logging.info(f"Downloading from: {download_url}")
        response = requests.get(download_url)

        if response.status_code == 200:
            with open(download_path, 'wb') as file:
                file.write(response.content)
            logging.info(f"Downloaded to: {download_path}")
            if os_type == 'Windows' or os_type == 'Darwin':  # Only attempt to install for supported OS
                install_software(download_path, os_type)
        else:
            logging.error(f"Failed to download. Status code: {response.status_code}")
    except Exception as e:
        logging.error(f"Error during download: {e}")

# Install software
def install_software(file_path, os_type):
    try:
        logging.info(f"Installing {file_path}...")
        if os_type == 'Windows':
            if not ctypes.windll.shell32.IsUserAnAdmin():
                logging.warning("Administrator privileges are required for installation.")
                user_response = input("Administrator privileges are required. Do you want to continue? (yes/no): ").strip().lower()
                if user_response == 'yes':
                    ctypes.windll.shell32.ShellExecuteW(None, "runas", file_path, None, None, 1)
                else:
                    logging.info("Installation canceled by the user.")
                    return
            else:
                subprocess.run([file_path], check=True)
        elif os_type == 'Darwin':  # macOS
            subprocess.run(['open', file_path], check=True)
        else:
            logging.warning(f"Automatic installation not supported for OS: {os_type}")
        logging.info("Installation complete.")
    except Exception as e:
        logging.error(f"Error during installation: {e}")

# Main logic
if __name__ == "__main__":
    software_name = input("Enter the software name: ")
    download_software(software_name)
