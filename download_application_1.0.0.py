import os
import platform
import subprocess
import time
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urljoin
from serpapi import GoogleSearch  # To use Google Custom Search API (serpapi)

def get_system_architecture():
    """Get the system architecture (32-bit or 64-bit)."""
    return platform.architecture()[0]

def google_search(query):
    """Perform a Google search and return the first result URL."""
    params = {
        "q": query,  # search query
        "api_key": "your_serpapi_key",  # You need to get an API key from SerpAPI
        "engine": "google",
    }
    
    search = GoogleSearch(params)
    results = search.get_dict()
    
    # Return the first link that seems to be from an official source
    if 'organic_results' in results:
        for result in results['organic_results']:
            if "download" in result['title'].lower() or "official" in result['title'].lower():
                return result['link']
    return None

def get_exe_links_from_page_with_selenium(url, arch):
    """Use Selenium to extract all .exe or .msi links from the official download page."""
    # Setup Selenium WebDriver
    options = Options()
    options.add_argument('--headless')  # Run headless to avoid GUI popups
    options.add_argument('--disable-gpu')  # Disable GPU acceleration for headless mode
    
    # Initialize Chrome driver
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    driver.get(url)
    
    # Wait for the page to load completely
    time.sleep(3)  # Adjust the time as needed to ensure the page is fully loaded
    
    download_links = driver.find_elements(By.XPATH, '//a[contains(@href, ".exe") or contains(@href, ".msi")]')
    
    exe_links = []
    for link in download_links:
        href = link.get_attribute("href")
        if "x64" in href and arch == "64bit":
            exe_links.append(urljoin(url, href))  # Join relative URL if necessary
        elif "x32" in href and arch == "32bit":
            exe_links.append(urljoin(url, href))  # Join relative URL if necessary
    
    driver.quit()
    return exe_links

def download_file(url, save_path):
    """Download a file from a given URL to a specified path."""
    try:
        print(f"Attempting to download from {url}...")
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(save_path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=8192):
                    file.write(chunk)
            print(f"Download complete: {save_path}")
            return save_path
        else:
            print(f"Failed to download file. Status code: {response.status_code}")
    except Exception as e:
        print(f"Error during download: {e}")
    return None

def install_application(installer_path):
    """Attempt to install the downloaded application."""
    try:
        print(f"Attempting to install {installer_path}...")
        subprocess.run([installer_path, "/quiet", "/norestart"], check=True)
        print("Installation successful.")
    except Exception as e:
        print(f"Error during installation: {e}")

def main():
    application_name = input("Enter the software name: ").strip()

    # Get the system architecture (32-bit or 64-bit)
    system_arch = get_system_architecture()
    arch = "64bit" if "64" in system_arch else "32bit"
    print(f"System Architecture: {arch}")

    # Perform Google search for official download URL
    search_query = f"{application_name} download"
    official_url = google_search(search_query)
    
    if official_url:
        print(f"Found official site: {official_url}")
        
        # Get all .exe links from the page filtered by architecture using Selenium
        exe_links = get_exe_links_from_page_with_selenium(official_url, arch)
        if exe_links:
            print("Found the following .exe links:")
            for link in exe_links:
                print(link)
            
            # Ask user to confirm which download link to use
            download_confirm = input(f"Do you want to download from one of these links? (y/n): ").strip().lower()
            if download_confirm == 'y':
                valid_url = exe_links[0]  # Default to the first link; refine if needed
                save_path = os.path.join(os.path.expanduser('~'), 'Downloads', f"{application_name}_installer.exe")
                downloaded_file = download_file(valid_url, save_path)
                if downloaded_file:
                    install_application(downloaded_file)
                else:
                    print("Download failed. Exiting.")
            else:
                print("Download canceled.")
        else:
            print("No valid .exe download links found on the official site.")
    else:
        print("No official download URL found via Google search. Exiting.")

if __name__ == "__main__":
    main()
