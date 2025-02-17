import subprocess

def launch_application(app_path):
    subprocess.Popen(app_path)

# Launch Notepad
launch_application("C:\Program Files\Google\Chrome\Application\chrome.exe")

