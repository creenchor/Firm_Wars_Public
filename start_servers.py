import subprocess

def run_commands():
    commands = [
        ["poetry", "run", "streamlit", "run", "web_interface.py"],
        ["poetry", "run", "python", "web_root.py"]
    ]

    processes = []
    for cmd in commands:
        # Launch each command as its own process
        p = subprocess.Popen(cmd)
        processes.append(p)


    # Optional: wait for processes to finish
    for p in processes:
        p.wait()

if __name__ == "__main__":
    run_commands()