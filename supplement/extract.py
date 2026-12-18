"""Print the IP address of another container on the same Docker bridge network.

Usage: python extract.py <container_name>
"""
import re
import subprocess
import sys


def extract_ip(name):
    out = subprocess.run(["ping", "-c", "1", name], capture_output=True, text=True, check=True).stdout
    # First line looks like: "PING test2 (172.18.0.3) 56(84) bytes of data."
    return re.search(r"\(([\d.]+)\)", out).group(1)


if __name__ == "__main__":
    print(extract_ip(sys.argv[1]))
