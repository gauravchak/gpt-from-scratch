import os
import requests

# The Tiny Shakespeare dataset
data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
data_path = "input.txt"

if not os.path.exists(data_path):
    print("Downloading Tiny Shakespeare...")
    with open(data_path, 'w', encoding='utf-8') as f:
        f.write(requests.get(data_url).text)

# Load the text
with open(data_path, 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Dataset length: {len(text)} characters")
