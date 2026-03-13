# import pandas as pd

# # Load the CSV file
# df = pd.read_csv("harry_potter_books.csv")

# # Concatenate all text entries into a single string
# all_text = " ".join(df["text"].astype(str))

# # Save the concatenated text to a .txt file
# with open("harry_potter_books.txt", "w", encoding="utf-8") as f:
#     f.write(all_text)

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
CORPUS_DIR = BASE_DIR / "data" / "corpora"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

# Load the CSV file
df = pd.read_csv(RAW_DATA_DIR / "harry_potter_books.csv")

# Concatenate all text entries into a single string
all_text = " ".join(df["text"].astype(str))

# Replace ". `" with a newline character
all_text = all_text.replace("    ", "\n")
all_text = all_text.replace("  ", "\n")
all_text = all_text.replace(". `", ".\n`")

# Save the modified text to a .txt file
with open(CORPUS_DIR / "harry_potter_books copy 2.txt", "w", encoding="utf-8") as f:
    f.write(all_text)
