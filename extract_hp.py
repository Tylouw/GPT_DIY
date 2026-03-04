# import pandas as pd

# # Load the CSV file
# df = pd.read_csv("harry_potter_books.csv")

# # Concatenate all text entries into a single string
# all_text = " ".join(df["text"].astype(str))

# # Save the concatenated text to a .txt file
# with open("harry_potter_books.txt", "w", encoding="utf-8") as f:
#     f.write(all_text)

import pandas as pd

# Load the CSV file
df = pd.read_csv("harry_potter_books.csv")

# Concatenate all text entries into a single string
all_text = " ".join(df["text"].astype(str))

# Replace ". `" with a newline character
all_text = all_text.replace("    ", "\n")
all_text = all_text.replace("  ", "\n")
all_text = all_text.replace(". `", ".\n`")

# Save the modified text to a .txt file
with open("harry_potter_books copy 2.txt", "w", encoding="utf-8") as f:
    f.write(all_text)