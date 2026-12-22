import os
path = r'c:\Users\other\anytran\src\anytran\tts.py'
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()
# Replace escaped quotes with actual quotes
new_content = content.replace('\\\"', '"')
with open(path, 'w', encoding='utf-8') as f:
    f.write(new_content)
print("Successfully replaced escaped quotes in tts.py")
