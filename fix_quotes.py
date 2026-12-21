with open('src/anytran/tts.py', 'r', encoding='utf-8') as f: content = f.read(); content = content.replace('== \\\
voxcpm\\\', '== \voxcpm\'); with open('src/anytran/tts.py', 'w', encoding='utf-8') as f: f.write(content)
