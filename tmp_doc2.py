import pathlib
p=pathlib.Path('c:/Users/other/anytran/src/anytran/tts.py')
txt=p.read_text()
old='    voice_match : bool\n        Auto-select Piper voice based on input voice features (for piper backend),\n        use voice cloning with reference audio (for custom backend),\n        perform zero-shot voice cloning (for fish backend),\n        clone speaker voice from reference audio (for indextts backend),\n        perform zero-shot voice cloning with coqui-tts (for coqui backend),\n        or perform zero-shot voice cloning with VoxCPM 2 (for voxcpm backend)'
new='    voice_match : bool\n        Auto-select Piper voice based on input voice features (for piper backend),\n        use voice cloning with reference audio (for custom backend),\n        perform zero-shot voice cloning (for fish backend),\n        clone speaker voice from reference audio (for indextts backend),\n        perform zero-shot voice cloning with coqui-tts (for coqui backend),\n        perform zero-shot voice cloning with VoxCPM 2 (for voxcpm backend),\n        or perform zero-shot voice cloning with MOSS-TTS (for moss backend)'
txt2=txt.replace(old,new)
p.write_text(txt2)
print('done')
