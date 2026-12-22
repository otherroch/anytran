import pathlib
p=pathlib.Path('c:/Users/other/anytran/src/anytran/tts.py')
txt=p.read_text()
old='    voice_backend : str\n        TTS backend to use: ``"piper"``, ``"gtts"``, ``"custom"``, ``"fish"``, ``"indextts"``, ``"coqui"``, or ``"voxcpm"`` (default: ``"gtts"``)\n    voice_model : str or None\n        Voice model name for TTS (used as the Piper voice when ``voice_backend`` is ``"piper"``,\n        the Qwen3-TTS model when ``voice_backend`` is ``"custom"``, the fish-speech model\n        when ``voice_backend`` is ``"fish"``, the IndexTTS model when ``voice_backend`` is ``"indextts"``,\n        the coqui-tts model when ``voice_backend`` is ``"coqui"``, or the VoxCPM 2 model\n        when ``voice_backend`` is ``"voxcpm"``)'
new='    voice_backend : str\n        TTS backend to use: ``"piper"``, ``"gtts"``, ``"custom"``, ``"fish"``, ``"indextts"``, ``"coqui"``, ``"voxcpm"``, or ``"moss"`` (default: ``"gtts"``)\n    voice_model : str or None\n        Voice model name for TTS (used as the Piper voice when ``voice_backend`` is ``"piper"``,\n        the Qwen3-TTS model when ``voice_backend`` is ``"custom"``, the fish-speech model\n        when ``voice_backend`` is ``"fish"``, the IndexTTS model when ``voice_backend`` is ``"indextts"``,\n        the coqui-tts model when ``voice_backend`` is ``"coqui"``, the VoxCPM 2 model\n        when ``voice_backend`` is ``"voxcpm"``, or the MOSS-TTS model when ``voice_backend`` is ``"moss"``)'
txt2=txt.replace(old,new)
p.write_text(txt2)
print('done')
