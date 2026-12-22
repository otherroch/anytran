import pathlib
p=pathlib.Path('c:/Users/other/anytran/src/anytran/tts.py')
txt=p.read_text()
old='    use_voxcpm = voice_backend == "voxcpm"\n    piper_voice = voice_model'
new='    use_voxcpm = voice_backend == "voxcpm"\n    use_moss = voice_backend == "moss"\n    piper_voice = voice_model'
txt2=txt.replace(old,new)
p.write_text(txt2)
print('done')
