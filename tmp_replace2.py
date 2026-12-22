import pathlib
p=pathlib.Path('c:/Users/other/anytran/src/anytran/tts.py')
txt=p.read_text()
old='    coqui_model = voice_model\n    voxcpm_model = voice_model'
new='    coqui_model = voice_model\n    voxcpm_model = voice_model\n    moss_model = voice_model'
txt2=txt.replace(old,new)
p.write_text(txt2)
print('done')
