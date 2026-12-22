import pathlib
p=pathlib.Path('c:/Users/other/anytran/src/anytran/tts.py')
txt=p.read_text()
# rename function definition
txt=txt.replace('def moss_tts_tts(text, voice_model, output_wav, reference_audio=None, reference_sample_rate=16000, verbose=False):', 'def moss_tts(text, voice_model, output_wav, reference_audio=None, reference_sample_rate=16000, verbose=False):')
# rename calls in synthesize_tts_pcm
txt=txt.replace('moss_success = moss_tts_tts(', 'moss_success = moss_tts(')
p.write_text(txt)
print('done')
