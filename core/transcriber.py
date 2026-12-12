import whisper
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL",default="small")

_model = None

def load_model():                                       #downloads model only one time
    global _model
    if _model == None:
        print(f"Loading model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper Loaded Successfully...")
        
    return _model

def trancribe_chunk(chunk_path:str, translate : bool = False)->str:    #for converting audio into text and if something is in hindi it will translate it
    model = load_model()
    
    task = "translate" if translate else "transcribe"
    
    result = model.transcribe(chunk_path, task = task)
    
    return result['text']

def transcribe_all(chunks:list, translate : bool = False)->str:
    full_transcript = ""
    
    for i, chunk in enumerate(chunks):
        print(f"Transcribing Chunk {i+1}")
        text = trancribe_chunk(chunk, translate=translate)
        
        full_transcript += text + " "
        
    print("Transcription Completed")
    return full_transcript
    

