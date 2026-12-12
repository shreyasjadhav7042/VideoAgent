import yt_dlp
from pydub import AudioSegment
import os

DOWNLOAD_DIR = 'downloads'
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "extractor_args": {
        "youtube": {
            "player_client": ["default", "-web_embedded"]
            }
        },
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "verbose": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = (
            ydl.prepare_filename(info)
            .replace(".webm", ".wav")
            .replace(".m4a", ".wav")
        )
    return filename

def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"  #converts into .wav
    audio = AudioSegment.from_file(input_path)                        #reads/opens the audio file 
    audio = audio.set_channels(1).set_frame_rate(16000)               #converts into monochannel 16KHz
    audio.export(output_path, format="wav")
    return output_path

def chunk_audio(wav_path:str, chunk_minutes:int=10)->list:
    audio = AudioSegment.from_wav(wav_path)                     #for getting the audio path saved in above function
    chunk_ms = chunk_minutes*60*1000                            #converting video length into miliseconds
    chunks = []
    
    for i, start in enumerate(range(0, len(audio),chunk_ms)):
        chunk = audio[start: start + chunk_ms]                  #creating chunks
        chunk_path = f"{wav_path}_chunk_{i}.wav"                #every chunk will have an index
        chunk.export(chunk_path, format='wav')
        
        chunks.append(chunk_path)
    
    return chunks

def process_input(source:str)->list:
    if source.startswith("http://") or source.startswith("https://"):
        print("URL Detected, Downloading Audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Local video Detected, Converting to wav and downloading...")
        wav_path = convert_to_wav(source)
        
    print("Chunking Audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio Ready - {len(chunks)} Chunks Created.")
    return chunks
        

    