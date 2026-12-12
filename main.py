from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
load_dotenv()

def run_pipeline(source):
    print("Starting AI Video Assistant")
    
    chunks = process_input(source)
    
    transcript = transcribe_all(chunks)
    
    print(f"RAW TRANSCRIPTION: {transcript[:300]}")
    
    title = generate_title(transcript)
    
    summary = summarize(transcript)
    
    action_items = extract_action_items(transcript)
    
    decisions = extract_key_decisions(transcript)
    
    questions = extract_questions(transcript)
    
    rag_chain = build_rag_chain(transcript)
    
    return {
    "title": title,
    "transcript": transcript,
    "summary": summary,
    "action_items": action_items,
    "key_decisions": decisions,
    "open_questions": questions,
    "rag_chain": rag_chain,
    }
    

if __name__ == "__main__":

    print("\n==============================")
    print("      AI VIDEO ASSISTANT")
    print("==============================")

    source = input("\nEnter YouTube URL or video path: ").strip()

    if source:

        try:
            result = run_pipeline(source)

            print("\nTITLE")
            print(result["title"])

            print("\nSUMMARY")
            print(result["summary"])

            print("\nACTION ITEMS")
            print(result["action_items"])

            print("\nKEY DECISIONS")
            print(result["key_decisions"])

            print("\nOPEN QUESTIONS")
            print(result["open_questions"])

            while True:

                question = input(
                    "\nAsk a question about the video (or type exit): "
                ).strip()

                if question.lower() == "exit":
                    break

                if not question:
                    continue

                answer = ask_question(result["rag_chain"], question)

                print("\nANSWER:")
                print(answer)

        except Exception as e:
            print(f"\nError: {e}")

    else:
        print("No source provided.")

    
