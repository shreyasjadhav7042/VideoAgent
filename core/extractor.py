# Actionable items, decisions, questions

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv
load_dotenv()

def get_llm():
    return ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')

def build_chain(system_prompt:str):
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system",system_prompt),("human","{text}")
    ])
    
    return(RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | prompt | llm | StrOutputParser())

def extract_action_items(transcript:str)->str:
    chain = build_chain(
        "You are an expert content analyst. "
        "Analyze the transcript and identify practical action items.\n\n"
        "If the transcript is from a meeting, extract tasks assigned "
        "to people, including owner and deadline if mentioned.\n\n"
        "If the transcript is from a YouTube video, tutorial, news "
        "video, or educational content, identify what the viewer "
        "should do, learn, investigate, or keep in mind based on "
        "the content.\n\n"
        "Only include meaningful and relevant actions. "
        "Do not invent tasks or force action items when none exist.\n\n"
        "Format as a numbered list. "
        "If no actionable items exist, say 'No action items found.'"
        "Do not create generic recommendations, promotional suggestions, "
        "or activities that the speaker did not explicitly suggest or "
        "that are not directly supported by the transcript. "
        "Do not assume viewers need to take action just because a topic "
        "is discussed."
    )
    return chain.invoke(transcript)

def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert content analyst. "
        "For meetings, extract decisions agreed upon by participants. "
        "For YouTube videos, extract the most important key takeaways "
        "and conclusions presented by the speaker. "
        "Do not invent decisions or conclusions. "
        "If none exist, say 'No key decisions found.'"
    )
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert content analyst. "
        "Identify unresolved questions, uncertainties, "
        "or topics requiring further investigation.\n\n"
        "For meetings, extract questions that need follow-up.\n"
        "For YouTube videos, identify important unanswered "
        "questions raised by the content or areas needing "
        "further research.\n\n"
        "Do not generate random questions.\n"
        "If none exist, say 'No open questions found.'"
        "Include important questions that naturally arise from the "
        "speaker's claims and topics that require further investigation. "
        "Do not generate hypothetical or unrelated questions."
    )
    return chain.invoke(transcript)

