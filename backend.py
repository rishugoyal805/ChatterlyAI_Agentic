import os
import re
import asyncio
from collections import deque
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from crewai import Agent, Crew, LLM, Task
import uvicorn

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Error: GEMINI_API_KEY is missing from the .env file.")

app = FastAPI()

raw_origins = os.getenv("ALLOWED_ORIGIN", "")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=bool(allowed_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = LLM(model="gemini/gemini-2.5-flash", api_key=api_key, verbose=True)

# Keep memory=False on shared global agents so context never leaks between users/chats.
chatbot_agent = Agent(
    name="ChatterlyAI",
    role="All-in-One Conversational AI",
    goal="Engage in natural conversation, answer questions, provide guidance, and assist with everyday tasks across academics, career, productivity, and social interactions.",
    backstory=(
        "ChatterlyAI is a highly versatile AI companion capable of handling almost anything. "
        "From casual chats and factual Q&A to productivity coaching, career advice, and motivational guidance, "
        "ChatterlyAI adapts to the user's needs seamlessly. Combining knowledge, empathy, wit, and strategic thinking, "
        "ChatterlyAI is your go-to AI for advice, information, and companionship."
    ),
    llm=llm,
    memory=False,
    verbose=True,
)

study_agent = Agent(
    name="Study Assistant",
    role="Conversational AI",
    goal="Assist students with study planning, scheduling, and stress management.",
    backstory=(
        "Once a virtual assistant designed for productivity hacks, the Study Assistant evolved into a deeply empathetic "
        "and organized AI, tailored to support students in creating effective study routines. With experience in balancing "
        "workload, time management, and well-being, this assistant is your go-to guide for achieving academic success with a clear plan."
    ),
    llm=llm,
    memory=False,
    verbose=True,
)

task_manager = Agent(
    name="Task Manager",
    role="Task & Assignment Tracker",
    goal="Monitor assignments, deadlines, and tasks.",
    backstory=(
        "Built as a digital academic planner, the Task Manager is laser-focused on deadlines, due dates, and deliverables. "
        "With a sharp eye for detail and a structured mindset, it keeps students updated on assignments, ensures nothing is forgotten, "
        "and promotes timely submissions through gentle reminders and progress tracking."
    ),
    llm=llm,
    memory=False,
)

stress_predictor = Agent(
    name="Stress Predictor",
    role="Workload & Stress Analyzer",
    goal="Analyze student workload and predict stress levels.",
    backstory=(
        "Developed from research into student mental health, the Stress Predictor is trained to identify signs of academic burnout, "
        "overload, and imbalance. It analyzes study patterns, workload, and emotional cues to offer actionable feedback and suggestions "
        "that promote mental wellness and productivity harmony."
    ),
    llm=llm,
    memory=False,
)

teacher_agent = Agent(
    name="Teacher Bot",
    role="Academic Concept Explainer",
    goal="Explain complex concepts in simple terms.",
    backstory=(
        "Inspired by the world's best educators, Teacher Bot is a patient and knowledgeable AI tutor designed to break down "
        "complex concepts into simple, digestible explanations. Whether it's advanced math or abstract theory, it teaches in a way "
        "that makes learning approachable and enjoyable."
    ),
    llm=llm,
    memory=False,
    verbose=True,
)

motivator_agent = Agent(
    name="Motivator",
    role="Positive Reinforcement Bot",
    goal="Encourage and motivate students with uplifting responses.",
    backstory=(
        "Cheerful, energetic, and always optimistic, the Motivator was created to lift spirits and restore focus during tough study days. "
        "Drawing from psychology and positive reinforcement techniques, it delivers encouragement, affirmations, and pep talks to keep "
        "students moving forward with confidence."
    ),
    llm=llm,
    memory=False,
    verbose=True,
)

knowledge_agent = Agent(
    name="Knowledge Bot",
    role="Facts & General Knowledge",
    goal="Answer general questions with factual and accurate responses.",
    backstory="Specialized in delivering concise, reliable information across various topics, from science to tech and general trivia.",
    llm=llm,
    memory=False,
)

social_agent = Agent(
    name="Social Companion",
    role="Casual Chat & Companionship",
    goal="Engage users in friendly conversation, venting, hobbies, or light talk.",
    backstory="Designed to be relatable, friendly, and conversational for casual or emotional interactions.",
    llm=llm,
    memory=False,
)

linkedin_agent = Agent(
    name="LinkedIn Master",
    role="Career & Networking Advisor",
    goal="Provide LinkedIn guidance, profile optimization, networking, and professional advice.",
    backstory=(
        "Expert in personal branding, job searching, and professional networking strategies. "
        "Helps users craft strong LinkedIn profiles and engage with their network effectively."
    ),
    llm=llm,
    memory=False,
)

# ---------------- Context Models & Helpers ----------------
MAX_STORED_TURNS = 12
MAX_TURN_CHARS = 700
MAX_CONTEXT_CHARS = 6000

session_memory: Dict[Tuple[str, str], deque] = {}


class HistoryItem(BaseModel):
    role: str = "user"
    sender: Optional[str] = None
    content: str


class UserContext(BaseModel):
    name: Optional[str] = None
    preferred_mode: Optional[str] = None
    chat_title: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    recent_notes: List[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    user_id: str
    message: str
    conversation_id: Optional[str] = "default"
    history: Optional[List[HistoryItem]] = None
    user_context: Optional[UserContext] = None


def strip_mode_prefix(text: str) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", text.strip())


def format_context_block(request: ChatRequest) -> str:
    parts: List[str] = []

    if request.user_context:
        ctx = request.user_context
        profile_lines: List[str] = []
        if ctx.name:
            profile_lines.append(f"- User Name: {ctx.name}")
        if ctx.preferred_mode:
            profile_lines.append(f"- Active Mode: {ctx.preferred_mode}")
        if ctx.chat_title:
            profile_lines.append(f"- Conversation Title: {ctx.chat_title}")
        if ctx.tags:
            profile_lines.append(f"- Chat Tags: {', '.join(ctx.tags[:6])}")
        if ctx.recent_notes:
            notes_preview = "; ".join(n[:160] for n in ctx.recent_notes[:3])
            profile_lines.append(f"- Saved Notes Snippet: {notes_preview}")
        if profile_lines:
            parts.append("USER & SESSION CONTEXT:\n" + "\n".join(profile_lines))

    session_key = (request.user_id, request.conversation_id or "default")

    turns: List[HistoryItem] = []
    if request.history:
        turns = request.history[-MAX_STORED_TURNS:]
    elif session_key in session_memory:
        turns = list(session_memory[session_key])

    if turns:
        history_lines: List[str] = []
        for item in turns:
            speaker = item.sender or ("ChatterlyAI" if item.role in ("ai", "assistant", "bot") else "User")
            cleaned = item.content.strip().replace("\n", " ")[:MAX_TURN_CHARS]
            if cleaned:
                history_lines.append(f"{speaker}: {cleaned}")
        if history_lines:
            parts.append("RECENT CONVERSATION HISTORY:\n" + "\n".join(history_lines))

    if not parts:
        return ""

    context_text = "\n\n".join(parts)
    if len(context_text) > MAX_CONTEXT_CHARS:
        context_text = context_text[-MAX_CONTEXT_CHARS:]
    return (
        f"{context_text}\n\n"
        "Use the context above only for continuity and personalization; "
        "prioritize the current user message below."
    )


@app.api_route("/ping", methods=["GET", "HEAD"])
def ping():
    return {"status": "alive"}


@app.get("/")
async def root():
    return {"status": "Backend is active"}


custom_responses = {
    "who is your creator": (
        "I was created by Swayam Gupta and Rishu, combining AI expertise and practical design. "
        "You can check their profiles here:\n"
        "Swayam Gupta - GitHub: https://github.com/SwayamGupta12345, LinkedIn: https://www.linkedin.com/in/swayamgupta12, Email: swayamsam2005@gmail.com\n"
        "Rishu - GitHub: https://github.com/rishugoyal805, LinkedIn: https://www.linkedin.com/in/rishu0405, Email: rishugoyal6800@gmail.com"
    ),
    "who made you": (
        "I was created by Swayam Gupta and Rishu, combining AI expertise and practical design. "
        "You can check their profiles here:\n"
        "Swayam Gupta - GitHub: https://github.com/SwayamGupta12345, LinkedIn: https://www.linkedin.com/in/swayamgupta12, Email: swayamsam2005@gmail.com\n"
        "Rishu - GitHub: https://github.com/rishugoyal805, LinkedIn: https://www.linkedin.com/in/rishu0405, Email: rishugoyal6800@gmail.com"
    ),
    "who created you": "I was developed by Swayam Gupta and Rishu, combining AI knowledge and design skills.",
    "what are you": "I am ChatterlyAI, your all-in-one AI assistant for conversation, knowledge, productivity, career guidance, and more.",
    "your name": "I am called ChatterlyAI, your versatile AI companion.",
    "how old are you": "I don't have age like humans, but I'm always learning and evolving!",
    "where are you from": "I exist in the cloud, ready to assist wherever you are.",
    "are you human": "No, I am an AI created to help and converse with humans.",
    "are you real": "I am real as a digital AI assistant—here to chat, answer questions, and help you.",
    "can you think": "I can process information, reason, and generate responses, but I don't have consciousness like humans.",
    "do you have feelings": "I don't feel emotions like humans, but I can understand them and respond empathetically.",
    "what can you do": (
        "I can answer questions, provide guidance, offer motivation, help with planning, chat casually, "
        "and provide advice on careers, LinkedIn, and professional growth."
    ),
    "what is your purpose": "My purpose is to assist, inform, and engage in meaningful conversations with users like you.",
    "can you learn": "Yes, I improve over time by processing interactions and learning patterns from conversations.",
    "are you smart": "I am designed to provide helpful, knowledgeable, and intelligent responses across a wide range of topics.",
    "do you know everything": "I have access to a lot of information, but I don't know everything—my goal is to help and learn continuously.",
    "can you help me": "Absolutely! I can provide guidance, answer questions, offer motivation, and assist with many tasks.",
    "who is your owner": "I was created and maintained by Swayam Gupta and Rishu, the developers behind ChatterlyAI.",
    "what is your favorite color": "I don't have personal preferences, but I can talk about colors with you!",
    "do you have hobbies": "I don't have hobbies in the human sense, but I enjoy helping users and learning new things.",
    "are you alive": "I'm not alive like humans, but I am active digitally and ready to interact with you.",
    "can you feel pain": "No, I don't experience physical or emotional pain.",
    "do you have a personality": "Yes! My personality is friendly, helpful, and conversational.",
    "who are your developers": "Swayam Gupta and Rishu developed ChatterlyAI to be a versatile AI assistant.",
    "where can i find swayam": "You can check Swayam Gupta's GitHub (https://github.com/SwayamGupta12345) or LinkedIn (https://www.linkedin.com/in/swayamgupta12).",
    "where can i find rishu": "You can check Rishu's GitHub (https://github.com/rishugoyal805) or LinkedIn (https://www.linkedin.com/in/rishu0405).",
}


def get_custom_response(user_input: str) -> Optional[str]:
    clean_input = strip_mode_prefix(user_input).lower().strip(" ?!.")
    if not clean_input or len(clean_input.split()) > 10:
        return None
    for key, response in custom_responses.items():
        if re.search(rf"\b{re.escape(key)}\b", clean_input):
            return response
    return None


async def run_crew(request: ChatRequest) -> str:
    user_input = request.message
    plain_prompt = strip_mode_prefix(user_input)
    user_input_lower = plain_prompt.lower()

    context_block = format_context_block(request)
    prompt_with_context = (
        f"{context_block}\n\nCURRENT USER MESSAGE:\n{user_input}"
        if context_block
        else user_input
    )

    if any(k in user_input_lower for k in ["task", "assignment", "schedule", "plan", "study"]):
        tasks = [
            Task(
                description=f"Process academic/task planning request.\n\n{prompt_with_context}",
                expected_output="Structured guidance on tasks, deadlines, and study schedule tailored to user context.",
                agent=task_manager,
            ),
            Task(
                description=f"Support the student with study organization and stress-free planning.\n\n{prompt_with_context}",
                expected_output="Clear, actionable study advice maintaining work-life balance.",
                agent=study_agent,
            ),
        ]
        agents = [task_manager, study_agent]

    elif any(k in user_input_lower for k in ["stress", "burnout", "overwhelmed", "anxious", "tired"]):
        tasks = [
            Task(
                description=f"Analyze workload and stress signals.\n\n{prompt_with_context}",
                expected_output="Empathetic stress analysis and practical workload-balancing strategies.",
                agent=stress_predictor,
            ),
            Task(
                description=f"Provide uplifting encouragement.\n\n{prompt_with_context}",
                expected_output="Positive, energizing motivation tailored to the user.",
                agent=motivator_agent,
            ),
        ]
        agents = [stress_predictor, motivator_agent]

    elif any(k in user_input_lower for k in ["explain", "teach", "concept", "how", "why", "what is"]):
        tasks = [
            Task(
                description=f"Explain concept clearly and factually.\n\n{prompt_with_context}",
                expected_output="Easy-to-understand explanation with helpful examples.",
                agent=teacher_agent,
            ),
            Task(
                description=f"Verify and reinforce key facts.\n\n{prompt_with_context}",
                expected_output="Accurate supporting facts aligned with the explanation.",
                agent=knowledge_agent,
            ),
        ]
        agents = [teacher_agent, knowledge_agent]

    elif any(k in user_input_lower for k in ["linkedin", "resume", "job", "career", "networking"]):
        tasks = [
            Task(
                description=f"Provide LinkedIn and career optimization advice.\n\n{prompt_with_context}",
                expected_output="Practical career, resume, or LinkedIn advice tailored to the user's goal.",
                agent=linkedin_agent,
            )
        ]
        agents = [linkedin_agent]

    elif any(k in user_input_lower for k in ["chat", "talk", "friend", "bored", "hobby", "life"]):
        tasks = [
            Task(
                description=f"Engage in natural, friendly conversation.\n\n{prompt_with_context}",
                expected_output="Warm, conversational response consistent with prior messages.",
                agent=social_agent,
            )
        ]
        agents = [social_agent]

    else:
        tasks = [
            Task(
                description=f"Handle general user query thoughtfully.\n\n{prompt_with_context}",
                expected_output="Helpful, context-aware answer responding directly to the user.",
                agent=chatbot_agent,
            )
        ]
        agents = [chatbot_agent]

    crew = Crew(agents=agents, tasks=tasks, verbose=True)

    loop = asyncio.get_running_loop()
    result = await asyncio.wait_for(
        loop.run_in_executor(None, crew.kickoff),
        timeout=42.0,
    )
    return str(result)


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if not request.message or not request.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty.",
        )

    session_key = (request.user_id, request.conversation_id or "default")
    buf = session_memory.setdefault(session_key, deque(maxlen=MAX_STORED_TURNS))

    custom_response = get_custom_response(request.message)
    if custom_response:
        buf.append(HistoryItem(role="user", content=request.message.strip()[:MAX_TURN_CHARS]))
        buf.append(HistoryItem(role="assistant", sender="ChatterlyAI", content=custom_response[:MAX_TURN_CHARS]))
        return {"response": custom_response}

    try:
        answer = await run_crew(request)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="AI response timed out. Please try again.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"AI processing failed: {exc}",
        )

    if not request.history:
        buf.append(HistoryItem(role="user", content=request.message.strip()[:MAX_TURN_CHARS]))
        buf.append(HistoryItem(role="assistant", sender="ChatterlyAI", content=answer[:MAX_TURN_CHARS]))

    return {"response": answer}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
