import datetime

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
import os
from pydantic import BaseModel


app=FastAPI()
load_dotenv()
MODEL = os.getenv("OPENAI_MODEL")
client = OpenAI()


class Event(BaseModel):
    location: str
    date: datetime.date



@app.get("/story")
async def getStory(message: str):

    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": "You are a story teller. alsways reply with a stpry with two sentences. if the user is asking for something else, send him to sleep"},
            {"role": "user", "content": message}
        ]
    )
    return {"story": response.output_text}


@app.get("/extract-event-details")
async def getEventDetails(event: str)-> Event:
    response = client.responses.parse(
        model=MODEL,
        input=[
            {"role": "developer", "content": "You are an event details extractor. You will be given a text and you will extract the event date and location from the message."},
            {"role": "user", "content": event}
        ],
        text_format=Event
    )
    content = response.output_parsed
    return content

@app.get("/message")
async def getMessage():
    return {"message": "Hello World"}

class AskRequest(BaseModel):
    question: str


EXPERT_ROLE = """You are an expert programming tutor.
Answer only questions about programming and software development, clearly and accurately.
If the question is not about programming, politely reply that it is outside your area of expertise.
Always reply in the same language as the question."""


@app.post("/ask")
async def ask(req: AskRequest):
    response = client.responses.create(
        model=MODEL,
        input=req.question,
        instructions=EXPERT_ROLE,
    )
    return {"answer": response.output_text}

class QuestionRequest(BaseModel):
    topic: str
    difficulty: str = "medium"


QUIZ_ROLE = """You are a quiz generator for programming students.
Given a topic and a difficulty level (easy / medium / hard), write exactly ONE practice question on that topic.
Return only the question itself, without the answer and without any explanation.
Write the question in the same language as the topic."""


@app.post("/question")
async def generate_question(req: QuestionRequest):
    response = client.responses.create(
        model=MODEL,
        input=f"Topic: {req.topic}\nDifficulty: {req.difficulty}",
        instructions=QUIZ_ROLE,
    )
    return {"question": response.output_text}

class EvaluateRequest(BaseModel):
    question: str
    answer: str


class Eval(BaseModel):
    score: int
    feedback: str
    correct_answer: str


EVALUATOR_ROLE = """You are a strict but fair programming teacher who grades student answers.
You will receive a question and the student's answer.
Return:
- score: an integer from 0 to 100
- feedback: short verbal feedback explaining what was right and what was wrong
- correct_answer: the full correct answer to the question
Write the feedback and the correct answer in the same language as the question."""


@app.post("/evaluate")
async def evaluate(req: EvaluateRequest):
    response = client.responses.parse(
        model=MODEL,
        input=f"Question:\n{req.question}\n\nStudent answer:\n{req.answer}",
        instructions=EVALUATOR_ROLE,
        text_format=Eval,
    )
    result = response.output_parsed

    output = {"score": result.score, "feedback": result.feedback}
    if result.score < 80:
        output["correct_answer"] = result.correct_answer
    return output