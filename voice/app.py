"""HTTP-интерфейс голосового ассистента."""

import asyncio
import wave
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile

from voice import asr, clinic
from voice.assistant import Assistant, InvalidAudio, Journal, Templates, Turn, TurnError


@asynccontextmanager
async def lifespan(app: FastAPI):
    facts = await clinic.get_facts()
    doctors = await clinic.get_doctors()
    recognizer = await asyncio.to_thread(asr.make_recognizer)
    templates = await asyncio.to_thread(Templates, doctors)
    assistant = Assistant(recognizer, facts, templates, doctors)
    app.state.assistant = assistant
    try:
        yield
    finally:
        await assistant.close()


app = FastAPI(title="Голосовой ассистент стоматологии", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def validate_wav(data: bytes) -> None:
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            size = wav.getnframes() * wav.getnchannels() * wav.getsampwidth()
            if not size or not wav.getframerate() or size > len(data):
                raise InvalidAudio("Пустая или повреждённая запись")
            if len(wav.readframes(wav.getnframes())) != size:
                raise InvalidAudio("Неполная запись")
    except (wave.Error, EOFError) as error:
        raise InvalidAudio("Ожидается WAV") from error


@app.post("/turns")
async def create_turn(
    request: Request,
    session_id: Annotated[str, Form()],
    audio: Annotated[UploadFile, File()],
) -> dict:
    if not session_id.strip():
        raise HTTPException(422, "Не указан идентификатор разговора")
    data = await audio.read()
    try:
        validate_wav(data)
        return await request.app.state.assistant.turn(session_id, data)
    except InvalidAudio as error:
        raise HTTPException(422, str(error)) from error
    except TurnError as error:
        raise HTTPException(502, str(error)) from error


def find_turn(request: Request, turn_id: str) -> Turn:
    turn = request.app.state.assistant.turns.get(turn_id)
    if turn is None:
        raise HTTPException(404, "Ход не найден")
    return turn


@app.get("/turns/{turn_id}")
async def journal(request: Request, turn_id: str) -> Journal:
    return find_turn(request, turn_id).journal


@app.get("/sessions/{session_id}/messages")
async def messages(request: Request, session_id: str) -> list[dict]:
    session = request.app.state.assistant.sessions.get(session_id)
    return session.messages if session else []


@app.get("/audio/{name}.wav")
async def audio_response(request: Request, name: str) -> Response:
    audio = request.app.state.assistant.background_audio.get(name)
    if audio is None:
        audio = find_turn(request, name).audio
    return Response(audio, media_type="audio/wav")
