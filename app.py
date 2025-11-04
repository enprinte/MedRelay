import os, httpx, json
from fastapi import FastAPI, Form
from fastapi.responses import PlainTextResponse
from twilio.twiml.voice_response import VoiceResponse
from twilio.rest import Client

app = FastAPI()

# ENV (you'll add in Render's dashboard)
TWILIO_SID   = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ALERT_SMS_TO   = os.getenv("ALERT_SMS_TO")            # +61...
# Use a Messaging Service (recommended) OR a raw Twilio SMS number:
MSG_SERVICE_SID = os.getenv("TWILIO_MSG_SERVICE_SID") # starts with MG...
ALERT_SMS_FROM  = os.getenv("ALERT_SMS_FROM")         # optional fallback +61...

tw = Client(TWILIO_SID, TWILIO_TOKEN)

GREETING = ("Hi, the doctor is currently with a patient. "
            "Please say your full name, the best callback number, "
            "your reason for calling, and how urgent it feels. "
            "This call may be recorded so the doctor can review it. "
            "After the beep you can speak for up to two minutes, then hang up.")

@app.get("/healthz")
def healthz(): return {"ok": True}

# 1) Twilio hits this when a call arrives
@app.post("/voice/incoming", response_class=PlainTextResponse)
def voice_incoming():
    vr = VoiceResponse()
    vr.say(GREETING)
    vr.record(play_beep=True, max_length=120, transcribe=False,
              recording_status_callback="/voice/done")
    vr.hangup()
    return str(vr)

# 2) Twilio posts here when the recording is ready
@app.post("/voice/done", response_class=PlainTextResponse)
async def voice_done(
    RecordingUrl: str = Form(...),
    From: str = Form(None),
    Caller: str = Form(None),
):
    # a) download the mp3
    async with httpx.AsyncClient(timeout=90) as http:
        r = await http.get(RecordingUrl + ".mp3",
                           auth=(TWILIO_SID, TWILIO_TOKEN))
        audio = r.content

    # b) transcribe
    transcript = await transcribe(audio)

    # c) summarise & triage (JSON)
    data = await summarise(transcript, Caller or From)

    # d) build concise SMS
    sms = (
        f"Missed call: {data.get('caller_name','Unknown')} ({data.get('callback_number','Unknown')})\n"
        f"Source: {data.get('source','Other')} | Urgency: {data.get('urgency','MED')}\n"
        f"Reason: {data.get('reason_for_call','')[:140]}; Duration: {data.get('duration_of_symptoms','Unknown')}\n"
        f"Red flags: {data.get('red_flags','None')}"
    )[:480]

    # e) send SMS (prefer Messaging Service; fallback to from-number)
    if MSG_SERVICE_SID:
        tw.messages.create(to=ALERT_SMS_TO, messaging_service_sid=MSG_SERVICE_SID, body=sms)
    else:
        tw.messages.create(to=ALERT_SMS_TO, from_=ALERT_SMS_FROM, body=sms)

    if str(data.get("urgency","")).upper() == "HIGH":
        note = "Safety note: If the caller is in immediate danger, advise calling 000."
        if MSG_SERVICE_SID:
            tw.messages.create(to=ALERT_SMS_TO, messaging_service_sid=MSG_SERVICE_SID, body=note)
        else:
            tw.messages.create(to=ALERT_SMS_TO, from_=ALERT_SMS_FROM, body=note)

    return "OK"

# ---- helpers ----
async def transcribe(audio_bytes: bytes) -> str:
    async with httpx.AsyncClient(timeout=90) as http:
        resp = await http.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            data={"model": "whisper-1"},
            files={"file": ("call.mp3", audio_bytes, "audio/mpeg")},
        )
    resp.raise_for_status()
    return resp.json().get("text","").strip()

PROMPT = """
You are a medical call-intake summariser. Return ONLY strict JSON:
{
  "caller_name": "string or 'Unknown'",
  "callback_number": "string or 'Unknown'",
  "source": "ED referral | Phone call from nurse | Phone call from GP | Patient/Family | Other",
  "reason_for_call": "concise (<=140 chars)",
  "duration_of_symptoms": "string or 'Unknown'",
  "red_flags": "None or comma list",
  "urgency": "LOW | MED | HIGH"
}
Rules: If danger signs (chest pain, shortness of breath, severe bleeding, collapse, altered consciousness) → urgency=HIGH.
If identity/number missing say 'Unknown'. Keep reason concise.
"""

async def summarise(transcript: str, caller: str) -> dict:
    msg = f"Caller: {caller}\nTranscript:\n{transcript}\n\n{PROMPT}"
    async with httpx.AsyncClient(timeout=90) as http:
        r = await http.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}","Content-Type":"application/json"},
            json={"model":"gpt-4o-mini","temperature":0.2,
                  "messages":[
                    {"role":"system","content":"Return only valid JSON. No extra text."},
                    {"role":"user","content":msg}
                  ]}
        )
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(content)
    except Exception:
        return {"caller_name":"Unknown","callback_number":"Unknown","source":"Other",
                "reason_for_call": transcript[:140],
                "duration_of_symptoms":"Unknown","red_flags":"None","urgency":"MED"}
