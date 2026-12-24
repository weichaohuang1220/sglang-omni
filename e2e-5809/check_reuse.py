"""Send the issue 5809 request sequence to a running Qwen3-Omni server."""

import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave

PORT = sys.argv[1] if len(sys.argv) > 1 else "8000"
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def body(request_id, modalities, stream):
    return {
        "model": "qwen3-omni",
        "request_id": request_id,
        "modalities": list(modalities),
        "audio": {"format": "wav"},
        "max_tokens": 12,
        "talker_max_new_tokens": 60,
        "temperature": 0,
        "stream": stream,
        "messages": [{"role": "user", "content": "Say hello."}],
    }


def post(payload):
    request = urllib.request.Request(
        URL, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=300)


def ask(request_id, modalities=("text", "audio")):
    label = f"{request_id} {'+'.join(modalities)}"
    try:
        with post(body(request_id, modalities, stream=False)) as response:
            message = json.load(response)["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        print(f"{label}: HTTP {error.code} {error.read().decode()[:300]}", flush=True)
        return
    audio, got = message.get("audio"), "no audio"
    if audio:
        with wave.open(io.BytesIO(base64.b64decode(audio["data"]))) as reader:
            got = f"{reader.getnframes() / reader.getframerate():.2f} s of audio"
    print(f"{label}: HTTP 200, {got}, text={message.get('content')!r}", flush=True)


def ask_stream(request_id):
    label = f"{request_id} text+audio stream"
    chunks, audio_bytes, error = 0, 0, None
    try:
        with post(body(request_id, ("text", "audio"), stream=True)) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                if "error" in event:
                    error = event["error"]
                    continue
                for choice in event.get("choices", []):
                    audio = (choice.get("delta") or {}).get("audio")
                    if audio and audio.get("data"):
                        chunks += 1
                        audio_bytes += len(base64.b64decode(audio["data"]))
    except urllib.error.HTTPError as http_error:
        print(f"{label}: HTTP {http_error.code} {http_error.read().decode()[:300]}", flush=True)
        return
    status = f"error event {error}" if error else "no error event"
    print(f"{label}: HTTP 200, {chunks} audio chunks, {audio_bytes} audio bytes, {status}", flush=True)


# The issue's sequence, then the same reuse through the streaming path.
ask("a")
ask("b")
ask("a")
ask("a", ["text"])
ask("c")
ask_stream("s")
ask_stream("s")
ask("a")
