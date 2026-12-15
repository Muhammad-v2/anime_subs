import os, uuid, json, shutil, subprocess, threading, time, textwrap
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
DEEPGRAM_KEY = os.environ.get("DEEPGRAM_API_KEY", "")
GROQ = "https://api.groq.com/openai/v1"
KEEP_HOURS = 3

BASE = Path("/tmp/jobs")
BASE.mkdir(parents=True, exist_ok=True)
JOBS = {}
UPLOADS = {}
QUEUE = threading.Semaphore(1)  # серии обрабатываются по одной, чтобы не перегружать сервер

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- вспомогательное ----------

def ts(t):
    ms = int(round(max(t, 0) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def split_seg(start, end, text, maxc=42):
    """Режет длинную реплику на куски по 2 строки; время делится пропорционально."""
    lines = textwrap.wrap(text.strip(), maxc) or [""]
    chunks = ["\n".join(lines[i:i + 2]) for i in range(0, len(lines), 2)]
    if len(chunks) == 1:
        return [(start, end, chunks[0])]
    total = sum(len(c) for c in chunks)
    out, t = [], start
    for c in chunks:
        d = (end - start) * len(c) / total
        out.append((t, t + d, c))
        t += d
    return out


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def groq_post(path, **kw):
    for attempt in range(4):
        r = httpx.post(GROQ + path, headers={"Authorization": f"Bearer {GROQ_KEY}"}, timeout=900, **kw)
        if r.status_code == 429:
            time.sleep(20 * (attempt + 1))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"Groq {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("Groq: превышен лимит запросов, попробуй позже")


# ---------- распознавание речи (на выходе — слова с таймингами) ----------

def transcribe_deepgram(audio):
    last = None
    for attempt in range(3):
        try:
            r = httpx.post(
                "https://api.deepgram.com/v1/listen",
                params={"model": "nova-3", "language": "de", "punctuate": "true", "smart_format": "true"},
                headers={"Authorization": f"Token {DEEPGRAM_KEY}", "Content-Type": "audio/mpeg"},
                content=audio.read_bytes(),
                timeout=900,
            )
            if r.status_code >= 500 or r.status_code == 429:
                last = f"Deepgram {r.status_code}"
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Deepgram {r.status_code}: {r.text[:300]}")
            words = r.json()["results"]["channels"][0]["alternatives"][0].get("words", [])
            return [{"text": w.get("punctuated_word") or w["word"], "start": w["start"], "end": w["end"]}
                    for w in words]
        except httpx.HTTPError as e:
            last = str(e)
            time.sleep(5)
    raise RuntimeError(f"Deepgram недоступен: {last}")


def transcribe_groq(audio):
    with open(audio, "rb") as f:
        data = groq_post(
            "/audio/transcriptions",
            files={"file": ("audio.mp3", f, "audio/mpeg")},
            data={
                "model": "whisper-large-v3",
                "language": "de",
                "response_format": "verbose_json",
                "temperature": "0",
                "timestamp_granularities[]": ["word"],
                "prompt": "Dialog aus einer deutschen Anime-Serie.",
            },
        )
    return [{"text": w["word"].strip(), "start": w["start"], "end": w["end"]}
            for w in data.get("words", []) if w["word"].strip()]


def build_cues(words, maxc=84, maxdur=6.0, gap=0.7):
    """Собирает субтитры из слов: реплика появляется ровно с первым словом."""
    cues, cur = [], []

    def flush():
        if cur:
            cues.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                         "text": " ".join(w["text"] for w in cur)})
            cur.clear()

    for w in words:
        if cur:
            prev = cur[-1]
            length = sum(len(x["text"]) + 1 for x in cur)
            if (w["start"] - prev["end"] > gap
                    or length + len(w["text"]) > maxc
                    or w["end"] - cur[0]["start"] > maxdur
                    or (prev["text"][-1:] in ".?!" and length > 25)):
                flush()
        cur.append(w)
    flush()

    for i, c in enumerate(cues):
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + 1
        c["end"] = min(c["end"] + 0.2, nxt - 0.04)
        if c["end"] - c["start"] < 0.8:
            c["end"] = min(c["start"] + 0.8, nxt - 0.04)
        if c["end"] <= c["start"]:
            c["end"] = c["start"] + 0.3
    return cues


def correct(segs, reference, job):
    """Исправляет ошибки распознавания по тексту серии. Тайминги не меняются."""
    reference = reference.strip()
    if not reference or not segs:
        return segs
    B, WIN = 25, 3000
    total_t = segs[-1]["end"] or 1
    for i in range(0, len(segs), B):
        batch = segs[i:i + B]
        job["msg"] = f"Сверка с текстом серии: {i}/{len(segs)}"
        center = int(batch[0]["start"] / total_t * len(reference))
        ref = reference[max(0, center - WIN): center + WIN]
        numbered = "\n".join(f"{j}: {s['text']}" for j, s in enumerate(batch))
        prompt = (
            "Ниже реплики, распознанные из немецкого аниме (с ошибками), и фрагмент "
            "официального текста серии (позиция примерная).\n"
            "Исправь ошибки распознавания (слова, имена, орфографию), опираясь на текст серии. "
            "Если реплики нет в тексте — исправь только очевидные ошибки. Не добавляй и не удаляй реплики, "
            "сохрани порядок.\n"
            'Ответ строго JSON: {"lines": ["...", ...]} — ровно '
            f"{len(batch)} строк.\n\nТЕКСТ СЕРИИ:\n{ref}\n\nРЕПЛИКИ:\n{numbered}"
        )
        try:
            res = groq_post(
                "/chat/completions",
                json={
                    "model": "llama-3.3-70b-versatile",
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            lines = json.loads(res["choices"][0]["message"]["content"])["lines"]
            if len(lines) == len(batch):
                for s, l in zip(batch, lines):
                    if isinstance(l, str) and l.strip():
                        s["text"] = l.strip()
        except Exception:
            pass
    return segs


# ---------- основная обработка ----------

def burn(src, d, job):
    style = ("FontName=DejaVu Sans,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
             "BorderStyle=1,Outline=2,Shadow=0,MarginV=22")
    dur = duration(src) or 1
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
           "-i", str(src),
           "-vf", f"scale=-2:720,subtitles=sub.srt:force_style='{style}'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-threads", "2",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "out.mp4"]
    log = open(d / "ffmpeg.log", "w")
    p = subprocess.Popen(cmd, cwd=d, stdout=subprocess.PIPE, stderr=log, text=True)
    for line in p.stdout:
        if line.startswith("out_time_ms="):
            try:
                t = int(line.split("=")[1]) / 1e6
            except ValueError:
                continue
            pct = min(99, int(t / dur * 100))
            job.update(pct=pct, msg=f"Вшиваю субтитры: {pct}%")
    p.wait()
    log.close()
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + (d / "ffmpeg.log").read_text()[-300:])


def run(jid, src, reference, engine, mode, offset):
    job = JOBS[jid]
    d = BASE / jid
    job.update(status="queued", msg="В очереди…")
    with QUEUE:
        try:
            job.update(status="audio", msg="Извлекаю звук…")
            audio = d / "audio.mp3"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1",
                            "-ar", "16000", "-b:a", "64k", str(audio)], check=True, capture_output=True)
            if engine == "groq" and audio.stat().st_size > 24 * 1024 * 1024:
                raise RuntimeError("Для Groq звук слишком большой (лимит 25 МБ). Используй Deepgram.")

            job.update(status="transcribe", msg="Распознаю речь…")
            words = transcribe_deepgram(audio) if engine == "deepgram" else transcribe_groq(audio)
            if not words:
                raise RuntimeError("Речь не найдена")
            segs = build_cues(words)

            if reference.strip() and GROQ_KEY:
                job.update(status="correct", msg="Сверка с текстом серии…")
                segs = correct(segs, reference, job)

            n, blocks = 1, []
            for s in segs:
                a0, b0 = max(s["start"] + offset, 0), max(s["end"] + offset, 0.3)
                for a, b, c in split_seg(a0, b0, s["text"]):
                    blocks.append(f"{n}\n{ts(a)} --> {ts(max(b, a + 0.3))}\n{c}\n")
                    n += 1
            (d / "sub.srt").write_text("\n".join(blocks), encoding="utf-8")

            if mode == "video":
                job.update(status="burn", msg="Вшиваю субтитры: 0%", pct=0)
                burn(src, d, job)
            job.update(status="done", msg="Готово", has_video=(mode == "video"))
        except subprocess.CalledProcessError as e:
            job.update(status="error", msg="ffmpeg: " + e.stderr.decode(errors="ignore")[-300:])
        except Exception as e:
            job.update(status="error", msg=str(e))
        finally:
            for f in d.glob("input.*"):
                f.unlink(missing_ok=True)
            (d / "audio.mp3").unlink(missing_ok=True)


def cleanup():
    while True:
        time.sleep(600)
        now = time.time()
        for p in BASE.iterdir():
            if now - p.stat().st_mtime > KEEP_HOURS * 3600:
                shutil.rmtree(p, ignore_errors=True)
                JOBS.pop(p.name, None)
                UPLOADS.pop(p.name, None)


threading.Thread(target=cleanup, daemon=True).start()


# ---------- API ----------

@app.get("/")
def health():
    return {"ok": True, "groq_key": bool(GROQ_KEY), "deepgram_key": bool(DEEPGRAM_KEY)}


@app.post("/upload/init")
def upload_init(name: str = "video.mp4"):
    uid = uuid.uuid4().hex[:12]
    d = BASE / uid
    d.mkdir()
    ext = Path(name).suffix[:8] or ".mp4"
    UPLOADS[uid] = {"path": d / f"input{ext}", "count": 0}
    return {"id": uid}


@app.put("/upload/{uid}/chunk")
async def upload_chunk(uid: str, index: int, request: Request):
    u = UPLOADS.get(uid)
    if not u:
        raise HTTPException(404, "Загрузка не найдена")
    data = await request.body()
    if index == u["count"]:  # повторная отправка уже принятого куска игнорируется
        with open(u["path"], "ab") as f:
            f.write(data)
        u["count"] += 1
    elif index > u["count"]:
        raise HTTPException(409, f"Ожидался кусок {u['count']}")
    return {"received": u["count"]}


@app.post("/upload/{uid}/finish")
async def upload_finish(uid: str, request: Request):
    u = UPLOADS.pop(uid, None)
    if not u:
        raise HTTPException(404, "Загрузка не найдена")
    body = await request.json()
    engine = body.get("engine", "deepgram")
    mode = body.get("mode", "video")
    if engine == "deepgram" and not DEEPGRAM_KEY:
        raise HTTPException(500, "DEEPGRAM_API_KEY не задан на сервере")
    if engine == "groq" and not GROQ_KEY:
        raise HTTPException(500, "GROQ_API_KEY не задан на сервере")
    try:
        offset = float(body.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0.0
    JOBS[uid] = {"status": "queued", "msg": "В очереди…"}
    threading.Thread(target=run, args=(uid, u["path"], body.get("reference", ""), engine, mode, offset),
                     daemon=True).start()
    return {"id": uid}


@app.get("/jobs/{jid}")
def status(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "Нет такой задачи")
    return JOBS[jid]


@app.get("/jobs/{jid}/video")
def video(jid: str):
    p = BASE / jid / "out.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4", filename="video_subs.mp4")


@app.get("/jobs/{jid}/srt")
def srt(jid: str):
    p = BASE / jid / "sub.srt"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="text/plain", filename="subtitles.srt")
