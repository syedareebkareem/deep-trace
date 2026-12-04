# Primer 04 — How a Browser and a Server Talk: HTTP, REST, JSON

> **Phase P1.5 · Task 1.5.1**
> Prerequisite: Primer 03 (inference). You need to know what
> `analyze_video()` returns — this primer is about *moving that result
> from Python to a screen*.

---

## 1. What we are doing in this phase

Up to now, DeepTrace has been a **library**: you call a Python function,
it returns a value, you print it. That works for us. It does not work for
a person who wants to open a browser, drop in a video, and read a verdict.

P1.5 puts a **web API** in between:

```
before:   your script  ──▶  analyze_video()  ──▶  print(result)

after:    browser  ◀──HTTP──▶  FastAPI  ──▶  analyze_video()
                       ▲
                       └── the contract both members build against
```

Two things make this worth doing:

1. **The frontend (P1.6) never imports our pipeline.** It only speaks
   HTTP. That means Areeb can build the API while Hamna builds the UI,
   without either blocking the other.
2. **The contract can be tested without a browser.** `tests/test_api.py`
   pins every response shape, so a breaking change fails `pytest` instead
   of failing silently in the UI.

---

## 2. HTTP — the one-sentence version

**HTTP is a request/response protocol: the client sends a text request,
the server sends a text response. Nothing else happens.**

A request is four parts:

```http
POST /api/scans HTTP/1.1        ← method + path
Host: localhost:8000            ← who we're talking to
Content-Type: multipart/form-data; boundary=...
Content-Length: 9134400         ← headers: metadata about the request

<binary video bytes>            ← body (optional)
```

| Part | Our example | Meaning |
|---|---|---|
| **Method** | `POST` | *what kind of action* (see table below) |
| **Path** | `/api/scans` | *which thing* on the server |
| **Headers** | `Content-Type` | metadata *about* the body |
| **Body** | video bytes | the payload itself |

And a response is the same shape:

```http
HTTP/1.1 202 Accepted          ← status code
Content-Type: application/json

{"id": "a1b2c3...", "status": "queued"}
```

That's the whole protocol. Everything else is conventions on top.

---

## 3. Methods (verbs) and status codes (outcomes)

### Methods

| Method | Meaning | Idempotent? | Used by DeepTrace for |
|---|---|---|---|
| `GET` | read something | yes | `GET /api/scans/{id}` |
| `POST` | create something | no | `POST /api/scans` |
| `PUT`/`PATCH` | change something | — | not used in V1 |
| `DELETE` | remove something | yes | history cleanup (P1.7) |

The rule we follow (**REST**): **the path names a noun, the method names
the verb.** `/api/scans` is the collection of scans; `POST /api/scans`
means "add one"; `GET /api/scans/a1b2` means "tell me about that one".
A path like `/api/uploadVideo` mixes verb into noun and makes every
later endpoint awkward — which is why we don't.

### Status codes

The first line of the response is a **code that says how it went**. You
already know some: 200 = OK, 404 = not found. The ones this project uses:

| Code | Name | When DeepTrace sends it |
|---|---|---|
| **200** | OK | `GET` succeeded |
| **202** | Accepted | upload received; **work started, not finished** |
| **400** | Bad Request | wrong file type — the `.exe` renamed `.mp4` (T2) |
| **404** | Not Found | no scan with that id (T4) |
| **409** | Conflict | scan still running — *try again later* (not an error!) |
| **413** | Payload Too Large | upload over 100 MB (T3) |
| **500** | Internal Server Error | our bug; the response says what broke |

> **Why 409 and not 400 for "still running"?** The request was perfectly
> formed. The *state* isn't ready. 400 tells the client "you did
> something wrong — fix your request"; 409 tells it "you're asking too
> early — poll again". A client that gets 400 might stop retrying. One
> that gets 409 knows to come back. This distinction is exactly what the
> polling loop in P1.6 depends on.

**The 2xx/4xx/5xx split** is worth memorising because it drives client
behaviour:

- **2xx** — it worked; stop retrying.
- **4xx** — *you* sent something wrong; retrying the same request will
  fail again.
- **5xx** — *we* broke; retrying might work later (and you should tell a
  human).

---

## 4. JSON — how we send structured data

**JSON** (JavaScript Object Notation) is the text format for structured
data over HTTP:

```json
{
  "id": "a1b2c3d4e5f60718",
  "status": "done",
  "filename": "clip.mp4"
}
```

Rules (there are only six):

1. Objects use `{}` with `"key": value` pairs
2. Arrays use `[]`
3. Keys are **always** double-quoted strings
4. Strings use `"` (not `'`)
5. No comments, no trailing commas
6. `true` / `false` / `null` are lowercase

Python ↔ JSON is one line each way:

```python
import json
json.dumps({"status": "done"})      # dict -> str
json.loads('{"status": "done"}')    # str -> dict
```

FastAPI does both for us: a route that *returns* a dict serialises it to
JSON and sets `Content-Type: application/json` automatically.

**Why not XML, or Python's `pickle`?** XML is verbose and full of
edge cases; `pickle` can execute arbitrary code when loaded (never
deserialise untrusted pickle) and no browser speaks it. JSON is what
every frontend framework expects.

---

## 5. Multipart — how files travel

A JSON body holds *text*. A video is 90 MB of *binary*, and binary must
not be shoved into JSON (encoding it as base64 would inflate it ~33% and
make the request unparseable as JSON anyway).

**`multipart/form-data`** is the encoding for sending files. The body is
split into named parts separated by a `boundary` string:

```
POST /api/scans HTTP/1.1
Content-Type: multipart/form-data; boundary=----abc123

------abc123
Content-Disposition: form-data; name="video"; filename="clip.mp4"
Content-Type: video/mp4

<...binary bytes...>
------abc123--
```

Key details:

- **`name="video"`** is the field name — FastAPI matches it against
  `video: UploadFile = File(...)`. Rename one side and the endpoint
  422s.
- **`filename`** is a *hint from the client*, not a fact. It is exactly
  why T2 exists: a client can claim `filename="video.mp4"` over any
  bytes at all. We trust the **bytes** (ffprobe), never the name.
- The server **streams** the body to disk in chunks rather than loading
  it all — because T3 requires rejecting an oversized file, and reading
  4 GB into memory to decide it's too big is absurd.

---

## 6. Polling — how the UI learns the answer

Our analysis takes ~10–60 seconds. HTTP has no way to say "tell me when
you're done" — every response arrives when it arrives. Two options:

### Option A: polling (what we chose)

```
client                          server
  │  POST /api/scans            │
  ├────────────────────────────▶│ 202 {"id":"x","status":"queued"}
  │◀────────────────────────────┤
  │  GET /api/scans/x  (every 1.5 s)
  ├────────────────────────────▶│ 200 {"status":"running","stage":"extracting frames..."}
  │◀────────────────────────────┤
  │  GET /api/scans/x           │ 200 {"status":"running","stage":"scored 12/45"}
  ├────────────────────────────▶│
  │◀────────────────────────────┤
  │  GET /api/scans/x           │ 200 {"status":"done"}
  ├────────────────────────────▶│
  │  GET /api/scans/x/results   │ 200 {verdict, video_score, frame_scores...}
  ├────────────────────────────▶│
  │◀────────────────────────────┤
```

### Option B: websockets (what we rejected, and why)

A websocket is a *persistent* connection: the server pushes the answer
the moment it exists — no polling, lower latency.

**Why polling wins for V1:**

| | Polling | WebSocket |
|---|---|---|
| Survives a proxy/VPN dropping idle connections | ✅ each request is new | ❌ must reconnect |
| Server state | none between requests | must track every live socket |
| Failure mode | one failed poll → try again | half-open socket → phantom "running" |
| Extra dependency | none | requires WS support in uvicorn + client |
| Latency cost | ≤ 1.5 s | 0 s |

For a 1.5-second delay on a 30-second analysis, polling costs **nothing
measurable** and removes an entire class of bugs. **This is a Gate P1.5
question — both members must be able to explain it.**

---

## 7. What FastAPI gives us

`backend/api/app.py` is ~200 lines because FastAPI handles the protocol:

```python
@app.get("/api/scans/{scan_id}")
def get_scan(scan_id: str) -> dict:
    job = app.state.jobs.get(scan_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown scan: {scan_id}")
    return job.to_dict()
```

Three things happen from that:

1. **Routing** — `GET /api/scans/abc` binds `"abc"` to `scan_id`.
2. **Serialisation** — the returned dict becomes a JSON response.
3. **Free docs** — `/docs` renders Swagger UI from the type hints, and
   `/openapi.json` gives the machine-readable schema (tested in T7).

That last one is how the frontend team reads the contract *and* how we
verify it: `tests/test_api.py::TestDocs` asserts the schema contains
every endpoint, so an endpoint cannot quietly disappear.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **HTTP** | the request/response text protocol underneath all of this |
| **REST** | the convention: nouns in paths, verbs in methods, stateless |
| **JSON** | the text format we send structured data in |
| **multipart/form-data** | the encoding used to attach files |
| **status code** | the 3-digit outcome in the response's first line |
| **endpoint** | one URL + one method (e.g. `POST /api/scans`) |
| **polling** | asking repeatedly until the status changes |
| **websocket** | a persistent two-way connection (rejected for V1) |
| **contract** | the exact request/response shapes both sides agree on |

---

## 9. Check yourself (Gate P1.5)

1. In one sentence: what does `POST /api/scans` return, and why 202
   rather than 200?
2. An `.exe` renamed to `.mp4` returns 400. Which check catches it, and
   why not the extension?
3. The results endpoint returns **409** while a scan is running. Why is
   that not 400?
4. **Why polling, not websockets, for V1?** *(both members must answer)*
5. What does `Content-Type: multipart/form-data` tell the server?

---

*Next: `docs/api.md` — the concrete contract, with example requests and
responses for every endpoint.*
