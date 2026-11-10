# Professor Avatar Pipeline

## Decision

Build a **source-audio-first digital-twin pipeline**. The normal release path
uses a short final recording made by the professor for each approved script,
then animates a consented digital twin to that exact audio. A cloned voice is
an explicitly approved fallback, never a silent default.

Start the implementation with **HeyGen Digital Twin on Avatar V**, rendered
from an uploaded audio asset. Its current v3 API accepts Digital Twins and
pre-recorded audio, supports Avatar V, and provides completion webhooks.^1 ^2
Run a per-professor blind bake-off against Synthesia Studio Avatar and Tavus
Phoenix before release. Provider documentation proves capability, not that one
renderer will look best for every face, accent, and delivery style.

The quality hierarchy is:

1. Real recorded professor video for sensitive material or any failed segment.
2. Recorded professor audio plus an approved digital twin for normal presenter
   beats.
3. Approved professional voice clone plus an approved digital twin only when a
   new recording is impossible.
4. Never use generic stock TTS, a one-photo talking head, or a generative
   character as the default course presenter.

## Editorial rules

Use the professor deliberately rather than as continuous filler.

| Beat | Treatment | Audio | Duration |
|---|---|---|---:|
| Orientation, question, intuition, recap | Full-frame professor in a single consistent set | Recorded preferred | 15–45 seconds |
| Transition to Manim | Professor ends the sentence; clean cut to visual | Same audio continues | 5–15 seconds |
| Proof or dense derivation | Full-screen Manim | Narration only | No avatar |
| Prompt or warning | Full-frame professor or static title card | Recorded preferred | 10–25 seconds |

Do not float a lip-synced head over a dense mathematical visualization. It makes
students choose between the proof and the face, and synthetic gestures become
more visible. Cut to the visualization on a sentence boundary and return to
the professor for a new thought, question, or recap.

## Provider short-list

| Candidate | Why test it | Release decision |
|---|---|---|
| **HeyGen Avatar V Digital Twin** | Digital Twin, pre-recorded audio, 1080p/4K, webhooks; Avatar V is HeyGen's documented higher-quality engine.^1 ^2 | Initial adapter and likely default if it wins the per-professor test. |
| **Synthesia Studio Avatar** | Studio capture includes three 2–3 minute performance takes and consent; it supports uploaded voiceover/script audio and API audio assets.^4 ^5 ^6 | Adopt if its eyes, facial detail, or institutional workflow test better. |
| **Tavus Phoenix** | Asynchronous video generation accepts a replica and either script or `audio_url`; Phoenix uses a spoken-consent capture flow.^7 ^8 | Strong comparator for recorded-audio work. |
| **D-ID** | It supports expressive and custom avatars but also has a common photo-avatar path.^9 | Prototype/contingency only, not student-facing default. |

## Professor onboarding

### Consent and control

Before capture, retain a signed and versioned authorization: identity of the
voice/likeness owner; permitted courses, languages and distribution; processor
permissions; expiration and revocation; approved job submitters; and the
professor's first-release approval. Store the agreement reference, vendor
consent ID, expiry and revocation state—not agreements or biometric material—in
the operational profile.

This is a concrete implementation requirement: HeyGen returns consent status
for avatars, Tavus requires a spoken Phoenix consent statement, OpenAI custom
voices require a consent recording, and ElevenLabs professionally verifies the
voice owner.^2 ^8 ^10 ^11

### Capture day

Book a 60–90 minute studio session even when a vendor accepts less. Use a
locked 4K/30fps camera, fixed exposure and white balance, lens at eye height,
soft frontal light/fill, quiet neutral background, and a fixed, solid-colour
wardrobe. No virtual background, beauty filter, music, other voices, jump cuts
or stitched takes.

Record:

* A 10–15 minute uninterrupted mini-lecture, waist-up, with natural pauses,
  questions, technical language and compact gestures.
* 3–5 minute expression takes: calm explanation, curiosity/question, emphasis
  and recap. Synthesia's Studio Avatar guide specifically relies on performed
  expression for emotion.^4
* Ten real 20–45 second fallback clips: introductions, transitions,
  corrections and closings. Keep camera originals editable.

Follow any stricter vendor capture requirements. Synthesia requests three best
takes plus consent, while HeyGen advises continuous, non-stitched footage.^4
^13

### Voice library

Capture dry, single-speaker 48 kHz/24-bit audio on a broadcast microphone or
lavalier. Keep raw WAV masters and a cleaned derivative. For cloning, collect
2–3 hours of consistent lecture-style speech: 30 minutes is a minimum, not a
quality target. ElevenLabs documents 30–180 minutes and warns that noise,
reverb, multiple speakers, and unstable style enter the clone.^12

Maintain a versioned pronunciation lexicon covering names, institutions,
symbols, Greek letters and domain terms. The rendering path must apply it;
ElevenLabs exposes API pronunciation dictionaries and phonetic controls.^14
^15

## Per-lesson flow

```
approved script + visual beat plan
       │
       ├─ label beat: MANIM_ONLY | PROFESSOR | REAL_PICKUP
       ├─ professor records PROFESSOR beat audio (preferred)
       │       └─ QC, transcript, timing, editorial take selection
       ├─ otherwise: approved clone → 2–4 candidates → human selection
       ├─ digital-twin renderer → automatic + human review
       └─ deterministic assembly with Manim → lesson + provenance manifest
```

### Script contract

Add fields to `Beat` in `src/schemas/video_script.py` and preserve them through
the storyboard/chunker:

```python
presentation_mode: Literal["manim_only", "professor_avatar", "real_pickup"]
speaker_id: str | None
audio_mode: Literal["recorded", "cloned", "none"]
delivery: Literal["calm", "curious", "emphatic", "recap"]
avatar_look_id: str | None
```

Only choose `professor_avatar` for orientation, a question, intuition,
transition, or recap—not because a Manim scene is short. Group adjacent
presenter beats into one 15–45 second job. Each job owns one approved audio
file, captions, render, review, and retry record.

### Audio first

For recorded audio, have the professor use a teleprompter/approved text and
record one file per job; obtain two takes for critical explanations. An editor
selects the take. Do not synthesize word-level fixes.

For cloned audio:

1. Send proofread `spoken_text` and delivery label to the authorized custom
   voice provider.
2. Generate 2–4 candidates at a pinned model/voice version.
3. Apply the pronunciation dictionary and spell numbers/equations as spoken
   prose in `spoken_text`.
4. Have a subject-matter editor choose a take; reject wrong emphasis,
   mispronunciation, synthetic breath/noise, or inappropriate emotion.
5. Freeze selected audio, transcript, settings, voice/model ID and dictionary
   version before video rendering.

OpenAI's custom voice API is a viable future option for the repository's
current stock-voice agent because it requires a sample and consent recording.^10
If using ElevenLabs, use its professional clone workflow for student-facing
material rather than an instant clone.^11 ^12

Apply only transparent cleanup to the final source: repair clicks/noise when
needed, de-ess sparingly, target roughly -16 LUFS integrated for the final
stereo programme (or -19 LUFS mono), and cap true peak at -1 dBTP. Do not
over-compress the voice into a radio-announcer sound.

### Avatar rendering

Keep a provider-neutral job record and an adapter per renderer. For HeyGen:
upload the approved audio as a private asset or signed URL; create a v3 video
with the professor's `avatar_id`, `audio_asset_id`/`audio_url`, Avatar V,
1080p, 16:9, a callback URL, and an idempotency key. HeyGen documents audio
input as mutually exclusive with script input—the intended source-audio path.^1

```json
{
  "type": "avatar",
  "avatar_id": "faculty_prof_42_primary_look",
  "audio_asset_id": "approved_audio_asset",
  "title": "course-231-beat-017",
  "resolution": "1080p",
  "aspect_ratio": "16:9",
  "engine": {"type": "avatar_v"},
  "callback_url": "https://worker.example.com/webhooks/avatar",
  "callback_id": "course-231/beat-017/render-1"
}
```

Immediately copy completed output to course-controlled storage and record
provider job ID, engine/model, avatar look, completion time, source/output
SHA-256 hashes and subtitle asset. Do not rely on a provider's signed URL as a
permanent course file. Tavus supports `audio_url` directly; Synthesia supports
uploaded voiceover audio and an API upload endpoint.^5 ^6 ^7

## Release gate

Nothing avatar-generated publishes automatically.

Automated hard failures include: wrong resolution/constant frame rate; expected
duration mismatch greater than 250ms; wrong source-audio checksum/transcript;
clipping, excessive silence or loudness outside tolerance; speech recognition
word error rate over 1% after approved terminology aliases; absent/occluded
face for more than 0.5s; black/frozen frames; caption mistiming; or stock TTS
substitution.

Human reviewers inspect at 1× and 0.5× for lip closures on p/b/m, jaw/teeth,
eyes, face stability, gesture appropriateness, and delivery accuracy. The
professor reviews the first 3–5 minutes and all high-stakes passages. A
production editor signs each lesson release.

For every new professor and every provider/model/appearance change, test 12
randomized 20-second clips with 8–15 target students. Include undisclosed real
video reference clips. Ask for 1–5 scores on naturalness, trust, distraction,
and teaching fit plus a free-text defect field. Release a renderer only if it
is within 0.4 of real video for teaching fit, has mean naturalness ≥4.3/5, and
has no severe defect reported by two panelists. If a segment fails two render
attempts, route it to `real_pickup` or `manim_only`; never prompt indefinitely.

## Repository implementation

The existing code already has `TTSAgent`, `AudioVideoComposerAgent`, a unified
script, output manifest and final review. Keep composition, but stop assuming
all narration comes from stock TTS.

1. Replace the OpenAI-only boundary in `src/agents/tts_agent.py` with a
   `NarrationProvider` protocol: `RecordedAudioProvider`,
   `OpenAICustomVoiceProvider`, and optional `ElevenLabsPVCProvider`. Return an
   `AudioArtifact` with transcript, duration, checksum, approval ID, provider,
   voice/model version and provenance.
2. Add `ProfessorAvatarAgent`: `AudioArtifact` plus approved `FacultyProfile`
   in, provider job out; webhook completion with polling fallback. Recorded
   mode must not pass raw script text to this agent.
3. Extend `AudioVideoComposerAgent` to assemble an edit decision list of
   Manim+audio clips, avatar MP4s and real-pickup MP4s. For avatar clips,
   duration mismatch is a failure—not an excuse to freeze a face.
4. Extend `RunConfig`/manifest with speaker ID, audio mode, consent/approval
   references, provider/engine/look/model, hashes, reviewer decision and an
   `is_synthetic_presenter` flag. Add `avatar_video` as an output type.
5. Add `ProfessorAvatarReviewer` before the existing final reviewer. A failed
   review invokes retry/fallback and blocks assembly.
6. Add `--faculty-profile`, `--avatar-provider`, `--avatar-look`,
   `--allow-cloned-voice`, and `--require-human-approval`. Production enables
   cloning only by explicit configuration and always requires approval.

Keep raw voice/face recordings encrypted and isolated by professor, issue
short-lived asset URLs, store API keys only in a secret manager, and audit each
render with submitter, script hash, output hash and approval. Give students a
small course-level disclosure that the authorized professor is appearing as an
AI-assisted digital double. Do not present it as a live recording.

## Rollout

| Week | Deliverable | Exit criterion |
|---|---|---|
| 1 | Consent packet, capture checklist, faculty profile, isolated storage | One professor completes capture and consent. |
| 2 | 12-clip provider bake-off | One renderer passes panel threshold or real video is chosen. |
| 3 | Narration providers, avatar adapter, webhook worker, provenance, review gate | One lesson builds without manual file swapping. |
| 4 | Editorial rules, professor release checklist, fallback routing, regression corpus | 10–15 minute pilot passes professor and student review. |

Keep a locked 20-clip gold corpus per professor. Re-render it whenever the
provider changes engine, avatar model, voice model or look. A new model version
is unapproved until it passes the same test. Use 1080p standard masters unless
the course has a genuine 4K requirement. HeyGen's current API pricing lists
Digital Twin generation at $0.0667/sec (720p/1080p) and $0.0833/sec (4K), or
about $4/$5 per rendered minute before retries.^3 Put the saved budget into
recording, review and real-video pickups.

## Sources

1. HeyGen. [Create Video API](https://developers.heygen.com/reference/create-video). Accessed September 14, 2026.
2. HeyGen. [Digital Twin video generation](https://developers.heygen.com/generate-avatar-video). Accessed September 14, 2026.
3. HeyGen. [API pricing](https://developers.heygen.com/docs/pricing). Accessed September 14, 2026.
4. Synthesia. [Studio Avatars](https://docs.synthesia.io/docs/studio-avatars). Accessed September 14, 2026.
5. Synthesia. [Using the Script Box](https://docs.synthesia.io/docs/script). Accessed September 14, 2026.
6. Synthesia. [Upload Script Audio API](https://docs.synthesia.io/reference/upload-script-audio). Accessed September 14, 2026.
7. Tavus. [Video Generation Quickstart](https://docs.tavus.io/sections/video/quickstart). Accessed September 14, 2026.
8. Tavus. [Replica troubleshooting](https://docs.tavus.io/sections/troubleshooting). Accessed September 14, 2026.
9. D-ID. [API Quickstart](https://docs.d-id.com/docs/quickstart). Accessed September 14, 2026.
10. OpenAI. [Audio API: custom voice and consent](https://platform.openai.com/docs/api-reference/audio/updateVoiceConsent?lang=javascript). Accessed September 14, 2026.
11. ElevenLabs. [Professional Voice Cloning quickstart](https://elevenlabs.io/docs/eleven-api/guides/how-to/voices/professional-voice-cloning). Accessed September 14, 2026.
12. ElevenLabs. [Professional Voice Cloning guide](https://elevenlabs.io/docs/eleven-creative/voices/voice-cloning/professional-voice-cloning). Accessed September 14, 2026.
13. HeyGen. [Digital Twin capture guidance](https://help.heygen.com/en/articles/12089286-create-your-first-digital-twin-video-avatar-with-avatar-iv). Accessed September 14, 2026.
14. ElevenLabs. [Pronunciation dictionaries](https://elevenlabs.io/docs/eleven-api/guides/how-to/text-to-speech/pronunciation-dictionaries). Accessed September 14, 2026.
15. ElevenLabs. [Text-to-speech best practices](https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices). Accessed September 14, 2026.
