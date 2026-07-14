# Mezar Cries Prototype Design

**Status:** Design approved

**Date:** 2026-07-14

**Repository:** `FriendlyAndyC/MezarCries`

## 1. Goal and scope

Build a private, mobile-first Progressive Web App (PWA) that listens through the device microphone for eight seconds, identifies a Pokémon cry, and shows the three most likely Pokémon names in English. The intended setting is a Pokémon Mezastar machine in a noisy mall.

The prototype runs entirely in the browser after its one-time offline preparation. It has no backend, account system, analytics, uploaded recordings, or persisted recording history.

The recognition catalog covers every mainline Pokémon species from Generations 1–9 and the available alternate forms. A form is returned only when its cry is acoustically distinguishable. Forms that share an identical or materially indistinguishable cry are represented as a group rather than falsely reported as a single exact form.

## 2. Constraints and non-goals

### Constraints

- Target platform: mobile web PWA on iPhone and Android; desktop support is incidental.
- Input: direct microphone recording only. The user taps record; capture stops automatically after eight seconds.
- Offline: the first successful online visit installs the app shell and recognition model. All recognition works without a network connection afterward.
- Language: English Pokémon names.
- UI: one screen only, built around a record button, soundwave, and result.
- Distribution: private prototype hosted as a static Cloudflare Pages site connected to the GitHub repository.

### Non-goals

- A public or commercial product, user account system, social sharing, or audio uploads.
- Guaranteed field accuracy before Mezastar recordings are available.
- Identification of forms that cannot be differentiated from audio alone.
- Pokémon images, Pokédex data, browse/search, settings screens, history, or manual label correction in the first prototype.

## 3. Architecture

The project consists of a browser PWA plus an offline model-training toolchain. The PWA has no server-side runtime.

### Browser PWA

- **App shell:** React, TypeScript, and Vite provide the mobile-first single page.
- **Offline layer:** a service worker precaches the app shell and versioned model assets. A cache manifest describes the current complete model package.
- **Recording controller:** `getUserMedia` requests microphone access, records exactly eight seconds, exposes a cancel-safe lifecycle, and releases the stream after use.
- **Audio processor:** Web Audio normalizes the mono signal and produces the log-mel spectrogram expected by the model.
- **Inference engine:** TensorFlow.js executes a quantized classifier on-device, preferring WebGL with a WebAssembly fallback.
- **Result policy:** the engine maps model probabilities to valid label groups, returns the top three candidates, and gates uncertain results with a calibrated confidence threshold.

### Training and model publishing

Training happens outside the PWA. The pipeline ingests reference cries, attaches a versioned species/form label catalog, applies audio augmentation, trains and evaluates a classifier, quantizes the chosen model, and writes an immutable model package plus manifest for the PWA.

Reference cries from the PokeAPI cries dataset are suitable for private prototype research. They are not distributed to the browser. The repository's license notice attributes the audio contents to The Pokémon Company, so public or commercial distribution requires a separate rights review.

## 4. Recognition data flow

1. On the first online visit, the PWA downloads and validates the versioned app shell, model files, and label manifest; the service worker caches them atomically.
2. The user taps the main record button.
3. The app captures eight seconds of mono microphone audio while the soundwave reflects signal level.
4. The audio processor resamples and normalizes the recording, creates a log-mel spectrogram, and discards the original recording as soon as inference completes.
5. The model produces class probabilities. The result policy applies the confidence threshold and form-group rules.
6. The same screen shows the top Pokémon name and the remaining two candidates, or a retry message when the audio is unsuitable or confidence is too low.

## 5. Single-screen interaction design

The interface has four in-place states and never navigates to another route.

| State | Visible content | Primary action |
| --- | --- | --- |
| Preparing offline | Concise progress indicator while the complete model package is cached | Wait; retry if download fails |
| Ready | Product name, offline-ready status, large Record button, idle soundwave | Record |
| Listening | Animated soundwave and eight-second countdown | Automatic stop; cancellation is available only if technically necessary |
| Result | First result, ordered top-three list, confidence display, and large `Try again` button | Try again |

No Pokémon image is shown. If inference is uncertain, the result area reads `Couldn't hear a clear Pokémon cry` and replaces the list with `Try again`.

## 6. Model strategy

The initial model is a compact audio classifier trained from reference cries enhanced to resemble real playback and recording conditions:

- White and pink noise at varied signal-to-noise ratios.
- Licensed or self-recorded generic mall ambience, including speech, music, and arcade-like background sound.
- Speaker and phone microphone equalization, dynamic-range compression, clipping, and lossy-codec effects.
- Reverberation and distance simulation.
- Temporal placement of a cry at varying positions within an eight-second recording.

The training dataset is split by source cry before augmentation so augmented derivatives of one source do not appear in both training and evaluation. The model is quantized before publishing, and model assets are sharded so each static file stays within host limits.

When Mezastar recordings become available, they are labelled with species/form, split into training/validation/test sets by physical recording session, and used to fine-tune the model. A new model package is published only when the held-out Mezastar test set demonstrates an improvement without an unacceptable regression on the synthetic test set.

## 7. Offline updates and privacy

The PWA checks the model manifest only while online. A downloaded model is activated only after all listed assets and their integrity metadata validate. The currently verified model remains usable during a failed or interrupted update. A successful update is used on the next recognition cycle.

Microphone data stays in memory and is released after inference or failure. The PWA makes no inference API calls, stores no recordings, and emits no analytics events.

## 8. Error handling

| Condition | Single-screen response |
| --- | --- |
| First use without cached model and no network | `Connect once to prepare offline recognition.` with retry when a connection is available |
| Model download, validation, or update fails | Keep using the last verified model; if none exists, show a retryable preparation error |
| Microphone permission denied | Explain that microphone access is required and provide a retry action |
| Browser does not expose a supported recording or inference capability | Explain that a modern Safari or Chrome browser is required |
| Capture is interrupted or fails | Return to Ready with a brief retryable message |
| Low confidence or no usable cry | `Couldn't hear a clear Pokémon cry` and `Try again` |

## 9. Verification and acceptance criteria

The project verifies the prototype at four layers.

1. **Automated unit tests:** spectrogram shape/normalization, label-manifest validation, confidence gating, form-group mapping, and recording state transitions.
2. **Build checks:** type-checking, linting, production build, service-worker asset manifest generation, and model-file shard-size validation.
3. **PWA browser checks:** first install, offline refresh, offline recognition, interrupted model update, microphone permission flow, and retry behavior on current iPhone Safari and Android Chrome.
4. **Recognition evaluation:** report Top-1 and Top-3 accuracy, rejection rate, and false-confident predictions on a held-out augmented test set. A separate held-out Mezastar set becomes the field acceptance benchmark once real recordings exist.

The initial release is accepted when every app state and error state works offline after preparation, no audio is sent or retained, and the browser/device checks pass. Recognition quality is reported from the test data rather than asserted as a universal accuracy claim.

## 10. Deployment

Cloudflare Pages hosts the static PWA. The `main` branch is connected to Pages so a push triggers a production deployment; pull-request branches use preview deployments. The static build includes the versioned model package and suitable cache-control headers: immutable assets receive long-lived caching, while the manifest is revalidated so updated models can be discovered.

No Pages Functions, database, API token, or runtime secret is required. The deployment URL is public to anyone who knows it; this is appropriate for the stated private prototype only if the URL is not shared. It is not access-controlled.

## 11. Primary risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Domain gap between reference cries and Mezastar audio | Use synthetic playback/noise augmentation initially; fine-tune and evaluate with future Mezastar recordings |
| Mall noise produces a plausible but incorrect result | Calibrate the confidence threshold, show Top 3, and reject low-confidence audio |
| Large first-use download | Ship only a quantized, sharded model and label metadata; never ship raw cries |
| Device performance variation | Prefer WebGL, fall back to WASM, and test representative iPhone and Android devices |
| Indistinguishable alternate forms | Encode form groups in the label catalog and never overstate form-level certainty |
| Copyright limitations of reference cries | Limit current work to private prototype research and obtain rights review before wider distribution |
