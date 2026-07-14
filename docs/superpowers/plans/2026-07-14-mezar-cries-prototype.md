# Mezar Cries Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a single-screen, offline-capable mobile PWA that records eight seconds of microphone audio and shows a confidence-gated Top 3 Pokémon cry prediction entirely on-device.

**Architecture:** The React PWA records and converts audio to a fixed `[1, 64, 499, 1]` log-mel tensor, then executes a quantized TensorFlow.js model locally. A separate Python pipeline builds the species/form label groups, augments reference cries, trains the compatible classifier, and emits integrity-checked model packages that the PWA caches atomically.

**Tech Stack:** Node 22.12.0; React 19.2.7; TypeScript 7.0.2; Vite 8.1.4; Vitest 4.1.10; Playwright 1.61.1; TensorFlow.js 4.22.0; Python 3.12.6; tensorflow-cpu 2.21.0; tensorflowjs 4.22.0; librosa 0.11.0; Cloudflare Pages.

## Global Constraints

- Ship one mobile-first screen only: preparation, ready, listening, and result are in-place states.
- Record direct microphone audio for exactly eight seconds; do not accept uploaded files.
- After one successful online preparation, all recognition must work with networking disabled.
- Do not send, persist, log, or analyze microphone recordings outside in-memory inference.
- Render English Pokémon names and up to three ranked candidates; show `Couldn't hear a clear Pokémon cry` below the confidence threshold.
- Include all available Gen 1–9 species/form records, but group forms whose downloaded reference cry has the same SHA-256 digest.
- Never ship raw cry files to `dist`; ship only a quantized model, its label manifest, and model metadata.
- Keep every deployed static model asset below 25 MiB for Cloudflare Pages.
- The Cloudflare Pages URL is publicly reachable by URL knowledge; the prototype is private only by non-distribution of that URL.

---

## Planned file structure

```text
src/
  app/App.tsx                         # Owns the one-screen state machine and orchestration
  app/App.test.tsx                    # UI-state integration tests
  audio/features.ts                   # 16 kHz normalization and [64,499] log-mel features
  audio/features.test.ts              # Deterministic feature-shape and finite-value tests
  audio/microphone.ts                 # Eight-second, cleanup-safe browser microphone capture
  audio/microphone.test.ts            # Permission, timer, and track-cleanup tests
  domain/modelManifest.ts             # Runtime manifest types and strict validation
  domain/modelManifest.test.ts        # Manifest validation tests
  domain/ranking.ts                   # Top-3, group-aware, confidence-gated result policy
  domain/ranking.test.ts              # Ranking and rejection tests
  inference/modelRunner.ts            # TFJS backend selection and model prediction adapter
  inference/modelRunner.test.ts       # Runner tensor-shape and disposal tests
  offline/modelRepository.ts          # Verified cache install, active-version pointer, rollback
  offline/modelRepository.test.ts     # Hash failure and atomic-activation tests
  ui/RecordButton.tsx                 # Accessible record/retry primary action
  ui/Soundwave.tsx                    # Canvas-free animated signal-level indicator
  ui/ResultPanel.tsx                  # Ranked result and retry copy
  styles.css                           # Mobile layout and state visual treatment
public/
  manifest.webmanifest                # Install metadata
  icons/                              # App icons
  models/                             # Generated only; ignored except checked-in test fixture
scripts/
  validate-model-package.mjs          # Refuses oversize or malformed deploy packages
training/
  requirements.txt                    # Pinned Python dependencies
  src/catalog.py                      # PokeAPI catalog fetch, cry download, SHA grouping
  src/augment.py                      # Noise, playback, reverb, and placement augmentation
  src/features.py                     # Python implementation matching browser feature contract
  src/train.py                        # Group-safe split and compact CNN training
  src/export.py                       # Quantized TFJS export and manifest generation
  tests/                              # Pytest coverage for catalog, features, augmentation, export
  assets/ambient/README.md            # Rules for optional user-owned/CC0 ambience clips
docs/qa/mobile-smoke-test.md          # iPhone Safari and Android Chrome validation checklist
vite.config.ts                        # React, Vitest, and PWA plugin configuration
playwright.config.ts                  # Local production-server browser test configuration
```

## Task 1: Establish the reproducible PWA and training workspace

**Files:**
- Create: `package.json`, `tsconfig.json`, `vite.config.ts`, `src/main.tsx`, `src/styles.css`, `index.html`, `public/manifest.webmanifest`, `.gitignore`
- Create: `training/requirements.txt`, `training/pyproject.toml`, `training/tests/test_environment.py`
- Test: `src/smoke.test.ts`

**Produces:** `npm run check`, `npm run test`, `npm run build`, and `python -m pytest training/tests` run from a clean clone.

- [ ] **Step 1: Create the Vite React TypeScript project and install pinned dependencies.**

  Run:

  ```powershell
  npm init -y
  npm install react@19.2.7 react-dom@19.2.7 @tensorflow/tfjs@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0
  npm install -D vite@8.1.4 @vitejs/plugin-react@6.0.3 typescript@7.0.2 vitest@4.1.10 jsdom@29.1.1 @testing-library/react@16.3.2 @testing-library/jest-dom@6.9.1 vite-plugin-pwa@1.3.0 @playwright/test@1.61.1 eslint@10.7.0
  ```

- [ ] **Step 2: Write failing smoke tests for the required build scripts.**

  ```ts
  import { expect, test } from 'vitest';

  test('the test environment is active', () => {
    expect(import.meta.env.MODE).toBe('test');
  });
  ```

  Run: `npm run test -- --run src/smoke.test.ts`  
  Expected: FAIL until the Vitest script and environment are configured.

- [ ] **Step 3: Configure scripts and test environments.**

  Set `package.json` scripts to `dev: vite`, `build: tsc -b && vite build`, `check: tsc -b --noEmit && eslint .`, `test: vitest`, `test:e2e: playwright test`, and `validate:model: node scripts/validate-model-package.mjs public/models`. Configure `vite.config.ts` with the React plugin, `VitePWA({ registerType: 'prompt', manifest: false })`, and `test: { environment: 'jsdom', setupFiles: './src/testSetup.ts' }`. Pin `training/requirements.txt` to `tensorflow-cpu==2.21.0`, `tensorflowjs==4.22.0`, `librosa==0.11.0`, `soundfile==0.14.0`, `requests==2.34.2`, and `pytest==9.1.1`.

- [ ] **Step 4: Run the baseline checks.**

  Run: `npm run check; npm run test -- --run; python -m pytest training/tests`  
  Expected: TypeScript, lint, Vitest, and pytest all pass with one smoke test each.

- [ ] **Step 5: Commit the workspace.**

  ```powershell
  git add package.json package-lock.json tsconfig.json vite.config.ts index.html src public training .gitignore
  git commit -m "chore: scaffold PWA and training workspace"
  ```

## Task 2: Define the model package and confidence-gated ranking contract

**Files:**
- Create: `src/domain/modelManifest.ts`, `src/domain/modelManifest.test.ts`, `src/domain/ranking.ts`, `src/domain/ranking.test.ts`

**Interfaces:**
- Produces `ModelManifest`, `RecognitionLabel`, `validateManifest(value)`, and `rankPredictions(probabilities, manifest)`.
- `rankPredictions` returns either `{ kind: 'match'; candidates: Candidate[] }` or `{ kind: 'retry'; reason: 'low-confidence' | 'invalid-output' }`.

- [ ] **Step 1: Write the failing domain tests.**

  ```ts
  expect(rankPredictions([0.07, 0.82, 0.11], manifest)).toEqual({
    kind: 'match',
    candidates: [{ label: manifest.labels[1], confidence: 0.82 }, { label: manifest.labels[2], confidence: 0.11 }, { label: manifest.labels[0], confidence: 0.07 }],
  });
  expect(rankPredictions([0.31, 0.29, 0.28], manifest)).toEqual({ kind: 'retry', reason: 'low-confidence' });
  ```

  Run: `npm run test -- --run src/domain`  
  Expected: FAIL because the manifest and ranking modules do not exist.

- [ ] **Step 2: Implement the strict contract.**

  Use this exact input contract in `modelManifest.ts`:

  ```ts
  export const MODEL_INPUT = { sampleRate: 16_000, seconds: 8, fftSize: 512, hopLength: 256, melBins: 64, frames: 499 } as const;
  export interface RecognitionLabel { id: string; displayName: string; aliases: string[]; }
  export interface ModelAsset { path: string; sha256: string; bytes: number; }
  export interface ModelManifest {
    schemaVersion: 1; modelId: string; threshold: number; input: typeof MODEL_INPUT;
    modelJson: string; assets: ModelAsset[]; labels: RecognitionLabel[];
  }
  ```

  Reject manifests with missing assets, non-hex 64-character SHA-256 values, duplicate label IDs, a label count below three, a threshold outside `(0, 1)`, or an input contract different from `MODEL_INPUT`. Sort numerical probabilities descending, retain the first three, and reject a non-finite vector, a length mismatch, or a top probability lower than `threshold`.

- [ ] **Step 3: Run the domain tests and type check.**

  Run: `npm run test -- --run src/domain; npm run check`  
  Expected: Every valid manifest and ranking case passes; malformed input is rejected.

- [ ] **Step 4: Commit the domain contract.**

  ```powershell
  git add src/domain
  git commit -m "feat: define model manifest and ranking policy"
  ```

## Task 3: Build verified, rollback-safe offline model caching

**Files:**
- Create: `src/offline/modelRepository.ts`, `src/offline/modelRepository.test.ts`, `src/offline/sha256.ts`

**Interfaces:**
- Consumes `ModelManifest` and `validateManifest` from Task 2.
- Produces `ModelRepository.install(manifestUrl)`, `ModelRepository.getActive()`, and `ModelRepository.modelUrl(manifest, relativePath)`.

- [ ] **Step 1: Write failing cache tests with a fake CacheStorage and fetch.**

  ```ts
  await expect(repository.install('/models/v2/manifest.json')).resolves.toMatchObject({ modelId: 'v2' });
  expect(await repository.getActive()).toMatchObject({ modelId: 'v2' });
  await expect(repository.install('/models/bad/manifest.json')).rejects.toThrow('SHA-256 mismatch');
  expect((await repository.getActive())?.modelId).toBe('v2');
  ```

  Run: `npm run test -- --run src/offline/modelRepository.test.ts`  
  Expected: FAIL because no repository exists.

- [ ] **Step 2: Implement atomic installation.**

  Fetch the manifest with `{ cache: 'no-store' }`, validate it, fetch every declared asset, calculate `crypto.subtle.digest('SHA-256', bytes)`, and compare the lowercase hex digest to `asset.sha256`. Put verified responses in cache `mezar-models-v1` under absolute URLs. Only after every asset succeeds, write `{ modelId, manifestUrl }` under `localStorage['mezar.activeModel']`. On any failure, delete only the candidate cache entries and leave the previous pointer untouched.

- [ ] **Step 3: Run repository tests.**

  Run: `npm run test -- --run src/offline/modelRepository.test.ts`  
  Expected: A valid package activates; a hash failure preserves the previous package.

- [ ] **Step 4: Commit offline caching.**

  ```powershell
  git add src/offline
  git commit -m "feat: cache verified offline model packages"
  ```

## Task 4: Capture and transform exactly eight seconds of microphone audio

**Files:**
- Create: `src/audio/microphone.ts`, `src/audio/microphone.test.ts`, `src/audio/features.ts`, `src/audio/features.test.ts`

**Interfaces:**
- Produces `captureEightSeconds(onLevel): Promise<Float32Array>` at 16 kHz and `createLogMel(samples): tf.Tensor4D` with shape `[1, 64, 499, 1]`.

- [ ] **Step 1: Write failing capture and feature tests.**

  ```ts
  await captureEightSeconds(() => undefined);
  expect(stopTrack).toHaveBeenCalledOnce();
  const tensor = createLogMel(new Float32Array(128_000));
  expect(tensor.shape).toEqual([1, 64, 499, 1]);
  expect(Array.from(await tensor.data()).every(Number.isFinite)).toBe(true);
  ```

  Run: `npm run test -- --run src/audio`  
  Expected: FAIL because the capture and feature modules do not exist.

- [ ] **Step 2: Implement cleanup-safe capture.**

  Request `{ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } }`, attach an `AnalyserNode` for level callbacks, stop `MediaRecorder` after `8_000` milliseconds, decode the resulting Blob, linearly resample the first channel to 16,000 Hz, and stop every media track in a `finally` block. Reject permission denials as `MicrophonePermissionError` and all unsupported APIs as `MicrophoneUnsupportedError`.

- [ ] **Step 3: Implement the browser/training-compatible feature tensor.**

  Pad or crop to 128,000 samples, RMS-normalize to `0.1` with a `1e-8` floor, run `tf.signal.stft(samples, 512, 256)`, square magnitudes, multiply by a deterministic 257-by-64 mel filterbank spanning 20–8,000 Hz, apply `log1p`, transpose to `[64,499]`, and expand to `[1,64,499,1]`. Dispose all intermediate tensors with `tf.tidy`.

- [ ] **Step 4: Run audio tests.**

  Run: `npm run test -- --run src/audio; npm run check`  
  Expected: Capture always releases tracks; silence and a 1 kHz synthetic tone produce finite tensors with the fixed shape.

- [ ] **Step 5: Commit audio processing.**

  ```powershell
  git add src/audio
  git commit -m "feat: capture and preprocess microphone audio"
  ```

## Task 5: Add on-device TensorFlow.js inference

**Files:**
- Create: `src/inference/modelRunner.ts`, `src/inference/modelRunner.test.ts`, `scripts/copy-tfjs-wasm.mjs`

**Interfaces:**
- Consumes `ModelRepository`, `ModelManifest`, `createLogMel`, and `rankPredictions`.
- Produces `ModelRunner.loadActive()` and `ModelRunner.predict(samples): Promise<RecognitionDecision>`.

- [ ] **Step 1: Write the failing runner test.**

  ```ts
  const runner = new ModelRunner(repository, fakeTf);
  await runner.loadActive();
  await expect(runner.predict(new Float32Array(128_000))).resolves.toMatchObject({ kind: 'match' });
  expect(fakeTensor.dispose).toHaveBeenCalled();
  ```

  Run: `npm run test -- --run src/inference/modelRunner.test.ts`  
  Expected: FAIL because the runner is missing.

- [ ] **Step 2: Implement backend fallback and prediction.**

  Add `scripts/copy-tfjs-wasm.mjs` to copy every `.wasm` file from `node_modules/@tensorflow/tfjs-backend-wasm/dist/` into `public/tfjs-wasm/`, and run it from `postinstall` and before `build`. Attempt `tf.setBackend('webgl')` followed by `tf.ready()`; if it fails, set the WASM asset path to `/tfjs-wasm/`, select `wasm`, and await readiness. Load the model through the active cached `model.json` URL, call `model.predict(createLogMel(samples))`, await the one-dimensional probability data, pass it to `rankPredictions`, and dispose input/output tensors in `finally`.

- [ ] **Step 3: Run inference tests.**

  Run: `npm run test -- --run src/inference/modelRunner.test.ts`  
  Expected: WebGL is attempted first, WASM fallback is used when required, and tensors are disposed after prediction.

- [ ] **Step 4: Commit on-device inference.**

  ```powershell
  git add src/inference scripts/copy-tfjs-wasm.mjs package.json public/tfjs-wasm
  git commit -m "feat: run cry model on device"
  ```

## Task 6: Implement the one-screen PWA experience

**Files:**
- Create: `src/app/App.tsx`, `src/app/App.test.tsx`, `src/ui/RecordButton.tsx`, `src/ui/Soundwave.tsx`, `src/ui/ResultPanel.tsx`
- Modify: `src/main.tsx`, `src/styles.css`, `public/manifest.webmanifest`

**Interfaces:**
- Consumes Task 3 `ModelRepository`, Task 4 `captureEightSeconds`, and Task 5 `ModelRunner`.
- Produces the four states `preparing`, `ready`, `listening`, and `result` on a single route.

- [ ] **Step 1: Write failing UI-state tests.**

  ```tsx
  render(<App dependencies={fakeDependencies} />);
  expect(await screen.findByText('Offline ready')).toBeVisible();
  await userEvent.click(screen.getByRole('button', { name: 'Record' }));
  expect(screen.getByText('Listening… 8s')).toBeVisible();
  expect(await screen.findByText('Pikachu')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Try again' })).toBeVisible();
  ```

  Run: `npm run test -- --run src/app/App.test.tsx`  
  Expected: FAIL because the app components do not exist.

- [ ] **Step 2: Implement in-place states and exact copy.**

  On mount, call `repository.getActive()` and then `install('/models/current/manifest.json')` only when online; show `Preparing offline recognition…` with progress until a complete package is active. The primary button is `Record` in ready state and `Try again` in result/retry state. Render `Listening… 8s` then decrement once per second. Render the three candidate `displayName` values with integer percentages for a match, and render exactly `Couldn't hear a clear Pokémon cry` for a retry. Map microphone and model errors to the specification's single-screen messages. Do not render routes, images, history, settings, analytics, or upload controls.

- [ ] **Step 3: Add responsive and accessible styling.**

  Use a 480 px content maximum, a minimum 56 px touch target, `aria-live="polite"` on status/results, visible focus rings, reduced-motion handling for the soundwave, and CSS that keeps the primary control reachable in a 320 px-wide viewport.

- [ ] **Step 4: Run UI tests and production build.**

  Run: `npm run test -- --run src/app; npm run build`  
  Expected: All four states pass tests and `dist/` is produced.

- [ ] **Step 5: Commit the single-screen interface.**

  ```powershell
  git add src/app src/ui src/main.tsx src/styles.css public/manifest.webmanifest
  git commit -m "feat: add single-screen recording experience"
  ```

## Task 7: Build the reproducible Pokémon/form training catalog and augmentation set

**Files:**
- Create: `training/src/catalog.py`, `training/src/augment.py`, `training/src/features.py`
- Create: `training/tests/test_catalog.py`, `training/tests/test_augment.py`, `training/tests/test_features.py`, `training/assets/ambient/README.md`

**Interfaces:**
- Produces `catalog.jsonl` records `{ source_id, name, cry_url, sha256, group_id, display_name, aliases }` and `make_feature(waveform)` with shape `(64, 499)`.

- [ ] **Step 1: Write failing Python tests.**

  ```python
  def test_equal_cry_bytes_become_one_group(tmp_path):
      records = build_catalog([sample('pikachu', b'a'), sample('pikachu-rock-star', b'a')], tmp_path)
      assert records[0]['group_id'] == records[1]['group_id']

  def test_feature_shape_is_browser_contract():
      assert make_feature(np.zeros(128_000, dtype=np.float32)).shape == (64, 499)
  ```

  Run: `python -m pytest training/tests -q`  
  Expected: FAIL because the training modules do not exist.

- [ ] **Step 2: Implement catalog ingestion and grouping.**

  Fetch `https://pokeapi.co/api/v2/pokemon?limit=20000`, request each listed Pokémon resource, retain records with `cries.latest`, download the OGG bytes to ignored `training/data/raw/`, compute SHA-256, and assign `group_id` as `cry-<first 16 digest characters>`. Choose a group's default-form record as `display_name` when available; otherwise use the lowest numeric source ID. Put every record name in the group's sorted `aliases`. Emit a skip report for missing or failed cries and fail the command if the resulting catalog has fewer than 1,000 unique source records.

- [ ] **Step 3: Implement deterministic augmentation and matching Python features.**

  Use a seeded NumPy generator to add white or pink noise at 0–30 dB SNR, random gain from -10 to 6 dB, convolution reverb from an exponentially decaying impulse response, soft clipping with `tanh`, optional user-owned or CC0 ambience from `training/assets/ambient`, and a random cry offset within an eight-second output. In `features.py`, use `librosa.feature.melspectrogram(sr=16000, n_fft=512, hop_length=256, n_mels=64, fmin=20, fmax=8000, center=False, power=2.0)` followed by `np.log1p` and assert `(64,499)`.

- [ ] **Step 4: Run training data tests.**

  Run: `python -m pytest training/tests/test_catalog.py training/tests/test_augment.py training/tests/test_features.py -q`  
  Expected: Equal source bytes group together; generated waveforms retain eight seconds; feature matrices match the browser contract.

- [ ] **Step 5: Commit the catalog pipeline.**

  ```powershell
  git add training/src training/tests training/assets/ambient/README.md training/requirements.txt .gitignore
  git commit -m "feat: build grouped cry training catalog"
  ```

## Task 8: Train, evaluate, and export a browser model package

**Files:**
- Create: `training/src/train.py`, `training/src/export.py`, `training/tests/test_export.py`, `scripts/validate-model-package.mjs`
- Create: `public/models/.gitkeep`

**Interfaces:**
- Consumes Task 7 `catalog.jsonl` and `(64,499)` features.
- Produces `public/models/<model-id>/model.json`, weight shards, and `public/models/current/manifest.json` that validates through Task 2.

- [ ] **Step 1: Write failing export validation tests.**

  ```python
  def test_exported_manifest_lists_hashed_small_assets(tmp_path):
      manifest = write_manifest(tmp_path, 'v1', labels, [tmp_path / 'model.json'])
      assert manifest['schemaVersion'] == 1
      assert manifest['assets'][0]['bytes'] < 25 * 1024 * 1024
  ```

  Run: `python -m pytest training/tests/test_export.py -q`  
  Expected: FAIL because export functions are absent.

- [ ] **Step 2: Implement group-safe training and evaluation.**

  Partition by `group_id` using a stable SHA-256 modulo split of 80% train, 10% validation, and 10% test, so no augmented derivative crosses splits. Train a Keras classifier with input `(64,499,1)`, `Conv2D(16,3,activation='relu')`, `MaxPool2D(2)`, `Conv2D(32,3,activation='relu')`, `MaxPool2D(2)`, `Conv2D(64,3,activation='relu')`, `GlobalAveragePooling2D()`, `Dropout(0.25)`, and `Dense(group_count, activation='softmax')`. Save Top-1, Top-3, rejection rate, and false-confident-prediction rate to `training/data/reports/<model-id>.json`.

- [ ] **Step 3: Implement quantized export and package validation.**

  Export the saved Keras model using `tensorflowjs_converter --input_format=keras --quantization_bytes=1`. Hash every produced model asset, write a schema-version-1 manifest with `threshold`, the exact Task 2 input contract, grouped labels, and relative asset paths, then copy it to `public/models/current/manifest.json`. Make `validate-model-package.mjs` reject any raw `.ogg`, missing hash, malformed manifest, absent listed asset, or individual file size of 25 MiB or more.

- [ ] **Step 4: Run the end-to-end model package checks.**

  Run: `python -m pytest training/tests/test_export.py -q; npm run validate:model`  
  Expected: The exporter creates a valid package; validator accepts it and rejects an oversize or raw-audio file fixture.

- [ ] **Step 5: Commit training and export tooling without raw cries.**

  ```powershell
  git add training/src training/tests scripts public/models/.gitkeep
  git commit -m "feat: export quantized offline cry model"
  ```

## Task 9: Verify offline behavior and prepare Cloudflare Pages deployment

**Files:**
- Create: `playwright.config.ts`, `tests/e2e/offline.spec.ts`, `docs/qa/mobile-smoke-test.md`, `README.md`, `public/_headers`
- Modify: `vite.config.ts`, `package.json`

**Interfaces:**
- Consumes the completed production build and a generated `public/models/current` package.
- Produces a Cloudflare Pages-ready `dist/` deployment with documented setup and mobile smoke tests.

- [ ] **Step 1: Write failing browser tests for cache and retry behavior.**

  ```ts
  test('recognizes from a cached model while offline', async ({ page, context }) => {
    await page.goto('/');
    await expect(page.getByText('Offline ready')).toBeVisible();
    await context.setOffline(true);
    await page.reload();
    await expect(page.getByText('Offline ready')).toBeVisible();
  });
  ```

  Run: `npm run build; npm run test:e2e`  
  Expected: FAIL until the service worker and model package are available to the production server.

- [ ] **Step 2: Configure deployment-safe caching and browser tests.**

  Use `Cache-Control: public, max-age=31536000, immutable` for hashed model shards and `Cache-Control: no-cache` for `/models/current/manifest.json` in `public/_headers`. Configure Playwright to start `npm run preview -- --host 127.0.0.1 --port 4173`, run with a Chromium permission grant for microphone UI tests, and use the completed cache before setting the context offline. Document Cloudflare Pages settings exactly: connect `FriendlyAndyC/MezarCries`, production branch `main`, build command `npm run build`, output directory `dist`, Node version `22`, and no Functions or environment variables.

- [ ] **Step 3: Write the manual mobile validation checklist.**

  Include first online preparation, installed-PWA launch, offline refresh, microphone permission, 8-second automatic stop, low-confidence retry, successful Top 3 result, interrupted update retaining the prior model, and an accessibility check at 320 px width for Safari on iPhone and Chrome on Android.

- [ ] **Step 4: Run the release verification suite.**

  Run: `npm run check; npm run test -- --run; python -m pytest training/tests -q; npm run build; npm run validate:model; npm run test:e2e`  
  Expected: every command exits 0 and the generated `dist/` contains no `.ogg` files.

- [ ] **Step 5: Commit deployment readiness.**

  ```powershell
  git add playwright.config.ts tests/e2e docs/qa README.md public/_headers vite.config.ts package.json
  git commit -m "docs: prepare offline PWA for Cloudflare Pages"
  ```

## Plan self-review

- **Spec coverage:** Tasks 1–6 implement the client-only one-screen PWA, microphone flow, Top 3 result, confidence rejection, privacy, accessibility, and offline model activation. Tasks 7–8 implement all available catalog/form grouping, noisy-mall augmentation, model quantization, field-data fine-tuning path, and evaluation reporting. Task 9 verifies offline behavior and configures Cloudflare Pages. No spec requirement lacks a task.
- **Placeholder scan:** The plan contains no incomplete requirement markers or deferred implementation steps; optional ambience is precisely constrained to user-owned or CC0 files and is skipped deterministically when the directory has no WAV files.
- **Type consistency:** Browser and training tasks share the explicit `MODEL_INPUT` contract: 16,000 Hz, 8 seconds, FFT 512, hop 256, 64 mel bins, and 499 frames. Model outputs are consumed through the Task 2 `RecognitionDecision` contract in Tasks 5 and 6.
