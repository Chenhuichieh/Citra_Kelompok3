# agent.md — Panduan Kerja Agent untuk `Citra_Kelompok3`

Dokumen ini menjadi acuan bagi AI coding agent yang bekerja pada repositori **Sensory AirBrush** (`Citra_Kelompok3`).

---

## 1. Gambaran Proyek

**Sensory AirBrush — Terapi Sensorik Interaktif** adalah proyek pelacakan tangan & gestur 5 ujung jari secara *real-time* menggunakan **MediaPipe Tasks `HandLandmarker`** (21 landmark tangan). Repositori ini memiliki dua implementasi utama yang berbagi model AI dan logika kalibrasi gestur:

1. **Aplikasi Web Interaktif (`web/`)** — berjalan langsung di browser menggunakan `@mediapipe/tasks-vision` (ES module + WASM via CDN), HTML5 Canvas, dan Web Audio API (tanpa bundler/build step).
2. **Python OSC Hand Tracker (`hand_tracker_osc.py`)** — membaca webcam melalui OpenCV, memproses landmark tangan dengan MediaPipe Tasks Python, menampilkan *debug preview* OpenCV (termasuk opsi peningkatan kontras *low-light* CLAHE), dan mengirim data OSC ke TouchDesigner.

---

## 2. Struktur Repositori

```text
Citra_Kelompok3/
├── .gitignore                  # Mengabaikan venv, __pycache__, file OS/editor
├── requirements.txt            # Dependensi Python (opencv-python, mediapipe, python-osc, numpy)
├── hand_tracker_osc.py         # Pelacak tangan Python + pengirim OSC untuk TouchDesigner
├── filters/                    # Filter sinyal & filter citra (Python)
│   ├── __init__.py
│   ├── one_euro_filter.py      # One Euro Filter (penghalus adaptif)
│   └── image_filters.py        # Gamma, bilateral denoise, Gaussian blur, sharpen, FilterChain
├── models/
│   └── hand_landmarker.task    # Model MediaPipe HandLandmarker (dipakai Python & Web)
└── web/
    ├── index.html              # Struktur DOM, HUD kontrol, telemetri, toolbar warna
    ├── style.css               # Styling fullscreen dark theme & glassmorphism HUD
    ├── app.js                  # Engine web: MediaPipe VIDEO mode, partikel, draw mode, audio
    └── oneEuroFilter.js        # One Euro Filter versi ES module
```

---

## 3. Cara Menjalankan

### A. Aplikasi Web (`web/`)
`web/app.js` memuat model secara relatif ke `../models/hand_landmarker.task` dan menggunakan ES module (`type="module"`), sehingga **wajib dijalankan via HTTP server dari root repositori** (bukan membuka `index.html` via `file://` dan bukan menjalankan server dari dalam folder `web/`).

```powershell
python -m http.server 8000
```
Lalu buka: `http://localhost:8000/web/`

> Catatan: Browser memerlukan akses internet untuk mengunduh `@mediapipe/tasks-vision` JS & WASM dari `cdn.jsdelivr.net` saat pertama kali dijalankan, serta izin webcam (`getUserMedia`).

### B. Python OSC Tracker (`hand_tracker_osc.py`)
```powershell
pip install -r requirements.txt
python hand_tracker_osc.py
```
- Target OSC default: `127.0.0.1:7000` (`OSC_IP`, `OSC_PORT`).
- Resolusi kamera diminta `1280x720` pada device `0`.
- Kontrol keyboard pada jendela OpenCV:
  - `c`: toggle CLAHE (*Contrast Limited Adaptive Histogram Equalization* pada channel L di ruang warna LAB untuk kondisi cahaya redup).
  - `o`: toggle mode smoothing posisi ujung jari antara `EMA` (default) dan `One Euro`.
  - `g`: toggle koreksi gamma (`FilterChain`).
  - `b`: toggle bilateral denoise (`FilterChain`).
  - `s`: toggle sharpen / unsharp mask (`FilterChain`).
  - `q` atau `ESC`: keluar.

---

## 4. Arsitektur & Konvensi Teknis Penting

### A. Kalibrasi Landmark & Gestur (Python & Web)
Kedua implementasi menggunakan definisi landmark MediaPipe dan rumus *scale-invariant openness* yang seragam:
- **Landmark kunci**:
  - `WRIST_IDX = 0`
  - `PALM_CENTER_IDX = 9` (Middle finger MCP, referensi ukuran telapak)
  - Ujung jari: `thumb = 4`, `index = 8`, `middle = 12`, `ring = 16`, `pinky = 20`
  - Mode Menggambar (`web/app.js`): `INDEX_PIP_IDX = 6`, `INDEX_TIP_IDX = 8` dengan fungsi `isIndexExtended(lms)` (`tipDist > pipDist * 1.12`).
- **Perhitungan Openness (`[0.0, 1.0]`)**:
  - Rata-rata jarak 3D dari 5 ujung jari ke wrist dibagi `palm_size` (jarak landmark `9` ke `0`).
  - Dinormalisasi dengan `OPEN_RATIO_MIN = 1.05` (kepalan/fist) dan `OPEN_RATIO_MAX = 1.85` (telapak terbuka lebar), lalu di-clamp `[0, 1]`.
- **Klasifikasi State (`classify_state` / `classifyState`)**:
  - `openness >= 0.65` → kode `2` (Open Palm)
  - `openness <= 0.30` → kode `-1` (Fist)
  - Selain itu → kode `1` (Neutral)
  - Saat tangan tidak terdeteksi di Python: kode `0` (`NO HAND`).
- **Smoothing**:
  - Default posisi & `openness` menggunakan EMA: `hand_tracker_osc.py` (`EMA_ALPHA_POS = 0.35`, `EMA_ALPHA_OPENNESS = 0.25`) dan `web/app.js` (`EMA_ALPHA_POS = 0.35`, `EMA_ALPHA_OPEN = 0.22`).
  - Opsional untuk posisi ujung jari (toggle tombol `o`): One Euro Filter (`ONE_EURO_MIN_CUTOFF = 1.0`, `ONE_EURO_BETA = 0.05`). Smoothing `openness` tetap memakai EMA.

> Jika mengubah konstanta kalibrasi (`OPEN_RATIO_MIN`, `OPEN_RATIO_MAX`, atau ambang batas `classify_state`), periksa apakah perubahan tersebut perlu disinkronkan antara `hand_tracker_osc.py` dan `web/app.js`.

### B. Perbedaan Koordinat & Mirroring (Jangan Tertukar)
- **`hand_tracker_osc.py`**:
  - Frame webcam di-flip horizontal (`cv2.flip(frame, 1)`) **sebelum** masuk ke `landmarker.detect_for_video(...)`.
  - Koordinat `y` dibalik (`1.0 - lm.y`) agar `0.0` di bawah dan `1.0` di atas (mengikuti konvensi UV TouchDesigner).
- **`web/app.js`**:
  - Frame dari `<video>` digambar apa adanya ke offscreen `procCanvas` (`640x360`) untuk deteksi.
  - Mirroring horizontal dilakukan secara matematis (`1.0 - lm.x`) pada koordinat layar, dan via transformasi canvas (`ctx.scale(-1, 1)`) saat merender feed kamera.
  - Koordinat `y` tetap mengikuti sistem Canvas (`0` di atas).

### C. Guard Timestamp Monotonik MediaPipe (`VIDEO` Mode)
Baik `hand_tracker_osc.py` (`last_ts_ms`) maupun `web/app.js` (`lastDetectTs`) memiliki penjagaan agar timestamp yang dikirim ke `detect_for_video` / `detectForVideo` selalu meningkat secara ketat (`if ts <= lastTs: ts = lastTs + 1`). **Jangan menghapus guard ini** karena MediaPipe `VIDEO` mode akan melempar error jika menerima timestamp yang sama atau mundur.

### D. Kontrak Pesan OSC (`hand_tracker_osc.py`)
Alamat OSC yang dikirim per frame ke TouchDesigner:
- `/finger/thumb`, `/finger/index`, `/finger/middle`, `/finger/ring`, `/finger/pinky` → `[x, y, z]` (`float`)
- `/hand/detected` → `0` atau `1` (`int`)
- `/hand/openness` → `[0.0, 1.0]` (`float`)
- `/hand/state` → `-1`, `0`, `1`, atau `2` (`int`)

Jangan mengubah nama alamat atau tipe payload OSC secara sepihak karena TouchDesigner mengandalkan skema ini.

### E. Fitur & State pada Web App (`web/app.js`)
- **Mode Visual (`visualMode`)**: bergantian lewat `#btnMode`:
  1. `"fluid"` (*Mode: Fluid Partikel*) — orb bercahaya dengan gradien radial.
  2. `"nature"` (*Mode: Taman Cahaya*) — partikel elips menyerupai daun/kelopak bercahaya.
  3. `"draw"` (*Mode: Menggambar (Telunjuk)*) — menampilkan kamera *full-screen* (`getCameraCoverRect`) + kanvas goresan persisten `drawCanvas` + toolbar warna `#drawToolbar` (`DRAW_COLORS`).
- **Sistem Partikel**: dibatasi `MAX_PARTICLES = 650` dengan *flow field* sinusoidal ringan dan tingkat kecerahan global (`globalBrightness`) yang meredup saat `FIST` dan terang saat `OPEN PALM`.
- **Audio (`SensoryAudio`)**: Web Audio API (`sine` + `lowpass` filter 1200 Hz) menggunakan tangga nada pentatonik `PENTATONIC_HZ` (`C4`–`E5`). Bunyi hanya dipicu saat `audioEnabled === true`, `openness >= 0.62`, cooldown `0.24` detik, dan kecepatan jari telunjuk (`idx === 1`) melebihi `2.5` px/frame.
- **Bahasa UI**: Teks UI, status, dan label di `web/index.html`, `web/app.js`, serta pesan console/error di `hand_tracker_osc.py` menggunakan **Bahasa Indonesia**. Pertahankan konsistensi bahasa ini saat menambah fitur UI baru.

---

## 5. Panduan Modifikasi & Verifikasi untuk Agent

- **Tanpa Build Tool / Package Manager JS**: Jangan menambahkan `package.json`, bundler, atau framework JS kecuali diminta eksplisit oleh user; pertahankan struktur HTML/CSS/ESM murni di `web/`.
- **Jaga `models/hand_landmarker.task`**: Jangan memindahkan atau mengganti path `models/hand_landmarker.task` tanpa memperbarui referensi di `hand_tracker_osc.py` (`MODEL_PATH`) dan `web/app.js` (`modelAssetPath`).
- **Jaga Komentar & Docstring**: Pertahankan komentar/docstring yang sudah ada dan tidak terkait dengan perubahan Anda.
- **Verifikasi Perubahan**:
  - Belum terdapat *automated test suite* maupun konfigurasi linter di repositori ini.
  - Setelah mengubah kode Python, jalankan pemeriksaan sintaks dengan `python -m py_compile hand_tracker_osc.py filters/one_euro_filter.py filters/image_filters.py` (dan uji langsung dengan webcam jika memungkinkan).
  - Setelah mengubah kode JS di `web/`, periksa sintaks dengan `node --check web/app.js` dan `node --check web/oneEuroFilter.js`, lalu verifikasi di browser melalui HTTP server dari root repositori (`python -m http.server`).

---

## 6. Ringkasan Fitur Filter (One Euro Filter & Filter Citra)

Proyek ini menyediakan dua mekanisme pemrosesan tambahan untuk kebutuhan pengolahan citra dan penghalusan sinyal, dengan perilaku default tetap mempertahankan EMA dan semua filter citra dalam kondisi nonaktif:

### A. Filter Sinyal Adaptif — One Euro Filter (`filters/one_euro_filter.py`, `web/oneEuroFilter.js`)
- **Tujuan**: Alternatif adaptif untuk EMA pada posisi ujung jari `(x, y, z)`. Saat tangan diam, frekuensi cutoff turun mendekati `min_cutoff` sehingga jitter berkurang; saat tangan bergerak cepat, cutoff naik proporsional terhadap `beta` agar respons tetap cepat.
- **Konfigurasi**: `min_cutoff = 1.0`, `beta = 0.05`, `d_cutoff = 1.0` (di Python via `OneEuroFilter3D`, di Web via `OneEuroFilter`).
- **Kontrol & Telemetri**:
  - Tekan tombol `o` pada jendela OpenCV ([hand_tracker_osc.py](hand_tracker_osc.py)) atau di browser ([web/app.js](web/app.js)) untuk berpindah antara `Smoothing: EMA` dan `Smoothing: One Euro`.
  - Di Python, waktu `t` diambil dari timestamp monotonik `ts_ms / 1000.0`; di Web, menggunakan `performance.now() / 1000`.
  - Filter di-`reset()` saat tangan tidak terdeteksi, dan kedua state filter (EMA & One Euro) di-reset saat mode di-toggle agar tidak terjadi lonjakan posisi.
  - Smoothing `openness` tetap menggunakan EMA, dan guard timestamp monotonik (`last_ts_ms` / `lastDetectTs`) tidak diubah.

### B. Filter Citra Pra-pemrosesan (`filters/image_filters.py`, khusus Python)
- **Fungsi tersedia**: `gamma_correct` (LUT koreksi gamma), `denoise` (bilateral filter yang menjaga tepi), `gaussian_blur` (low-pass), dan `sharpen` (unsharp mask).
- **`FilterChain` di `hand_tracker_osc.py`**:
  - Diterapkan setelah `cv2.flip(frame, 1)` dan **sebelum** CLAHE serta deteksi `HandLandmarker` (urutan aktif: `denoise` → `gamma_correct` → `sharpen`).
  - Toggle keyboard: `g` (Gamma), `b` (Bilateral Denoise), `s` (Sharpen).
  - Status aktif (`chain.status()`) ditampilkan langsung pada HUD jendela debug OpenCV.
