# VoiceGate v3 — mic yang cuma dengar kamu

Filter mikrofon real-time: hanya suara **kamu** yang diteruskan — suara orang
lain, gonggongan anjing, motor lewat, dan noise lain di-mute. Hasilnya bisa
dipakai sebagai mic virtual di Discord/Zoom/Meet lewat VB-Cable.

Pipeline per blok 160 ms:

```
mic 48k -> RNNoise (buang noise non-ucapan) -> Silero VAD (ucapan manusia?)
        -> CAM++ speaker verification (suara KAMU?) -> gate -> output 48k
```

Tiga lapis pertahanan:
1. **RNNoise** membersihkan noise (kipas, motor, gonggongan) dari audio —
   termasuk saat kamu sedang bicara, jadi suara yang lolos ikut bersih.
2. **VAD** menutup gate untuk segala bunyi yang bukan ucapan manusia.
3. **Speaker verification** menutup gate untuk ucapan yang bukan suara kamu.

## Yang membuat versi ini "bagus banget"

- **Denoiser RNNoise 48 kHz** — noise stasioner diredam hingga -79 dB, dan
  karena native 48 kHz, kualitas audio penuh tetap terjaga (bukan 16 kHz
  "kualitas telepon"; 16 kHz hanya dipakai model analisis).
- **Inferensi ONNX** — keputusan identitas ~25 ms (v1: ~350 ms); total
  pipeline 30-48 ms per blok 160 ms, CPU adem.
- **Lookahead 320 ms** — output ditunda sedikit sehingga keputusan gate
  selesai *sebelum* audionya diputar: awal kalimat kamu tidak kepotong,
  dan suara orang lain tertahan sebelum sempat terdengar.
- **Hysteresis + smoothing** — gate buka di atas threshold dan baru tutup
  jauh di bawahnya, skornya di-smooth antar blok, plus *hold* 1 detik di
  jeda kata — tidak putus-putus di tengah kalimat.

## Setup (sekali saja)

Dependensi sudah terpasang di `.venv`. Kalau perlu install ulang:

```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

Model speaker (29 MB) sudah ada di `models/`. Kalau hilang:
download `wespeaker_en_voxceleb_CAM++.onnx` dari release *speaker-recongition-models*
di GitHub k2-fsa/sherpa-onnx, simpan sebagai `models/speaker_campplus_voxceleb.onnx`.

Untuk jadi mic virtual, install **VB-Cable** (gratis): https://vb-audio.com/Cable/
— download, klik kanan `VBCABLE_Setup_x64.exe` → Run as administrator → restart.

## Pemakaian

```
.venv\Scripts\python enroll.py             # 1. rekam profil suara (3 x 12 detik, tempat tenang)
.venv\Scripts\python app.py --monitor      # 2. tes dulu: dengar hasilnya di headphone
.venv\Scripts\python app.py --output cable # 3. produksi: alirkan ke VB-Cable
```

Lalu di Discord/Zoom pilih mic: **CABLE Output (VB-Audio Virtual Cable)**.

Opsi berguna:

- `--list` — daftar perangkat audio; pilih mic dengan `--input <index>`.
- `--delay-ms 160` — perkecil lookahead kalau butuh latensi lebih rendah
  (min 160; makin kecil, makin sedikit waktu berpikir gate sebelum blok
  diputar).
- `--threshold 0.35` — override threshold tanpa mengedit config.json.
- `--no-denoise` — matikan tahap RNNoise (hemat sedikit CPU; lapis VAD dan
  verifikasi identitas tetap jalan).

## Tuning

- Terminal menampilkan `kemiripan=` live. Saat **kamu** bicara biasanya
  0.5–0.8; orang lain biasanya < 0.25.
- Threshold di `config.json`. Suara kamu sering ke-mute → turunkan;
  suara orang lain bocor → naikkan.
- Ulangi `enroll.py` kalau ganti mic — profil sebaiknya direkam dengan mic
  yang dipakai sehari-hari.

## Keterbatasan yang tersisa

- **Latensi total ±320–420 ms** (lookahead + buffer perangkat). Nyaman untuk
  meeting; untuk duet musik real-time akan terasa.
- **Ucapan orang lain barengan persis** — RNNoise membuang *noise* saat kamu
  bicara, tapi TIDAK membuang *ucapan* orang lain yang tumpang tindih dengan
  ucapanmu (bagi denoiser, ucapan ya ucapan). Selama kamu ikut bicara, suara
  campuran itu ikut lolos. Kalau orang lain menyela saat gate sedang terbuka,
  butuh ±2–3 blok untuk menutup, jadi sepotong kecil suaranya bisa lolos.
- **Suara sangat mirip** (saudara kandung) bisa menembus; naikkan threshold.
- RNNoise paling kuat untuk noise stasioner (kipas, dengung motor, hujan);
  bunyi impulsif tunggal (satu gonggongan keras persis saat kamu bicara)
  hanya teredam sebagian — lapis VAD/gate yang menahannya saat kamu diam.
