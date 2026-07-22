# Diagnosis VoiceGate: rekam 8 detik, lalu ukur kemiripan dengan profil di
# TIAP tahap pipeline untuk menemukan di mana skor jatuh.
#
#   .venv\Scripts\python debug.py     (bicara terus selama 8 detik)

import json
import sys

import numpy as np
import sounddevice as sd

from engine import (SR_IO, SR_MODEL, BLOCK_IO, EMB_WINDOW, VoiceEngine,
                    Decimator, Denoiser, cosine)

SECONDS = 8


def main() -> None:
    try:
        profile = np.load("profile.npy")
        with open("config.json", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError as e:
        sys.exit(f"{e.filename} belum ada — jalankan enroll.py dulu.")

    device = None
    if config.get("input_name"):
        for i, d in enumerate(sd.query_devices()):
            if d["name"] == config["input_name"] and d["max_input_channels"] > 0:
                device = i
                break
    print(f"Mic: {sd.query_devices(device)['name'] if device is not None else 'default'}")

    print("Memuat model...")
    engine = VoiceEngine()

    input(f"Tekan Enter lalu BICARA TERUS selama {SECONDS} detik...")
    raw = sd.rec(SECONDS * SR_IO, samplerate=SR_IO, channels=1,
                 dtype="float32", device=device)
    sd.wait()
    raw = raw[:, 0]

    # Simpan untuk analisis offline (hapus saja kalau sudah tidak perlu).
    import soundfile as sf
    sf.write("debug_clip.wav", raw, SR_IO)
    print("(rekaman tersimpan ke debug_clip.wav)")

    rms = float(np.sqrt(np.mean(raw ** 2)))
    peak = float(np.abs(raw).max())
    print(f"\n[level]   RMS={rms:.4f}  peak={peak:.3f}"
          f"{'  <-- TERLALU KECIL' if rms < 0.005 else ''}"
          f"{'  <-- CLIPPING' if peak > 0.99 else ''}")

    den = Denoiser()
    denoised = den(raw)
    dn_rms = float(np.sqrt(np.mean(denoised ** 2)))
    print(f"[denoise] RMS sesudah={dn_rms:.4f} "
          f"(rasio {dn_rms / (rms + 1e-9):.2f} — di bawah 0.5 berarti "
          f"denoiser memakan suaramu)")

    raw16 = Decimator()(raw)
    den16 = Decimator()(denoised)

    # Rasio ucapan menurut VAD
    probs = []
    for i in range(0, len(den16) - 512 + 1, 512):
        probs.append(engine.speech_prob(den16[i:i + 512]))
    engine.reset_vad()
    ratio = float(np.mean([p >= 0.5 for p in probs]))
    print(f"[vad]     porsi terdeteksi ucapan={ratio:.0%}"
          f"{'  <-- kamu banyak diam?' if ratio < 0.5 else ''}")

    # Kemiripan klip penuh, tanpa vs dengan denoiser
    sim_raw = cosine(profile, engine.embed(raw16))
    sim_den = cosine(profile, engine.embed(den16))
    print(f"[embed]   kemiripan klip penuh: tanpa denoise={sim_raw:.2f}  "
          f"dengan denoise={sim_den:.2f}")

    # Sapuan panjang jendela: di mana skor mulai jatuh?
    for sec in (1.0, 1.5, 2.0, 2.5, 3.0):
        n = int(sec * SR_MODEL)
        sims = [cosine(profile, engine.embed(den16[s:s + n]))
                for s in range(0, len(den16) - n + 1, SR_MODEL // 2)]
        print(f"[window]  jendela {sec:.1f}s vs profil: "
              f"median={float(np.median(sims)):.2f}  max={max(sims):.2f}")

    # Apakah embedding jendela pendek konsisten SATU SAMA LAIN?
    # Kalau iya, solusinya: profil juga dibangun dari jendela pendek.
    wins = [engine.embed(den16[s:s + EMB_WINDOW])
            for s in range(0, len(den16) - EMB_WINDOW + 1, SR_MODEL)]
    mutual = [cosine(wins[a], wins[b])
              for a in range(len(wins)) for b in range(a + 1, len(wins))]
    print(f"[mutual]  antar jendela 1.5s: median={float(np.median(mutual)):.2f}")

    # Eksperimen kunci: profil dari jendela 1.5s paruh PERTAMA klip,
    # diuji terhadap jendela 1.5s paruh KEDUA. Kalau tinggi -> perbaiki
    # enroll.py agar membangun profil dari jendela pendek.
    half = len(den16) // 2
    first = [engine.embed(den16[s:s + EMB_WINDOW])
             for s in range(0, half - EMB_WINDOW + 1, SR_MODEL // 2)]
    p_short = np.mean(first, axis=0)
    p_short /= np.linalg.norm(p_short) + 1e-9
    tests = [cosine(p_short, engine.embed(den16[s:s + EMB_WINDOW]))
             for s in range(half, len(den16) - EMB_WINDOW + 1, SR_MODEL // 2)]
    print(f"[short-p] profil-pendek vs jendela 1.5s baru: "
          f"median={float(np.median(tests)):.2f}  min={min(tests):.2f}")

    # Konsistensi suara HARI INI dengan dirinya sendiri (tanpa profil):
    # kalau ini tinggi tapi kemiripan ke profil rendah -> profilnya yang aneh.
    third = len(den16) // 3
    parts = [engine.embed(den16[i * third:(i + 1) * third]) for i in range(3)]
    self_today = float(np.mean([cosine(parts[a], parts[b])
                                for a in range(3) for b in range(a + 1, 3)]))
    print(f"[self]    konsistensi suara hari ini={self_today:.2f}  "
          f"(vs kemiripan ke profil {sim_den:.2f} — kalau self tinggi tapi "
          f"profil rendah, profilnya yang bermasalah -> enroll ulang)")


if __name__ == "__main__":
    main()
