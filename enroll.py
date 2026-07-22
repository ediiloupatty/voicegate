# Rekam profil suara pemilik. Jalankan SEKALI di tempat yang tenang:
#
#   .venv\Scripts\python enroll.py
#
# Merekam 3 klip x 12 detik (baca kalimat yang ditampilkan), lalu menyimpan:
#   profile.npy  - embedding rata-rata suara kamu
#   config.json  - threshold yang disarankan (bisa diubah manual)
#
# Rekaman diambil di 48 kHz lalu di-decimate dengan pipeline yang SAMA dengan
# app.py, supaya profil dan audio runtime melewati filter yang identik.

import argparse
import json
import sys

import numpy as np
import sounddevice as sd

from engine import (SR_IO, SR_MODEL, EMB_WINDOW, VoiceEngine, Decimator,
                    Denoiser, cosine)

CLIP_SECONDS = 12
PROMPTS = [
    "Ceritakan apa yang kamu kerjakan hari ini, santai saja seperti ngobrol biasa.",
    "Hitung mundur dari dua puluh ke satu, lalu sebutkan nama hari dalam seminggu.",
    "Ceritakan lagu atau film favoritmu dan kenapa kamu menyukainya.",
]


def record_clip(seconds: int, device) -> np.ndarray:
    print(f"  Merekam {seconds} detik... bicara terus sampai selesai.")
    audio = sd.rec(int(seconds * SR_IO), samplerate=SR_IO,
                   channels=1, dtype="float32", device=device)
    sd.wait()
    return audio[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Rekam profil suara untuk VoiceGate")
    ap.add_argument("--device", type=int, default=None,
                    help="index mic (lihat: python app.py --list)")
    args = ap.parse_args()

    print("Memuat model...")
    engine = VoiceEngine()

    embeddings = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\nKlip {i}/{len(PROMPTS)} — baca / improvisasi dari ini:")
        print(f'  "{prompt}"')
        input("  Tekan Enter untuk mulai merekam...")
        clip48 = record_clip(CLIP_SECONDS, args.device)

        rms = float(np.sqrt(np.mean(clip48 ** 2)))
        if rms < 0.005:
            print(f"  Level suara terlalu kecil (RMS {rms:.4f}). "
                  "Cek mic / bicara lebih dekat, lalu ulangi.")
            sys.exit(1)
        # Lewati pipeline yang sama dengan runtime (denoise -> decimate)
        # supaya profil dan audio live "terdengar" identik bagi model.
        clip16 = Decimator()(Denoiser()(clip48))

        # Profil dibangun dari jendela 1.5 s — PANJANG YANG SAMA dengan yang
        # dipakai gate saat runtime. Embedding klip panjang dan jendela pendek
        # tidak sebanding (duration mismatch): profil dari klip 12 s hanya
        # skor ~0.2 terhadap jendela 1.5 s suara orang yang sama.
        wins = []
        hop = SR_MODEL * 3 // 4  # geser 0.75 s
        for s in range(0, len(clip16) - EMB_WINDOW + 1, hop):
            w = clip16[s:s + EMB_WINDOW]
            if engine.speech_ratio(w) >= 0.6:  # buang jendela yang banyak jeda
                wins.append(engine.embed(w))
        if len(wins) < 3:
            print("  Terlalu banyak jeda di klip ini — bicara lebih "
                  "terus-menerus, lalu ulangi enroll.")
            sys.exit(1)
        embeddings.append(wins)
        print(f"  OK (level RMS {rms:.3f}, {len(wins)} jendela ucapan)")

    # Konsistensi antar klip (dibanding lewat rata-rata jendela per klip):
    # kalau rendah, rekamannya kurang bagus.
    clip_means = []
    for wins in embeddings:
        m = np.mean(wins, axis=0)
        clip_means.append(m / (np.linalg.norm(m) + 1e-9))
    sims = [cosine(clip_means[a], clip_means[b])
            for a in range(len(clip_means)) for b in range(a + 1, len(clip_means))]
    self_sim = float(np.mean(sims))
    print(f"\nKemiripan antar klip kamu sendiri: {self_sim:.2f} "
          f"(bagus jika > 0.60; di bawah 0.45 sebaiknya ulangi di tempat tenang)")

    all_wins = [w for wins in embeddings for w in wins]
    profile = np.mean(all_wins, axis=0)
    profile /= np.linalg.norm(profile) + 1e-9
    np.save("profile.npy", profile)

    # Threshold di tengah-tengah: jauh di bawah kemiripan-diri kamu,
    # jauh di atas kemiripan tipikal orang lain (< 0.25).
    threshold = round(max(0.30, min(0.50, self_sim * 0.55)), 2)
    # Simpan NAMA mic (bukan index — index bisa bergeser antar sesi) supaya
    # app.py otomatis memakai mic yang sama dengan profil.
    dev_index = args.device if args.device is not None else sd.default.device[0]
    input_name = sd.query_devices(dev_index)["name"]
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "input_name": input_name}, f, indent=2)

    print(f"Tersimpan: profile.npy + config.json (threshold {threshold})")
    print("Lanjut: .venv\\Scripts\\python app.py --monitor  (tes pakai headphone)")


if __name__ == "__main__":
    main()
