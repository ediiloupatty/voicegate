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

from engine import SR_IO, VoiceEngine, Decimator, Denoiser, cosine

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
        embeddings.append(engine.embed(clip16))
        print(f"  OK (level RMS {rms:.3f})")

    # Konsistensi antar klip: kalau rendah, rekamannya kurang bagus.
    sims = [cosine(embeddings[a], embeddings[b])
            for a in range(len(embeddings)) for b in range(a + 1, len(embeddings))]
    self_sim = float(np.mean(sims))
    print(f"\nKemiripan antar klip kamu sendiri: {self_sim:.2f} "
          f"(bagus jika > 0.60; di bawah 0.45 sebaiknya ulangi di tempat tenang)")

    profile = np.mean(embeddings, axis=0)
    profile /= np.linalg.norm(profile) + 1e-9
    np.save("profile.npy", profile)

    # Threshold di tengah-tengah: jauh di bawah kemiripan-diri kamu,
    # jauh di atas kemiripan tipikal orang lain (< 0.25).
    threshold = round(max(0.30, min(0.50, self_sim * 0.55)), 2)
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold}, f, indent=2)

    print(f"Tersimpan: profile.npy + config.json (threshold {threshold})")
    print("Lanjut: .venv\\Scripts\\python app.py --monitor  (tes pakai headphone)")


if __name__ == "__main__":
    main()
