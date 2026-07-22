# VoiceGate v3 — mic yang cuma meloloskan suara kamu, plus denoiser.
#
#   .venv\Scripts\python app.py --list            lihat daftar perangkat audio
#   .venv\Scripts\python app.py --monitor         tes: dengarkan hasil di output default
#   .venv\Scripts\python app.py --output cable    kirim ke VB-Cable (jadi virtual mic)
#
# Pipeline per blok 160 ms (semua di thread worker; callback audio hanya
# memindahkan blok):
#
#   mic 48k -> RNNoise (buang noise non-ucapan: anjing, motor, kipas)
#           -> decimate 16k -> Silero VAD -> CAM++ speaker verification
#           -> gate (hysteresis + EMA + hold) -> gain + fade -> output 48k
#
# Output ditunda `--delay-ms` (default 320 = 2 blok) sehingga keputusan gate
# selesai SEBELUM bloknya diputar — awal kalimat tidak kepotong, suara orang
# lain tertahan sebelum sempat terdengar.

import argparse
import collections
import json
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from engine import (SR_IO, BLOCK_IO, BLOCK_MS, EMB_WINDOW, VoiceEngine,
                    Decimator, Denoiser, cosine)

VAD_ON = 0.5          # di bawah ini = bukan ucapan
HOLD_SECONDS = 1.0    # gate bertahan terbuka di jeda antar kata
CLOSE_DELTA = 0.10    # thr_close = thr_open - delta (hysteresis)
EMA_ALPHA = 0.5       # smoothing skor kemiripan antar blok
LOW_BLOCKS = 2        # blok berturut-turut di bawah thr_close sebelum tutup
RAMP = 480            # 10 ms fade @48k saat gate buka/tutup


def find_cable_output() -> int:
    for i, d in enumerate(sd.query_devices()):
        if "CABLE Input" in d["name"] and d["max_output_channels"] > 0:
            return i
    sys.exit("VB-Cable tidak ditemukan. Install dari https://vb-audio.com/Cable/ "
             "atau pakai --monitor untuk tes tanpa VB-Cable.")


def main() -> None:
    ap = argparse.ArgumentParser(description="VoiceGate v3 — mic satu suara + denoiser")
    ap.add_argument("--list", action="store_true", help="tampilkan daftar perangkat audio")
    ap.add_argument("--input", type=int, default=None, help="index perangkat mic")
    ap.add_argument("--output", default=None,
                    help="index perangkat output, atau 'cable' untuk VB-Cable")
    ap.add_argument("--monitor", action="store_true",
                    help="kirim hasil ke output default (tes pakai headphone!)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override threshold kemiripan dari config.json")
    ap.add_argument("--delay-ms", type=int, default=320,
                    help="lookahead output dalam ms (default 320, min 160)")
    ap.add_argument("--no-denoise", action="store_true",
                    help="matikan tahap RNNoise (hemat sedikit CPU)")
    args = ap.parse_args()

    if args.list:
        print(sd.query_devices())
        return

    try:
        profile = np.load("profile.npy")
    except FileNotFoundError:
        sys.exit("profile.npy belum ada — jalankan dulu: .venv\\Scripts\\python enroll.py")

    try:
        with open("config.json", encoding="utf-8") as f:
            config = json.load(f)
    except (FileNotFoundError, ValueError):
        config = {}

    thr_open = args.threshold
    if thr_open is None:
        thr_open = float(config.get("threshold", 0.40))
    thr_close = thr_open - CLOSE_DELTA

    # Tanpa --input, pakai mic yang dipakai saat enroll (dicari berdasarkan
    # nama, karena index perangkat bisa bergeser antar sesi).
    in_device = args.input
    if in_device is None and config.get("input_name"):
        for i, d in enumerate(sd.query_devices()):
            if d["name"] == config["input_name"] and d["max_input_channels"] > 0:
                in_device = i
                break
        if in_device is None:
            print(f"Peringatan: mic profil '{config['input_name']}' tidak "
                  "ditemukan — memakai mic default.")
        else:
            print(f"Mic profil: [{in_device}] {config['input_name']}")

    if args.monitor:
        out_device = None
    elif args.output == "cable":
        out_device = find_cable_output()
    elif args.output is not None:
        out_device = int(args.output)
    else:
        out_device = find_cable_output()

    print("Memuat model...")
    engine = VoiceEngine()
    denoiser = None if args.no_denoise else Denoiser()
    if profile.shape[0] != engine.dim:
        sys.exit(f"profile.npy dim {profile.shape[0]} != model dim {engine.dim} — "
                 "model berubah, jalankan ulang enroll.py")

    # Pre-warm: inferensi pertama ONNX/torch paling lambat; jalankan sekali
    # di sini supaya blok-blok awal stream tidak underrun.
    engine.embed(np.zeros(EMB_WINDOW, dtype=np.float32))
    engine.speech_prob(np.zeros(EMB_WINDOW, dtype=np.float32)[:2560])
    engine.reset_vad()

    # Antrian masuk (blok mentah dari callback) dan keluar (blok siap putar).
    in_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=16)
    delay_blocks = max(1, round(args.delay_ms / BLOCK_MS))
    out_q: "collections.deque[np.ndarray]" = collections.deque(
        [np.zeros(BLOCK_IO, dtype=np.float32)] * delay_blocks)
    out_lock = threading.Lock()

    stats = {"prob": 0.0, "sim": 0.0, "ema": 0.0, "lag": 0, "underrun": 0,
             "open": False}

    def worker() -> None:
        decim = Decimator()
        window = np.zeros(EMB_WINDOW, dtype=np.float32)
        ema = 0.0
        gain = 0.0
        low_count = 0
        hold_until = 0.0
        silent_blocks = 0
        gate = False

        while True:
            block48 = in_q.get()
            stats["lag"] = in_q.qsize()

            if denoiser is not None:
                block48 = denoiser(block48)

            block16 = decim(block48)
            window = np.concatenate([window[len(block16):], block16])

            prob = engine.speech_prob(block16)
            stats["prob"] = prob
            now = time.monotonic()

            if prob >= VAD_ON:
                silent_blocks = 0
                sim = cosine(profile, engine.embed(window))
                stats["sim"] = sim
                ema = EMA_ALPHA * sim + (1 - EMA_ALPHA) * ema

                if ema >= thr_open:
                    low_count = 0
                    hold_until = now + HOLD_SECONDS
                    gate = True
                elif ema <= thr_close:
                    low_count += 1
                    if low_count >= LOW_BLOCKS:
                        gate = False  # jelas bukan kamu — tutup segera
                else:
                    # zona abu-abu (mis. suara campur): pertahankan keadaan,
                    # tapi kalau sedang terbuka jangan biarkan hold kedaluwarsa
                    low_count = 0
                    if gate:
                        hold_until = now + HOLD_SECONDS
            else:
                low_count = 0
                ema *= 0.8  # skor meluruh saat hening
                if gate and now >= hold_until:
                    gate = False
                silent_blocks += 1
                if silent_blocks == 200:  # ±32 s hening — segarkan state VAD
                    engine.reset_vad()
                    silent_blocks = 0
            stats["ema"] = ema
            stats["open"] = gate

            # Terapkan gain + fade di sini, supaya callback tetap ringan.
            target = 1.0 if gate else 0.0
            out = block48 * target
            if target != gain:
                out[:RAMP] = block48[:RAMP] * np.linspace(
                    gain, target, RAMP, dtype=np.float32)
                gain = target

            with out_lock:
                out_q.append(out)
                # Worker sempat tertinggal lalu menyusul: buang kelebihan
                # supaya latensi tidak bertambah permanen.
                while len(out_q) > delay_blocks + 2:
                    out_q.popleft()

    threading.Thread(target=worker, daemon=True).start()

    started = time.monotonic()

    def callback(indata, outdata, frames, t, status) -> None:
        try:
            in_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass
        with out_lock:
            depth = len(out_q)
            if depth == 0:
                play = None  # worker belum sempat mengisi
            elif depth < delay_blocks and not stats["open"]:
                # Antrian tergerus (burst priming PortAudio saat start, dsb.).
                # Selagi gate tertutup output memang hening — jangan pop,
                # biarkan antrian terisi kembali ke kedalaman lookahead penuh.
                play = None
            else:
                play = out_q.popleft()
        if play is None:
            if time.monotonic() - started > 2.0:
                stats["underrun"] += 1
            outdata[:, 0] = 0.0
        else:
            outdata[:, 0] = play

    print(f"Jalan. buka>={thr_open:.2f} tutup<={thr_close:.2f}  "
          f"lookahead={delay_blocks * BLOCK_MS} ms  hold={HOLD_SECONDS}s  "
          f"denoise={'off' if args.no_denoise else 'on'}  "
          f"output={'monitor' if args.monitor else out_device}")
    print("Bicara untuk membuka gate. Ctrl+C untuk berhenti.\n")

    with sd.Stream(samplerate=SR_IO, blocksize=BLOCK_IO, channels=1,
                   dtype="float32", device=(in_device, out_device),
                   callback=callback):
        try:
            while True:
                mark = "TERBUKA " if stats["open"] else "tertutup"
                print(f"\r  gate: {mark}  ucapan={stats['prob']:.2f}  "
                      f"kemiripan={stats['sim']:.2f} (rata {stats['ema']:.2f})  "
                      f"antrian={stats['lag']}  underrun={stats['underrun']}   ",
                      end="", flush=True)
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("\nBerhenti.")


if __name__ == "__main__":
    main()
