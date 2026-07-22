# VoiceGate — setup 1-klik. Jalankan lewat setup.bat (double-click).
# Idempoten: langkah yang sudah beres otomatis dilewati, jadi aman
# dijalankan ulang (misal setelah restart karena install driver).

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host ""
Write-Host "=== VoiceGate Setup ===" -ForegroundColor Cyan
Write-Host ""

# ── [1/5] Driver VB-Cable ───────────────────────────────────────────────────
$cableExe = 'C:\Users\edi loupatty\Downloads\Compressed\VBCABLE_Driver_Pack45\VBCABLE_Setup_x64.exe'

function Test-Cable {
    $d = Get-CimInstance Win32_SoundDevice -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -like '*CABLE*' -or $_.Name -like '*VB-Audio*' }
    return ($null -ne $d)
}

if (Test-Cable) {
    Write-Host "[1/5] VB-Cable: sudah terpasang" -ForegroundColor Green
} elseif (-not (Test-Path $cableExe)) {
    Write-Host "[1/5] Installer VB-Cable tidak ditemukan di:" -ForegroundColor Yellow
    Write-Host "      $cableExe"
    Write-Host "      Download dari https://vb-audio.com/Cable/ lalu jalankan setup ini lagi."
} else {
    Write-Host "[1/5] Memasang driver VB-Cable (akan muncul prompt admin)..."
    Write-Host "      Kalau jendela installer muncul, klik 'Install Driver'."
    Start-Process -FilePath $cableExe -ArgumentList '-i','-h' -Verb RunAs -Wait
    Start-Sleep -Seconds 3
    if (Test-Cable) {
        Write-Host "      VB-Cable terpasang." -ForegroundColor Green
    } else {
        Write-Host "      Driver belum terdeteksi — biasanya butuh RESTART." -ForegroundColor Yellow
        Write-Host "      Restart laptop, lalu jalankan setup.bat ini sekali lagi." -ForegroundColor Yellow
    }
}

# ── [2/5] Python venv + dependensi ──────────────────────────────────────────
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path $py) {
    Write-Host "[2/5] Python venv: OK" -ForegroundColor Green
} else {
    Write-Host "[2/5] Membuat venv + install dependensi (sekali saja, bisa 5-10 menit)..."
    python -m venv .venv
    & $py -m pip install --quiet --upgrade pip
    & $py -m pip install --quiet torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    & $py -m pip install --quiet -r requirements.txt
}

# ── [3/5] Model speaker verification ────────────────────────────────────────
$model = Join-Path $PSScriptRoot 'models\speaker_campplus_voxceleb.onnx'
if (Test-Path $model) {
    Write-Host "[3/5] Model speaker: OK" -ForegroundColor Green
} else {
    Write-Host "[3/5] Download model speaker (29 MB)..."
    New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot 'models') | Out-Null
    $url = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B.onnx'
    Invoke-WebRequest -Uri $url -OutFile $model
}

# ── [4/5] Profil suara ──────────────────────────────────────────────────────
if (Test-Path (Join-Path $PSScriptRoot 'profile.npy')) {
    Write-Host "[4/5] Profil suara: OK" -ForegroundColor Green
} else {
    Write-Host "[4/5] Rekam profil suara kamu (3 x 12 detik, di tempat tenang)."
    Write-Host ""
    & $py -c "import sounddevice as sd; [print(f'  {i}: ' + d['name']) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]"
    Write-Host ""
    $idx = Read-Host "Ketik index mic yang mau dipakai (Enter = default)"
    if ($idx -eq '') { & $py enroll.py } else { & $py enroll.py --device $idx }
}

# ── [5/5] Shortcut desktop ──────────────────────────────────────────────────
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'VoiceGate.lnk'))
$lnk.TargetPath = Join-Path $PSScriptRoot 'VoiceGate.bat'
$lnk.WorkingDirectory = $PSScriptRoot
$lnk.Description = 'VoiceGate - mic yang cuma dengar kamu'
$lnk.Save()
Write-Host "[5/5] Shortcut 'VoiceGate' dibuat di Desktop" -ForegroundColor Green

Write-Host ""
Write-Host "Selesai! Pemakaian sehari-hari:" -ForegroundColor Cyan
Write-Host "  1. Double-click 'VoiceGate' di Desktop (biarkan jendelanya terbuka)"
Write-Host "  2. Di Discord/Zoom pilih mic: 'CABLE Output (VB-Audio Virtual Cable)'"
Write-Host ""
