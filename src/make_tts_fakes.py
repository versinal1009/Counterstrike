"""
make_tts_fakes.py — generate FAKE (AI) voice clips with Gnani Vachana TTS, label them, and test the detector on them.

Your API key stays on your laptop: set it as an environment variable, never in code or chat.

    # PowerShell (this terminal only)
    $env:GNANI_API_KEY = "paste-your-key-here"

    # 200 English clips over all 76 Gnani voices (both models) — training data for v1.2
    py -3.11 src/make_tts_fakes.py --n 200

    # 20 clips, then check them with the detector
    py -3.11 src/make_tts_fakes.py --n 20 --check

    # Hindi clips (the detector was trained on English only: shows how it copes with a new language)
    py -3.11 src/make_tts_fakes.py --n 6 --lang hi-IN --check

    # Only re-run the detector on clips you already generated
    py -3.11 src/make_tts_fakes.py --check-only

Output:
    test_samples/tts_gnani/*.wav (+ a few .mp3)      the fake clips
    test_samples/tts_gnani/labels.csv                 file, true_label=fake, source (model + voice), notes
    results/tts_gnani_check.csv                       verdict + model used for each clip (with --check)

API: POST https://api.vachana.ai/api/v1/tts/inference, header X-API-Key-ID, body {text, model, voice,
language, audio_config{container, sample_rate, bitrate}} -> raw audio bytes (docs.gnani.ai/api/TTS/tts-inference).
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

API_URL = "https://api.vachana.ai/api/v1/tts/inference"

# Every Gnani voice speaks all 10 languages (docs.gnani.ai/api/TTS/available-voices). Voices only work with their own model.
V25 = ["Ambuja", "Asmita", "Bhavna", "Brinda", "Chitra", "Devika", "Falak", "Jwala", "Kaveri", "Kirra", "Lavanya",
       "Lehara", "Mehuli", "Nalini", "Noopur", "Poorvi", "Reshma", "Saanvi", "Suhana", "Trisha", "Trupti", "Urmila",
       "Varuni", "Vedika", "Yashvi", "Yukti", "Zahira", "Deepak", "Dhruva", "Girish", "Hemraj", "Ishaan", "Jalaj",
       "Kavin", "Omkar", "Pranav", "Riyaan", "Roopesh", "Shlok", "Veera", "Vikrant", "Zayan"]
V30 = ["Anitasingh", "Chetana", "Kalpana", "Lakshmi", "Lakshmidevi", "Neelam", "Priyasharm", "Rajni", "Rekha", "Riyaa",
       "Shivani", "Shruthi", "Sneha", "Sohini", "Sunaina", "Swathi", "Tarika", "Vasudha", "Arko", "Avinash", "Devansh",
       "Harshad", "Mahendra", "Manjunath", "Nitin", "Prakash", "Rahulmehta", "Rajeev", "Rakesh", "Santosh", "Shubham",
       "Vikramdasu", "Vinod", "Yashraj"]
ALL_VOICES = [("timbre-v3.0", v) for v in V30] + [("timbre-v2.5", v) for v in V25]
# alternate models so any N clips cover both
_MIXED = [x for pair in zip([("timbre-v3.0", v) for v in V30], [("timbre-v2.5", v) for v in V25]) for x in pair] \
         + [("timbre-v2.5", v) for v in V25[len(V30):]]
VOICES = {"en-IN": _MIXED, "hi-IN": _MIXED}

# 5-12 s each. A mix of everyday speech and the kind of lines used in voice-scam calls.
SENTENCES = {
    "en-IN": [
        "Hi, it's me. I lost my phone, so I'm calling from a friend's number. Can you send me five thousand rupees right now?",
        "This is a call from your bank's fraud department. Please share the one time password you just received to block the transaction.",
        "Hey, I'm stuck at the airport and my card isn't working. Please transfer the money to this number, I'll explain later.",
        "Good morning everyone, today we will discuss the results of the second quarter and our plans for the coming year.",
        "Please don't tell mom about this yet. I'll sort it out myself, I just need a little help this week.",
        "Your electricity connection will be disconnected tonight because the last bill was not updated. Call this number immediately.",
        "I'm in a meeting right now, so just approve the payment to the new vendor and send me the confirmation.",
        "The weather in Mumbai has been unpredictable lately, with heavy rain in the evenings and bright sunshine in the mornings.",
        "Congratulations, you have won a cash prize in our lucky draw. To claim it, pay the processing fee before midnight.",
        "Hello sir, I am calling from the courier company. Your parcel is held at customs and needs a small payment to be released.",
        "Can you pick up the kids from school today? I'm going to be late, the traffic on the highway is terrible.",
        "We have detected unusual activity on your account. For your safety, please confirm your card number and expiry date.",
        "I really enjoyed the movie last night. The music was beautiful and the story kept me interested till the very end.",
        "Beta, it's your uncle. I'm in the hospital and need money for the medicine urgently. Please send it on this number.",
        "The project deadline has been moved to Friday, so please finish your part of the report by Thursday evening.",
        "This is the police. Your Aadhaar number has been linked to a crime, and you must stay on this call until we verify you.",
        "Let's meet at the coffee shop near the station at five o'clock. I'll bring the documents you asked for.",
        "Our customer care team will never ask for your PIN. If someone does, please hang up and report it immediately.",
        "Hi, I changed my bank account. Please send this month's rent to the new account details I'm sending you on message.",
        "Thank you for calling. All our representatives are busy right now. Please stay on the line and we will be with you shortly.",
        "My train is cancelled, so I will reach home late tonight. Please keep some dinner for me in the fridge.",
        "Sir, this is regarding your loan application. We need your PAN card details to complete the verification today.",
        "The new metro line will start next month and should cut the travel time to the airport by half.",
        "I forgot my wallet at the office. Can you pay the auto driver when I reach the gate? I'll return it tomorrow.",
        "Hello, I am calling from the telecom company. Your SIM card will be blocked in two hours unless you update your KYC.",
        "My grandmother makes the best mango pickle. Every summer the whole family gathers to help her prepare it.",
        "Please check the shared folder. I've uploaded the final version of the presentation for tomorrow's client meeting.",
        "Hi, this is your manager. I need you to buy some gift cards for a client urgently and send me the codes.",
        "The cricket match was postponed because of the rain, but the stadium was still full of excited fans.",
        "Your refund of two thousand rupees is pending. Click the link I'm sending and enter your UPI PIN to receive it.",
        "We should leave early on Saturday so that we can reach the hill station before it gets dark.",
        "Hi, it's me again. I can't talk right now, but please send the money to the same account as last time.",
        "The doctor said I need to rest for a week, so I won't be able to attend the wedding next Sunday.",
        "This is an automated message from the income tax department. You have an outstanding penalty that must be paid today.",
        "Could you water the plants while I'm away? The key is with the neighbour on the second floor.",
        "Bhaiya, I'm at the hostel and my fees are due today. Please transfer the amount, I'll call you in the evening.",
        "The library will remain closed on Monday for maintenance, but the reading room on the first floor will be open.",
        "I've booked the tickets for the concert. We have to be there by seven, so let's have an early dinner.",
        "Your account has been selected for a special credit card offer. Just confirm your date of birth and card details.",
        "Thanks for your help with the move last weekend. Let me know when you're free and I'll treat you to lunch.",
    ],
    "hi-IN": [
        "नमस्ते, मैं आपके बैंक से बोल रहा हूँ। कृपया आपको मिला हुआ ओटीपी बताइए ताकि हम लेनदेन रोक सकें।",
        "हेलो, मेरा फोन खो गया है, इसलिए दोस्त के नंबर से बात कर रहा हूँ। मुझे अभी पाँच हज़ार रुपये भेज दो।",
        "आज मौसम बहुत अच्छा है, शाम को हम पार्क में घूमने चलेंगे और फिर बाहर खाना खाएँगे।",
        "आपका बिजली कनेक्शन आज रात काट दिया जाएगा, तुरंत इस नंबर पर कॉल करें।",
        "बेटा, मैं अस्पताल में हूँ, दवाई के लिए पैसे चाहिए, इस नंबर पर जल्दी भेज दो।",
        "कल की मीटिंग दस बजे है, कृपया अपनी रिपोर्ट समय पर तैयार रखें।",
    ],
}


def synthesize(text, model, voice, language, container="wav", sample_rate=44100, bitrate="128k", api_key=None):
    """-> raw audio bytes. Retries on rate limits / temporary errors."""
    body = {"text": text, "model": model, "voice": voice, "language": language,
            "audio_config": {"container": container, "sample_rate": sample_rate}}
    if container == "mp3":
        body["audio_config"]["bitrate"] = bitrate
    else:
        body["audio_config"].update({"encoding": "linear_pcm", "num_channels": 1, "sample_width": 2})
    data = json.dumps(body).encode("utf-8")
    for attempt in range(5):
        req = urllib.request.Request(API_URL, data=data, method="POST", headers={
            "Content-Type": "application/json", "X-API-Key-ID": api_key, "Accept": "*/*",
            # Cloudflare in front of the API blocks Python's default "Python-urllib" agent (error 1010)
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AWAAZ-hackathon/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code in (429, 500, 503) and attempt < 4:
                wait = 3 * (attempt + 1)
                print(f"   {e.code} from Gnani, retrying in {wait} s… {msg}")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gnani API error {e.code}: {msg}") from None
        except urllib.error.URLError as e:
            if attempt < 4:
                time.sleep(3)
                continue
            raise RuntimeError(f"Couldn't reach Gnani API: {e}") from None


def duration_s(path):
    try:
        import soundfile as sf
        return round(sf.info(path).duration, 2)
    except Exception:
        import librosa
        return round(librosa.get_duration(path=path), 2)


def generate(n, lang, out_dir, api_key, mp3_every=4, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    sentences = SENTENCES[lang][:]
    rng.shuffle(sentences)
    voices = VOICES[lang]
    labels_path = os.path.join(out_dir, "labels.csv")
    new_file = not os.path.exists(labels_path)
    start = len([f for f in os.listdir(out_dir) if f.startswith("tts_")])
    rows = []
    fields = ["file", "true_label", "fake_start", "fake_end", "source", "notes"]
    if new_file:
        with open(labels_path, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fields).writeheader()
    for k in range(n):
        idx = start + k + 1
        model, voice = voices[(start + k) % len(voices)]
        text = sentences[((start + k) * 7) % len(sentences)]
        as_mp3 = mp3_every and (k % mp3_every == mp3_every - 1)
        ext = "mp3" if as_mp3 else "wav"
        name = f"tts_{lang[:2]}_{idx:02d}_{voice.lower()}.{ext}"
        path = os.path.join(out_dir, name)
        print(f"[{k + 1}/{n}] {model} / {voice} / {lang} -> {name}")
        try:
            audio = synthesize(text, model, voice, lang, container=ext, sample_rate=24000,
                               bitrate="64k", api_key=api_key)
        except RuntimeError as e:
            print("   skipped:", e)
            continue
        with open(path, "wb") as fh:
            fh.write(audio)
        dur = duration_s(path)
        fmt = "MP3 64 kbps 24 kHz" if as_mp3 else "WAV 24 kHz"
        rows.append({"file": name, "true_label": "fake", "fake_start": 0.0, "fake_end": dur,
                     "source": f"Generated by team with Gnani Vachana TTS ({model}, voice {voice}, {lang})",
                     "notes": f"{fmt}; model={model}; voice={voice}; text: {text[:80]}"})
        with open(labels_path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow(rows[-1])
        time.sleep(0.3)
    print(f"\nSaved {len(rows)} clips + labels to {out_dir}")


def check(out_dir, results_csv):
    """Run every clip in out_dir through the app's pipeline (same router/model choice as the website)."""
    from features import load_audio
    from router import load_models, analyse_routed
    models = load_models(os.path.join(ROOT, "models"))
    rows = list(csv.DictReader(open(os.path.join(out_dir, "labels.csv"), encoding="utf-8")))
    out, counts = [], {"SUSPICIOUS": 0, "INCONCLUSIVE": 0, "GENUINE": 0}
    print(f"\n{'file':36s} {'verdict':13s} {'model':5s} {'peak':>5s}  reason")
    for r in rows:
        p = os.path.join(out_dir, r["file"])
        if not os.path.exists(p):
            continue
        y = load_audio(p)
        kbps = os.path.getsize(p) * 8 / max(len(y) / 16000, 0.1) / 1000
        res = analyse_routed(y, models, os.path.splitext(p)[1].lower(), kbps)
        counts[res["verdict"]] += 1
        print(f"{r['file']:36s} {res['verdict']:13s} {res['model_version']:5s} "
              f"{(res['peak_probability'] or 0):5.2f}  {res['reason']}")
        out.append({"file": r["file"], "true_label": r["true_label"], "verdict": res["verdict"],
                    "model_used": res["model_version"], "peak_probability": res["peak_probability"],
                    "reason": res["reason"], "source": r["source"]})
    n = len(out)
    if n:
        print(f"\nFakes caught (SUSPICIOUS): {counts['SUSPICIOUS']}/{n}   "
              f"INCONCLUSIVE: {counts['INCONCLUSIVE']}/{n}   missed (GENUINE): {counts['GENUINE']}/{n}")
        os.makedirs(os.path.dirname(results_csv), exist_ok=True)
        with open(results_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"Saved {results_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of clips to generate")
    ap.add_argument("--lang", default="en-IN", choices=list(VOICES))
    ap.add_argument("--out", default=os.path.join(ROOT, "test_samples", "tts_gnani"))
    ap.add_argument("--mp3-every", type=int, default=4, help="every Nth clip saved as 64 kbps MP3 (0 = never)")
    ap.add_argument("--check", action="store_true", help="run the detector on the clips afterwards")
    ap.add_argument("--check-only", action="store_true", help="don't generate, only run the detector")
    a = ap.parse_args()
    results_csv = os.path.join(ROOT, "results", "tts_gnani_check.csv")
    if not a.check_only:
        key = os.environ.get("GNANI_API_KEY")
        if not key:
            sys.exit('Set your key first (PowerShell):  $env:GNANI_API_KEY = "your-key"')
        generate(a.n, a.lang, a.out, key, a.mp3_every)
    if a.check or a.check_only:
        check(a.out, results_csv)


if __name__ == "__main__":
    main()
