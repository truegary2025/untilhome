import asyncio, json, os, subprocess
import edge_tts
BASE = os.path.dirname(os.path.abspath(__file__))
NEW = [
 "Our model predicts which pets will wait longest.",
 "Four gradient-boosting models, blended with text and photo models, score every listing. Even the photo alone carries signal.",
 "Of the pets it flags as highest risk, seventy-eight point seven percent really do wait a month or more,",
 "against a forty-nine point seven percent base rate. Money goes where the wait actually is.",
 "Part of the wait is presentation.",
 "Photo Coach checks a rescuer's photo on their own device, and gives concrete fixes before publishing.",
 "And every sponsorship creates a shareable journey card, so sponsors bring their friends in.",
 "Every ringgit is verifiable.",
 "Each sponsorship record is hash-chained to the one before it.",
 "Verify the whole chain in your browser. Green means intact.",
 "And if anyone quietly edits a record, verification fails on the spot.",
 "No cryptocurrency, no tokens. Just proof.",
 "It runs as a static site with on-device A I,",
 "under one dollar per thousand users, so rescuers keep the money.",
 "You can't adopt them all. But you can stay, until they're home.",
]
async def main():
    meta = json.load(open(os.path.join(BASE,"assets/vo/meta.json")))
    meta = meta[:8]
    for i, text in enumerate(NEW):
        idx = 8+i
        path = os.path.join(BASE, f"assets/vo/s{idx}.mp3")
        await edge_tts.Communicate(text, "en-US-AriaNeural").save(path)
        dur = float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",path]))
        meta.append({"text": text, "file": f"assets/vo/s{idx}.mp3", "dur": dur})
        print(idx, round(dur,2), text[:50])
    json.dump(meta, open(os.path.join(BASE,"assets/vo/meta_full.json"),"w"), indent=1)
asyncio.run(main())
