import asyncio, json, os, subprocess
import edge_tts
BASE = os.path.dirname(os.path.abspath(__file__))
NEW = {
 "v2_journey": "Month by month, you follow the journey. First photo, health check, milestones, until adoption day.",
 "v2_coach_score": "Photo Coach scores a rescuer's photo on their own device. Grumpy's photo scored forty out of a hundred.",
 "v2_coach_enhance": "One tap on Enhance fixes the exposure and framing, and the model re-scores it. Fifty-four.",
 "v2_coach_redline": "Enhancement only. The original photo's hash stays in the ledger.",
}
async def main():
    meta = json.load(open(os.path.join(BASE, "assets/vo/meta_full.json")))
    gen = {}
    for name, text in NEW.items():
        path = os.path.join(BASE, f"assets/vo/{name}.mp3")
        await edge_tts.Communicate(text, "en-US-AriaNeural").save(path)
        dur = float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",path]))
        gen[name] = {"text": text, "file": f"assets/vo/{name}.mp3", "dur": dur}
        print(name, round(dur,2))
    # insert journey after idx7 (rollover), replace idx13 coach, add enhance+redline after it
    out = meta[:8] + [gen["v2_journey"]] + meta[8:13] + [gen["v2_coach_score"], gen["v2_coach_enhance"], gen["v2_coach_redline"]] + meta[14:]
    print("sentences", len(out))
    json.dump(out, open(os.path.join(BASE, "assets/vo/meta_v2.json"), "w"), indent=1)
asyncio.run(main())
