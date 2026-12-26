# UntilHome

**Foster a shelter pet from afar — until they're home.**

Live demo: https://untilhome.floweropen.cloud/

Built for the Kaggle [PetFinder.my — AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

## The problem

Half of shelter pets wait 31+ days for adoption — often the older, mixed-breed, shy, or badly photographed ones. They are also the hardest to fundraise for, because donors are drawn to cute puppies. Money flows to the pets who need it least; the longest-waiting pets sit in cages. It is an allocation problem, not a funding shortage.

## The idea

1. **AI triage first.** A lag-risk model predicts which pets will wait longest and puts them at the front of the queue, instead of letting cuteness decide exposure.
2. **Virtual fostering, not one-off donation.** RM15/month sponsors one specific pet. You receive its journey — photos, health checks, milestones — until the day it is adopted, when your sponsorship automatically rolls over to the next longest-waiting pet. No new signup, no gap month.
3. **A ledger anyone can verify.** Every sponsorship is written to a SHA-256 hash-chained ledger (no crypto, no tokens). Anyone can verify the chain in the browser; change one amount and it breaks in public.
4. **Photo Coach.** An in-browser image model scores a pet photo's predicted appeal, suggests fixes, and can auto-enhance it (centre crop, exposure, contrast — no background swap, no retouching; the original photo's hash stays in the ledger).

Payments in the demo are simulated (sandbox) and labelled as such. Demo pet profiles come from the historical starter dataset, not live listings.

## Results

| Component | Metric |
|---|---|
| Lag-risk model (4 GBMs + TF-IDF text head + photo-embedding head, 0.2 blend) | 5-fold **AUC 0.729**; top-20% riskiest pets are **78.7%** slow adoptions vs 49.7% base rate (1.58×) |
| Photo Coach (MobileNetV2 embeddings + PCA128 + Ridge, runs in browser) | 5-fold **RMSE 18.94** (predict-the-mean: 20.59; photo-tag rules: 20.71) |
| Auto-enhance (centre crop + dark-image gamma + contrast, tuned against the model) | **+2.67 points** average predicted appeal over 240 held-out photos, 70% improved |

Negative results are kept in the repo: feeding photo PCA features directly into the GBM hurt AUC (0.719, `notebook/train_v3.py`), and white balance / saturation / sharpening all *lowered* Photo Coach scores, so they were cut from Enhance.

Rigor checks (`notebook/rigor_checks.py`, results in `notebook/rigor_results.json`): under GroupKFold by rescuer — no rescuer in both train and test — the tabular+text model reaches AUC 0.685 with top-20% precision 74.7% vs the 49.7% base rate (1.50×), so the triage value is not an artefact of rescuer leakage; predicted risk is monotonically calibrated across deciles (ECE 0.018), and precision-when-flagged beats each slice's own base rate for every species, age group and photo-count slice checked.

Multi-photo embeddings were evaluated and **not adopted** (`notebook/multiphoto_eval.py`, results in `notebook/multiphoto_eval.json`): averaging the first ≤3 photo embeddings per pet improved the photo head alone (AUC 0.6515 → 0.6599), but the blended lag-risk AUC at the same 0.2 weight only moved 0.7293 → 0.7303 (**+0.001**), below the pre-registered +0.003 stop-loss threshold. The extra extraction/storage cost was not justified, so the shipped model keeps the single-first-photo head.

The demo also includes a **Community** section — a 7-day fostering challenge with local check-ins and badges, plus a Share Studio that exports 9:16 share cards (PNG, or a 3-second WebM where MediaRecorder is supported) — and a **Bahasa Melayu (BM)** toggle for the core sections, alongside the English default.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI[Static site<br/>site/index.html]
        PC[Photo Coach<br/>onnxruntime-web + MobileNetV2]
    end
    subgraph Server["Single small VPS"]
        NG[nginx<br/>static + reverse proxy]
        API[Zero-dependency Python API<br/>backend/app.py]
        DB[(SQLite<br/>hash-chained ledger)]
    end
    UI --> NG
    PC -.->|model file, cached| NG
    NG -->|/api/*| API
    API --> DB
```

- Frontend is one static HTML file; Photo Coach inference happens entirely in the browser (zero server compute).
- Backend is a single stdlib-only Python file + SQLite — no framework, no pip installs.
- The 14 MB MobileNetV2 ONNX model and demo pet photos are binary assets served by the live demo (`/model/mobilenetv2-embed.onnx`); they are not committed here. Regenerate the model with `notebook/photo_coach/extract_embed.py` + `export_head2.py`, or download it from the demo into `site/model/`. The Writeup cover image is likewise a binary asset kept out of this repo; it is visible on the Kaggle Writeup page.

## Run locally

```bash
# backend API (stdlib only)
cd backend && PORT=18810 python3 app.py

# frontend (any static server; point /api at the backend or use the
# built-in localStorage fallback when the API is unreachable)
cd ../site && python3 -m http.server 8000
```

Model training: see `notebook/untilhome_reproducible.ipynb` (end-to-end, Kaggle-ready) and the `train_*.py` / `photo_coach/` scripts. Training data is the Kaggle starter data — download it from the competition page; it is not redistributed here.

## Running cost

The live demo runs on one small VPS at about **US$14/year (~US$1.17/month)** total, including HTTPS. Photo Coach costs nothing per use (browser inference). See `docs/cost-server.md` for the breakdown and per-1,000-users estimate.

## Layout

- `site/` — frontend (`index.html`, `pets.json`, Photo Coach head weights)
- `backend/` — API + deployment templates (nginx, systemd)
- `notebook/` — lag-risk model training, reproducible notebook, Photo Coach training/eval
- `docs/` — writeup draft, cost analysis
- `video/` — demo-video render scripts

## License

MIT — see [LICENSE](LICENSE).
