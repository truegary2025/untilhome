# UntilHome — Foster a Shelter Pet From Afar, Until They're Home

<!-- DRAFT. Word count: see end of file. Placeholders: Live demo: https://untilhome.floweropen.cloud/, [VIDEO LINK], [NOTEBOOK LINK]. -->

## The problem

Some shelter pets are adopted in days. Others wait months — older, mixed-breed, shy, or
simply photographed badly. In PetFinder.my's historical listing data, about half of all pets
wait 31 days or more, or are never adopted at all. Rescuers caring for those animals need
steady money for food and care precisely while the wait is longest, yet donations tend to
flow to the cutest photos and the most shareable stories — the pets who would be adopted
quickly anyway. The animals who wait longest are the least likely to be funded.

## Our solution: virtual fostering

UntilHome turns a one-off donation into a fostering relationship. A sponsor commits
RM15/month to one specific pet that our model predicts will wait a long time. While the pet
waits, the sponsor receives its journey: photo updates, health notes, small milestones.
When the pet is finally adopted, the sponsor gets the best update of all — and the
sponsorship automatically rolls over to the next waiting pet. For rescuers, many small
monthly commitments add up to predictable cash flow instead of sporadic appeals. For
sponsors, RM15 buys a named animal, a story they are part of, and a reason to stay.

## How the AI does real work

**1. Wait-risk triage.** A lag-risk model scores every listing for the probability it waits
31+ days. Sponsorships are matched to high-risk pets first, so money goes where the wait
actually is. The model is an ensemble of four gradient-boosting implementations
(LightGBM, XGBoost, CatBoost, HistGradientBoosting; three seeds each) over listing features
— species, age, breed, health and care status, fee, state, photo count — blended with a
TF-IDF logistic-regression head over the rescuer's description text. Breed and state use
smoothed target encoding fitted inside each cross-validation fold, so no label information
leaks.

**2. Photo Coach.** Part of the wait is presentation: listings with more and better photos
are adopted faster. Photo Coach analyses a rescuer's photo on their own device — brightness,
sharpness, resolution — and gives concrete fixes before publishing, lifting the listing
instead of only ranking it.

**3. Shareable journey cards.** Each sponsorship generates a share card (and, in the full
version, a short vertical video) telling that pet's story, so sponsors recruit their
friends. Community spread is the growth engine; paid acquisition is not in the budget,
because there barely is one.

## Validation

On 14,993 labelled historical listings, 5-fold cross-validation (seed 42, out-of-fold
predictions) gives **AUC 0.723** and average precision **0.715** for the blended model,
versus 0.718 AUC for the tabular ensemble alone. The product metric is top-20% precision:
of the pets the model flags as highest wait-risk, **78.0%** actually wait 31+ days, against
a 49.7% base rate — a **1.57× lift** over flagging at random. Error analysis by species,
age group and photo count shows precision-when-flagged stays well above each slice's own
lag rate, and predicted risk is monotonically calibrated across deciles, so the percentage
shown to sponsors means something. The accompanying public notebook reproduces all of this
end to end. [NOTEBOOK LINK]

## Running cost: under $1 per 1,000 users

UntilHome is a static site. The wait-risk model is exported in compact form and runs in the
sponsor's browser; Photo Coach runs on the rescuer's device. There is no GPU server and no
per-request inference bill.

| Item | Cost / 1,000 monthly users |
|---|---|
| Hosting (static site, CDN free tier) | $0.00 |
| Wait-risk inference (browser) | $0.00 |
| Photo Coach (on-device) | $0.00 |
| Bandwidth & storage (~50 MB of pet photos) | ~$0.15 |
| Payments (fixed part; percentage fee only in production) | $0.00 |
| **Total** | **< $1.00** |

If just 20 of 1,000 monthly users sponsor at RM15, that is RM300/month (~$68) reaching
rescuers — about two orders of magnitude more than the running cost. Nearly every ringgit
goes to animals, not servers.

## Trust and anti-abuse

Fundraising lives or dies on trust, so we borrow one idea from blockchains — verifiability —
without the cryptocurrency. Every sponsorship, payout and photo update is written to a
public **Proof-of-Care ledger**: each record is SHA-256 hash-chained to the one before it,
so altering any amount breaks the chain in public, and anyone can re-verify the whole ledger
in their browser at zero cost to us. In production, a daily Merkle root would be anchored
to a public chain for a few cents, so not even we could rewrite history. Photo updates are
hashed too: the same photo submitted by two different rescuers is flagged instantly, which
blocks stolen-photo fundraising. The demo makes this tangible — a "tamper with a record"
button quietly changes an amount, and the verify button catches it.

## Feasibility and path to launch

The demo is live as a static site with sandbox payments (no real money moves) and historical
starter data scored by our model. Live demo: https://untilhome.floweropen.cloud/ [VIDEO LINK] Launching for real needs three
things, none of them research: a payment provider integration (percentage fee only, no fixed
cost), rescuer verification before payouts, and a listing feed from PetFinder.my or partner
shelters — we deliberately do not scrape the site. Because running costs stay under $1 per
1,000 users, the system is viable at shelter scale from day one and does not need venture
scale to survive.

## Limitations

The model does not yet see the pet's photo — likely the richest signal — so AUC 0.723 is a
floor we are actively working to raise with pretrained photo embeddings; we claim no numbers
for that until the run is done. Description text is a weak proxy for temperament, and
historical listings may not perfectly match today's shelter population, so scores should be
recalibrated on live data after launch. Finally, a risk score can prioritise funding, but
it cannot create adopters; UntilHome's bet is that steady money plus better listings plus
sponsors who share their pet's story shortens waits at the margin, measurably.

---

*Word count: 1004 words (limit 1,500). Data: PetFinder.my starter competitions only;
no scraping. Demo payments are sandbox simulations.*
