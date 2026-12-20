# PawFund — AI fundraising copilot for PetFinder.my

Components (all in this repo):

| Part | File | What it does |
|---|---|---|
| Donor simulator (SYNTHETIC) | `pawfund/simulator.py` | Generates donors with hidden generosity; price-sensitive donation behaviour |
| Contextual bandits | `pawfund/bandit.py` | LinUCB + Linear Thompson Sampling choose the ask amount (RM5/10/20/50); IPS / SNIPS / Doubly-Robust off-policy evaluation |
| Offline experiment | `run_experiment.py` | Regret vs fixed policies, OPE vs ground truth -> `outputs/` |
| Pet profile / urgency model | `pawfund/profile_model.py` | Gradient boosting on the Kaggle PetFinder Adoption data (QWK vs baseline) |
| Story generator | `pawfund/llm.py` | Groq LLM with guardrails; template fallback without a key |
| API | `app/main.py` | `/generate_story`, `/ask` (logs propensity), `/feedback` (online bandit update) |
| Data download | `scripts/download_data.py` | Kaggle competitions + crowdfunding data |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # put a NEW Groq key in .env (never commit it)

python run_experiment.py                 # simulator + bandit results (no data/network needed)
python scripts/download_data.py          # needs ~/.kaggle/kaggle.json + accepted competition rules
python -m pawfund.profile_model          # trains on data/raw/train.csv
uvicorn app.main:app --reload            # WEBSITE at http://127.0.0.1:8000  (API docs: /docs)
```

## The website (app/static/index.html)
* **Campaigns**: browse pets, click Donate -> the bandit suggests an ask amount (mock payment).
* **Start a campaign**: enter facts -> Groq writes a draft -> edit -> publish.
* **Dashboard**: asks shown, conversion and revenue per amount; the bandit learns as you use it.
* Photo quality is a placeholder heuristic; plug your trained CLIP/Pawpularity model into `_photo_score` in `app/main.py`.

## Results (synthetic donors, 20,000 sessions, seed 0)

| Policy | % of oracle revenue |
|---|---|
| Fixed RM5 / 10 / 20 | 26.7 / 36.9 / 52.4 |
| Fixed RM50 (best fixed) | 92.3 |
| LinUCB | 99.0 |
| LinTS | 98.2 |

Bandits beat the best fixed ask by ~6 points and cut regret ~4-7x. Off-policy estimates of the learned policy
(IPS 11.67, SNIPS 11.46, DR 11.30) bracket the simulator's true value (11.13).
**These are simulator numbers, not real donor behaviour.** The simulator encodes my assumptions
(urgency, photo quality, species match raise giving; mobile donors are more price-sensitive). Real gains
need an A/B test on real traffic. The profile-model metrics must be produced from the real Kaggle data.

## Notes
* Always log `propensity` for every decision (the API does); otherwise off-policy evaluation is impossible.
* Stories are drafts (`needs_human_review: true`); a rescuer must approve them.
* Fairness: Thompson sampling keeps exploring, so less "photogenic" pets still get exposure.
* Privacy: no card data stored; payments should go through Billplz/Stripe/FPX. Follow Malaysia's PDPA.
