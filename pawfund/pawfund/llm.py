"""Campaign story generation via Groq. Key comes from the GROQ_API_KEY environment variable only."""
import os
from dotenv import load_dotenv

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = """You write honest, warm fundraising stories for animal rescues in Malaysia.
Rules:
- Use ONLY the facts provided. Never invent medical conditions, costs, or history.
- No guilt-tripping or manipulative language.
- Keep it under 150 words.
- If information is missing, leave it out rather than guessing.
Output format: first line 'Title: <title>', then a blank line, then the story."""

FEW_SHOT = [
    ("- name: Mochi\n- species: cat\n- age_months: 8\n- health_notes: Needs sterilisation and vaccinations\nFunding goal: RM400",
     "Title: Help Mochi Start Her Healthy Life\n\nMochi is an 8-month-old cat looking for a safe start. "
     "She still needs sterilisation and her vaccinations, and the rescue is raising RM400 to cover them. "
     "Every RM5 helps toward her care. Thank you for giving her a chance."),
]


def _fallback(pet, goal_rm):
    name = pet.get("name", "this pet")
    notes = (pet.get("health_notes") or "basic care").rstrip(".").lower()
    return (f"Title: Help {name} Get the Care They Need\n\n{name} is a {pet.get('species', 'pet')} "
            f"who needs {notes}. The rescue is raising RM{goal_rm:.0f} to cover it. "
            f"Every contribution, even RM5, makes a difference.")


def generate_story(pet: dict, goal_rm: float) -> dict:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return {"draft": _fallback(pet, goal_rm), "source": "template (no GROQ_API_KEY set)"}
    from groq import Groq
    client = Groq(api_key=key)
    facts = "\n".join(f"- {k}: {v}" for k, v in pet.items())
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in FEW_SHOT:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"{facts}\nFunding goal: RM{goal_rm}"})
    r = client.chat.completions.create(model=MODEL, temperature=0.6, max_tokens=350, messages=msgs)
    return {"draft": r.choices[0].message.content, "source": f"groq:{MODEL}"}
