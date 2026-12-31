# symptom chatbot: describe how you feel -> top 3 likely conditions
# LLM reply via Replicate if REPLICATE_API_TOKEN is set, plain reply if not
# usage: python train.py  (once, makes model.joblib)  then  python chatbot.py
import os

import joblib

LLM_MODEL = "meta/meta-llama-2-7b-instruct"
DISCLAIMER = "This is an ML demo, not medical advice. Please see a doctor."

# don't guess on these, send them to emergency care
URGENT = ["chest pain", "can't breathe", "cannot breathe", "trouble breathing", "unconscious",
          "fainted", "seizure", "suicid", "severe bleeding", "stroke"]


def top_k(model, text, k=3):
    probs = model.predict_proba([text])[0]
    idx = probs.argsort()[::-1][:k]
    return [(model.classes_[i], float(probs[i])) for i in idx]


def plain_reply(preds):
    lines = ["Based on what you described, the closest matches are:"]
    for name, p in preds:
        lines.append(f"  - {name} ({p:.0%})")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def llm_reply(text, preds):
    if not os.environ.get("REPLICATE_API_TOKEN"):
        return None
    try:
        import replicate
        prompt = (
            "You are a careful health information assistant. A text classifier read a patient's "
            "symptom description and gave the 3 closest conditions with probabilities. "
            "In 3-4 short sentences: mention the top matches in plain words, say this is not a diagnosis, "
            "and suggest seeing a doctor. Don't add conditions that are not in the list.\n\n"
            f"Symptoms: {text}\n"
            + "".join(f"- {n}: {p:.0%}\n" for n, p in preds)
        )
        out = replicate.run(LLM_MODEL, input={"prompt": prompt, "max_new_tokens": 200, "temperature": 0.3})
        return "".join(out).strip() + "\n" + DISCLAIMER
    except Exception as e:
        print("LLM call failed, using plain reply:", e)
        return None


def respond(model, text):
    if any(w in text.lower() for w in URGENT):
        return "That sounds serious. Please call 911 or go to the nearest emergency room now."
    preds = top_k(model, text)
    if preds[0][1] < 0.25:
        return ("I'm not confident about this one. Can you describe more symptoms "
                "(where it hurts, how long, fever, rash...)?\n" + DISCLAIMER)
    return llm_reply(text, preds) or plain_reply(preds)


if __name__ == "__main__":
    model = joblib.load("model.joblib")
    print("Hi! Describe your symptoms in a sentence or two. Type 'exit' to quit.")
    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            print("Take care!")
            break
        if text:
            print("Bot:", respond(model, text), "\n")
