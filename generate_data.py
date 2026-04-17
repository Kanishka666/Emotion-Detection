# ── generate_data.py ─────────────────────────────────────────────────────────
#
#  PURPOSE: Use Groq's free LLM API to generate synthetic training sentences
#           for each emotion, then save them as a CSV.
# ─────────────────────────────────────────────────────────────────────────────

import requests
import csv
import time
import os


# ── CONFIG ────────────────────────────────────────────────────────────────────

from dotenv import load_dotenv
import os

load_dotenv()   # reads the .env file and loads variables into the environment

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Free model on Groq — very fast, very good
MODEL = "llama-3.1-8b-instant"

# How many sentences to generate per emotion
SENTENCES_PER_EMOTION = 50

# The 6 emotions your model was trained on
EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "neutral"]

# Output file
OUTPUT_FILE = "groq_generated_data.csv"

# ── Groq API caller ───────────────────────────────────────────────────────────

def call_groq(prompt: str) -> str:
    """
    Sends a prompt to Groq and returns the response text.
    This is basically a fetch/axios POST call — same idea as in JS.
    """
    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.9,    # higher = more varied/creative sentences
        "max_tokens": 2048
    }

    response = requests.post(url, headers=headers, json=body)

    if response.status_code != 200:
        print(f" Groq API error {response.status_code}: {response.text}")
        return ""

    return response.json()["choices"][0]["message"]["content"]


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(emotion: str, n: int) -> str:
    """
    Builds a prompt that asks Groq to generate n realistic, tricky sentences
    for a given emotion — including indirect and slang expressions that
    simple bag-of-words models tend to get wrong.
    """

    # Tricky, realistic examples — NOT obvious "I feel so X" sentences
    examples = {
        "joy": [
            "Just got the call — I got the job!",
            "My dog waited at the door all day for me.",
            "Woke up and everything just felt right today.",
            "She said yes and I still can't stop smiling.",
            "Finally finished it after months of hard work.",
        ],
        "sadness": [
            "I was sick today and had to miss everything.",
            "Nobody remembered my birthday this year.",
            "I fell from the stairs today and just lay there.",
            "Came home to an empty house again.",
            "Deleted all our old photos today.",
        ],
        "anger": [
            "They gave my promotion to someone with less experience.",
            "He lied to my face and acted like nothing happened.",
            "I've told them three times and they still don't listen.",
            "The whole system is designed to waste your time.",
            "She took credit for work she never did.",
        ],
        "fear": [
            "I have a biopsy scheduled for next week.",
            "The results come out tomorrow and I can't sleep.",
            "Every sound in the house is making me jump.",
            "I don't know what's going to happen to us.",
            "Walking to my car alone at midnight again.",
        ],
        "surprise": [
            "They threw me a party and I had no clue.",
            "My ex texted me out of nowhere after two years.",
            "The ending of that show came out of nowhere.",
            "I opened the door and everyone was there.",
            "Turns out she knew the whole time and said nothing.",
        ],
        "neutral": [
            "I have a meeting at three this afternoon.",
            "The package should arrive sometime next week.",
            "I usually take the bus on Tuesdays.",
            "The report needs to be filed by Friday.",
            "I had rice and vegetables for lunch.",
        ],
    }

    ex_text = "\n".join(f"- {e}" for e in examples[emotion])

    return f"""Generate exactly {n} natural, realistic sentences where someone is expressing {emotion.upper()}.

IMPORTANT RULES:
- One sentence per line
- No numbering, no bullet points, no labels, no extra explanation
- Do NOT use obvious phrases like "I feel so {emotion}" or "I am very {emotion}"
- Write like a real person texting or posting on social media
- Include indirect expressions, everyday situations, and slang
- The emotion should be IMPLIED by the situation, not stated directly
- Keep each sentence between 5 and 20 words
- Vary sentence structure widely


Examples of GOOD {emotion} sentences (indirect and realistic):
{ex_text}

Now generate {n} more sentences for {emotion} in this style. Only output the sentences, nothing else."""


# ── Parser ────────────────────────────────────────────────────────────────────

def parse_sentences(raw_text: str) -> list:
    """
    Groq returns a block of text. We split by newline and clean each line.
    Filters out empty lines, numbering artifacts, and very short strings.
    """
    lines = raw_text.strip().split("\n")
    sentences = []

    for line in lines:
        # Strip whitespace and common artifacts like "1." "- " "* "
        line = line.strip()
        line = line.lstrip("0123456789.-*) ")
        line = line.strip('"').strip("'")

        if len(line) > 10:   # ignore very short/empty leftovers
            sentences.append(line)

    return sentences


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if GROQ_API_KEY == "your_groq_api_key_here":
        print("Please paste your Groq API key into GROQ_API_KEY before running.")
        return

    all_rows = []   # will hold (Text, Emotion) pairs

    print(f"\n Generating {SENTENCES_PER_EMOTION} sentences × {len(EMOTIONS)} emotions")
    print(f"   Model : {MODEL}")
    print(f"   Output: {OUTPUT_FILE}\n")

    for emotion in EMOTIONS:
        print(f"  Generating '{emotion}' sentences...", end="", flush=True)

        prompt   = build_prompt(emotion, SENTENCES_PER_EMOTION)
        raw      = call_groq(prompt)
        sentences = parse_sentences(raw)

        for sentence in sentences:
            all_rows.append({"Text": sentence, "Emotion": emotion})

        print(f" got {len(sentences)} sentences")

        # Be polite to the API — wait 25 seconds between calls
        time.sleep(25)

    # ── Save to CSV ───────────────────────────────────────────────────────────
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Text", "Emotion"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDone! {len(all_rows)} sentences saved to '{OUTPUT_FILE}'")
    print(f"   Next step: use this file in your notebook to retrain the model.\n")


if __name__ == "__main__":
    main()
