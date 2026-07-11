import os
import sys
import json
from pathlib import Path
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ[key.strip()] = val.strip().strip("\"'")

api_key = os.environ.get("FIREWORKS_API_KEY")
base_url = "https://api.fireworks.ai/inference/v1"
client = OpenAI(api_key=api_key, base_url=base_url)

STYLES = {
    "formal": (
        "formal, scholarly, analytical, academic, precise, objective, and professional terms or phrases. "
        "Focus on research, metrics, observation, documentation, statistics, and formal reporting."
    ),
    "sarcastic": (
        "sarcastic, witty, weary, cynical, dry, ironic, or unimpressed terms or phrases. "
        "Focus on mocking, sighs, ancient perspectives, boredom, underwhelmed reactions, and light ridicule."
    ),
    "humorous_tech": (
        "software engineering, computer science, programming, system administration, and internet technology terms. "
        "Focus on code, compilation, debugging, APIs, databases, servers, logic, threads, frameworks, and deployment."
    ),
    "humorous_non_tech": (
        "general humor, universal fun, playful, whimsical, lighthearted, and non-technical terms or phrases. "
        "Focus on puns, jokes, daily life, fantasy adventure, magic, treasure, dramatic exaggerations of ordinary events, and non-tech humor."
    )
}

RESOURCES_DIR = PROJECT_ROOT / "app" / "resources"
RESOURCES_DIR.mkdir(parents=True, exist_ok=True)

def generate_terms_for_style(style_key, description):
    out_path = RESOURCES_DIR / f"{style_key}.json"
    unique_terms = set()
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                unique_terms = set(existing)
                if len(unique_terms) >= 1000:
                    print(f"Style '{style_key}' already has {len(unique_terms)} terms. Skipping.\n")
                    return
        except Exception:
            pass

    print(f"Generating 1000 terms for style: {style_key}...")
    attempts = 0
    
    while len(unique_terms) < 1000 and attempts < 15:
        attempts += 1
        needed = 1000 - len(unique_terms)
        print(f"  Attempt {attempts}: currently have {len(unique_terms)}/1000 terms. Requesting batch...")
        
        system_prompt = (
            "You are a helpful assistant. Return ONLY a valid JSON object containing a single key 'terms' "
            "whose value is a list of distinct, lowercase words or short phrases (1-3 words max). "
            "Do not output any reasoning, chain-of-thought, markdown formatting, or introductory text."
        )
        
        batch_size = min(100, max(50, needed))
        user_prompt = (
            f"Generate a list of exactly {batch_size} distinct lowercase keywords or short phrases "
            f"that fit the following style definition:\n"
            f"Style: {style_key}\n"
            f"Description: {description}\n\n"
            f"Ensure all terms are strictly relevant, lowercase, and unique. "
            f"Avoid generic filler words. "
            f"Generate the full requested number of terms. Do not stop at just a few examples. "
            f"Do not repeat any of the following terms which have already been generated:\n"
            f"{list(unique_terms)[:300]}... (and others)\n\n"
            f"Return exactly a JSON object with this shape: {{\n  \"terms\": [\"term1\", \"term2\", \"term3\", \"...\"]\n}}"
        )
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/minimax-m3",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=4096,
                response_format={"type": "json_object"}
            )
            content = (response.choices[0].message.content or "").strip()
            
            # Simple cleanup of possible markdown wrappers
            if content.startswith("```"):
                lines = content.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines).strip()
                
            # Locate JSON object if not perfectly clean
            start = content.find("{")
            if start != -1:
                end = content.rfind("}")
                if end > start:
                    content = content[start : end + 1]
                    
            try:
                data = json.loads(content)
            except Exception as json_err:
                print(f"  JSON parsing failed. Raw content was: {repr(content)}")
                raise json_err
                
            batch = data.get("terms", [])
            if isinstance(batch, list):
                valid_count = 0
                for term in batch:
                    t = str(term).strip().lower()
                    if t and t not in unique_terms:
                        unique_terms.add(t)
                        valid_count += 1
                print(f"  Received {len(batch)} terms, added {valid_count} new unique terms. Total distinct: {len(unique_terms)}/1000")
            else:
                print("  API did not return a valid list under 'terms'. Retrying...")
        except Exception as e:
            print(f"  Error generating batch: {e}. Retrying...")
            
    term_list = sorted(list(unique_terms))[:1000]
    out_path = RESOURCES_DIR / f"{style_key}.json"
    out_path.write_text(json.dumps(term_list, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Successfully saved {len(term_list)} terms to {out_path.name}!\n")

def main():
    if not api_key:
        print("ERROR: FIREWORKS_API_KEY not found in env.")
        return 1
        
    for style_key, desc in STYLES.items():
        generate_terms_for_style(style_key, desc)
        
    print("All term lists successfully generated!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
