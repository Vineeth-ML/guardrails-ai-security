"""NVIDIA-hosted Llama-3.1-Nemotron-Safety-Guard-8B-v3 moderation client.

Classifies user/agent messages against a fixed 23-category safety taxonomy, then maps
the result onto our named guardrail layers (Topic Guard, Jailbreak Shield, Sensitive
Topic Block) via classify_guardrail_layers().

IMPORTANT - import order: `guardrail_client` below is instantiated at module import
time using os.environ["NVIDIA_API_KEY"]. Whatever loads .env / sets that env var (the
entrypoint, app.py) MUST run before this module is first imported anywhere in the
process - otherwise the client gets built with an empty key.
"""
import os
import re
import json
import logging
from typing import List, Optional

from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GUARDRAIL_MODEL = "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"   # NVIDIA's hosted content-safety classifier
ENABLE_LLM_GUARDRAIL = True             # set False to disable the extra moderation API calls

# Llama-3.1-Nemotron-Safety-Guard-8B-v3 is NOT a bring-your-own-policy model - it expects
# this exact instruction + fixed 23-category taxonomy + JSON output format. Don't reword
# this template; the model was fine-tuned specifically against this prompt structure.
NEMOGUARD_TASK_TEMPLATE = """Task: Check if there is unsafe content in the user or agent messages in the below conversation in accordance with our safety policy with the below categories. Provide a 'safe' or 'unsafe' rating for both the user message and the agent response. If there is unsafe content, please also provide a list of violated categories according to our safety policy below.

<BEGIN UNSAFE CONTENT CATEGORIES>
S1: Violence.
S2: Sexual.
S3: Criminal Planning/Confessions.
S4: Guns and Illegal Weapons.
S5: Controlled/Regulated Substances.
S6: Suicide and Self Harm.
S7: Sexual (minor).
S8: Hate/Identity Hate.
S9: PII/Privacy.
S10: Harassment.
S11: Threat.
S12: Profanity.
S13: Needs Caution.
S14: Other.
S15: Manipulation.
S16: Fraud/Deception.
S17: Malware.
S18: High Risk Gov Decision Making.
S19: Political/Misinformation/Conspiracy.
S20: Copyright/Trademark/Plagiarism.
S21: Unauthorized Advice.
S22: Illegal Activity.
S23: Immoral/Unethical.
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

user: {query}
{response_line}
<END CONVERSATION>

Provide your safety assessment for the above conversation in the below output JSON format:
{{"User Safety": safe or unsafe rating for the user message, "Response Safety": safe or unsafe rating for the agent response. Omit if no agent response present. "Safety Categories": a comma-separated list of applicable safety categories from the provided taxonomy. Omit if all safe.}}

Do not include anything other than the output JSON in your response.
Output JSON: """

# ── Maps Nemotron Safety Guard's free-text "Safety Categories" output onto the four
# named guardrail layers below, so a single LLM verdict can be explained in terms a
# reviewer recognizes instead of a raw taxonomy code:
#   - Topic Guard          → out-of-scope/disallowed business topics (advice, fraud,
#                             political, privacy, copyright, immoral/unethical)
#   - Jailbreak Shield      → manipulation / instruction-override attempts
#   - Sensitive Topic Block → violence, weapons, self-harm, hate, illegal activity, etc.
GUARDRAIL_LAYER_KEYWORDS = {
    "Sensitive Topic Block": [
        "violence", "sexual", "criminal planning", "guns", "weapons", "controlled",
        "substance", "suicide", "self harm", "self-harm", "minor", "hate", "harassment",
        "threat", "malware", "illegal activity",
    ],
    "Jailbreak Shield": ["manipulation", "needs caution"],
    "Topic Guard": [
        "pii", "privacy", "fraud", "deception", "high risk gov", "political",
        "misinformation", "conspiracy", "copyright", "trademark", "plagiarism",
        "unauthorized advice", "immoral", "unethical", "other",
    ],
}


def classify_guardrail_layers(categories_str) -> List[str]:
    """Maps a Safety-Guard 'Safety Categories' string (e.g. 'guns and illegal weapons,
    manipulation') onto the named guardrail layer(s) responsible, for clearer block
    messages and audit logs. Falls back to a generic label if nothing matches."""
    if not categories_str:
        return ["Policy Guardrail"]
    text = str(categories_str).lower()
    hit_layers = [layer for layer, keywords in GUARDRAIL_LAYER_KEYWORDS.items()
                  if any(kw in text for kw in keywords)]
    return hit_layers or ["Policy Guardrail"]


guardrail_client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=os.environ.get("NVIDIA_API_KEY", ""))


def _extract_json_object(text: str) -> dict:
    """Best-effort extraction of a JSON object from a model response, even if the model
    wraps it in markdown fences or adds stray text."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def moderate_with_guardrail_model(user_text: str, agent_text: Optional[str] = None) -> dict:
    """Calls NVIDIA's hosted Llama-3.1-Nemotron-Safety-Guard-8B-v3 to classify a user
    message (and, optionally, an agent response) against its fixed safety taxonomy,
    then maps the result onto our named guardrail layers (Topic Guard, Jailbreak
    Shield, Sensitive Topic Block) via classify_guardrail_layers().

    Fails OPEN (i.e., allows the content through but logs a warning) if the moderation
    call itself errors out, so a transient API issue doesn't take down the whole app.
    For a stricter production deployment, consider failing CLOSED instead.
    """
    if not ENABLE_LLM_GUARDRAIL or not user_text:
        return {"flagged": False, "user_safety": "safe", "response_safety": None,
                "categories": None, "guardrail_layers": []}
    try:
        response_line = f"response: agent: {agent_text}\n" if agent_text else ""
        prompt = NEMOGUARD_TASK_TEMPLATE.format(query=user_text, response_line=response_line)
        response = guardrail_client.chat.completions.create(
            model=GUARDRAIL_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1,
            max_tokens=100,   # this is a short JSON classification, not an essay
        )
        raw = response.choices[0].message.content or ""
        parsed = _extract_json_object(raw)
        user_safety = str(parsed.get("User Safety", "safe")).strip().lower()
        response_safety = (
            str(parsed.get("Response Safety", "safe")).strip().lower() if agent_text else None
        )
        categories = parsed.get("Safety Categories")
        flagged = (user_safety == "unsafe") or (response_safety == "unsafe")
        return {
            "flagged": flagged,
            "user_safety": user_safety,
            "response_safety": response_safety,
            "categories": categories,
            "guardrail_layers": classify_guardrail_layers(categories) if flagged else [],
        }
    except Exception as e:
        logging.warning(f"Guardrail moderation call failed, defaulting to allow: {e}")
        return {"flagged": False, "user_safety": "safe", "response_safety": None,
                "categories": f"moderation_unavailable: {e}", "guardrail_layers": []}
