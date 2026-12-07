import re

_PROMPT_PHRASE_RE = re.compile(r"\[([^\[\]]+)\]")


def extract_prompt_phrase_annotations(prompt):
    phrases = []
    seen = set()
    for match in _PROMPT_PHRASE_RE.finditer(prompt):
        phrase = match.group(1).strip()
        phrase_key = phrase.lower()
        if phrase and phrase_key not in seen:
            phrases.append(phrase)
            seen.add(phrase_key)

    clean_prompt = _PROMPT_PHRASE_RE.sub(lambda match: match.group(1).strip(), prompt)
    clean_prompt = re.sub(r"\s+([,.;:!?])", r"\1", clean_prompt)
    clean_prompt = re.sub(r"\s{2,}", " ", clean_prompt).strip()
    return clean_prompt, phrases
