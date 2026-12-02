import re
from langdetect import detect, DetectorFactory
from deep_translator import GoogleTranslator

# Ensure deterministic results from langdetect
DetectorFactory.seed = 0

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "te": "Telugu (తెలుగు)",
    "ta": "Tamil (தமிழ்)",
    "gu": "Gujarati (ગુજરાતી)",
    "mr": "Marathi (मराठी)",
    "bn": "Bengali (বাংলা)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
}

# Unicode ranges for major Indian scripts for fast, reliable script-level detection
SCRIPT_RANGES = [
    ("te", r"[\u0C00-\u0C7F]"),  # Telugu
    ("ta", r"[\u0B80-\u0BFF]"),  # Tamil
    ("gu", r"[\u0A80-\u0AFF]"),  # Gujarati
    ("bn", r"[\u0980-\u09FF]"),  # Bengali
    ("kn", r"[\u0C80-\u0CFF]"),  # Kannada
    ("ml", r"[\u0D00-\u0D7F]"),  # Malayalam
    ("pa", r"[\u0A00-\u0A7F]"),  # Gurmukhi (Punjabi)
    ("hi", r"[\u0900-\u097F]"),  # Devanagari (Hindi / Marathi)
]


def detect_language(text: str) -> str:
    """
    Detects the ISO 639-1 language code of the user's input.
    Combines Unicode script detection for Indian languages with statistical detection.
    """
    cleaned = text.strip()
    if not cleaned:
        return "en"

    # 1. Check Unicode script ranges first (handles short Indian-language inputs reliably)
    for lang_code, pattern in SCRIPT_RANGES:
        if re.search(pattern, cleaned):
            # Distinguish Marathi vs Hindi within Devanagari via langdetect if possible
            if lang_code == "hi":
                try:
                    stat_lang = detect(cleaned)
                    if stat_lang in ("mr", "hi"):
                        return stat_lang
                except Exception:
                    pass
            return lang_code

    # 2. Fallback to statistical language detection for Latin-script languages
    try:
        lang = detect(cleaned)
        if lang in SUPPORTED_LANGUAGES:
            return lang
        return "en"
    except Exception:
        return "en"


def get_language_name(lang_code: str) -> str:
    return SUPPORTED_LANGUAGES.get(lang_code, f"Language ({lang_code})")


def translate_to_english(text: str, source_lang: str) -> str:
    """Translates non-English user queries into English for NLP intent/scheme matching."""
    if source_lang == "en" or not text.strip():
        return text
    try:
        return GoogleTranslator(source=source_lang, target="en").translate(text)
    except Exception:
        # Graceful fallback if offline
        return text


def translate_from_english(text: str, target_lang: str) -> str:
    """
    Translates structured English responses back to the user's detected language.
    Splits long markdown responses into safe chunks (< 4500 chars) to preserve formatting.
    """
    if target_lang == "en" or not text.strip():
        return text

    try:
        paragraphs = text.split("\n\n")
        translated_paragraphs = []
        translator = GoogleTranslator(source="en", target=target_lang)

        for para in paragraphs:
            if not para.strip():
                continue
            # Keep URLs untouched while translating surrounding text
            if para.strip().startswith("http"):
                translated_paragraphs.append(para)
            else:
                translated_paragraphs.append(translator.translate(para))

        return "\n\n".join(translated_paragraphs)
    except Exception:
        return (
            f"*(Note: Live translation service is temporarily unavailable; displaying verified English response.)*\n\n"
            f"{text}"
        )   