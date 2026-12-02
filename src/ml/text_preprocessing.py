"""Text cleaning used INSIDE the model pipeline (TfidfVectorizer(preprocessor=...)).

Because it is part of the pickled pipeline, training, evaluation and the live
API all clean text in exactly the same way (no train/serve skew).
Must stay a module-level function so the pipeline can be unpickled.
"""
import re

_MAX_CHARS = 50_000
_HTML_TAG = re.compile(r"<[^>]{1,200}>")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+\b")
_LONG_NUMBER = re.compile(r"\d{5,}")      # phone numbers, short codes, prizes
_NUMBER = re.compile(r"\d+")
_CURRENCY = re.compile(r"[£$€₹]")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text[:_MAX_CHARS].lower()
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    text = _LONG_NUMBER.sub(" longnumtoken ", text)
    text = _NUMBER.sub(" numtoken ", text)
    text = _CURRENCY.sub(" currencytoken ", text)
    return _SPACES.sub(" ", text).strip()
