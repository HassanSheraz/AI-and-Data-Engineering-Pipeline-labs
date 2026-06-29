import re

def clean_document_text(text: str) -> str:
    # Remove redundant whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip common footer patterns
    text = re.sub(r'Page \d+ of \d+', '', text)
    return text.strip()