"""Read-only diagnostics for existing byte BPE; no training or vocabulary changes."""
from .native_tokenizer import Tokenizer
from .native_dataset import USER

PROBES = {
    "ru": ["Механика и термодинамика.", "Решение уравнения: x = 5."],
    "en": ["Mechanics and thermodynamics.", "Solve the equation: x = 5."],
    "math": ["∫₀¹ x² dx = 1/3", "ΔU = Q − W; α ≤ β"],
    "code": ["def f(x):\n    return x ** 2\n", "let x = vec![1, 2, 3];"],
    "unicode": ["ё Ё е\u0308", "🧪\t\r\n"],
}

def audit_tokenizer(tokenizer):
    if len(tokenizer.vocab) > USER:
        raise ValueError("Vocabulary overlaps reserved IDs")
    report = {}
    for domain, texts in PROBES.items():
        total = size = 0
        for text in texts:
            ids = tokenizer.encode(text)
            if not ids or any(type(i) is not int or not 0 <= i < len(tokenizer.vocab) for i in ids):
                raise ValueError("Invalid token IDs")
            if tokenizer.decode(ids) != text:
                raise ValueError("Round-trip failure: " + domain)
            total += len(ids)
            size += len(text.encode("utf-8"))
        report[domain] = {"examples": len(texts), "tokens": total, "bytes": size,
                          "bytes_per_token": size / total}
    return report

def audit_serialized(raw):
    return audit_tokenizer(Tokenizer.loads(raw))
