from candidates import extract_candidates
from encoder import Tokenized, _text_pair
from semantic_features import _clause, _present

REWRITE_SUFFIX_BUDGET = 48
PRIMARY_RADIUS = 200
FALLBACK_RADIUS = 60
PREFIX = " | Покупатель; признаки: "
NO_CUES = "нет признаков"
CUE_LABELS = (
    ("budget", "бюджет"),
    ("bid", "предложение"),
    ("accept", "согласие"),
    ("reference", "чужая цена"),
    ("historical", "прошлая цена"),
    ("comparison", "сравнение"),
    ("refusal", "отказ"),
    ("question", "вопрос"),
    ("fee", "сбор"),
    ("sell_client", "клиент продаёт"),
    ("buy_service", "заказ услуги"),
)
LABELS = dict(CUE_LABELS)


class RewriteTokenized(Tokenized):
    def __init__(self, rows, tokenizer, max_length=256, suffix_budget=REWRITE_SUFFIX_BUDGET):
        if suffix_budget < 0:
            raise ValueError("suffix_budget must be non-negative")
        rows = list(rows)
        self.suffix_budget = int(suffix_budget)
        self._audit = {}
        self._open_id = tokenizer.convert_tokens_to_ids("[PRICE]")
        self._close_id = tokenizer.convert_tokens_to_ids("[/PRICE]")
        self._candidate_ids = {}
        for row in rows:
            for index, candidate in enumerate(extract_candidates(row["messages"])):
                self._candidate_ids[self._key(row, candidate)] = f"c{index}"
        super().__init__(rows, tokenizer, max_length)
        self.rewrite_metadata = [
            self._audit[self._key(row, candidate)]
            for index, row in enumerate(self.rows)
            for start, end in [self.row_ranges[index]]
            for candidate in self.candidates[start:end]
        ]
        self.rewrite_summary = self._summarize()

    @staticmethod
    def _key(row, candidate):
        return id(row), candidate.message, candidate.start, candidate.end

    def _count(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _facts(self, row, candidate):
        messages = row.get("messages")
        if not isinstance(messages, list) or not 0 <= candidate.message < len(messages):
            raise ValueError("Invalid candidate message")
        message = messages[candidate.message]
        if message.get("side") is not False or not isinstance(message.get("text"), str):
            raise ValueError("Candidate must belong to a buyer message")
        text = message["text"]
        if not 0 <= candidate.start <= candidate.end <= len(text):
            raise ValueError("Invalid candidate span")
        if text[candidate.start:candidate.end] != candidate.text:
            raise ValueError("Candidate is not the original source slice")
        return _present(_clause(text, candidate.start, candidate.end))

    def _suffix(self, present):
        if not present:
            text = PREFIX + NO_CUES
            if self._count(text) <= self.suffix_budget:
                return {"text": text, "visible": [], "omitted": []}
            return {"text": "", "visible": [], "omitted": []}
        labels = []
        visible = []
        omitted = []
        for name, label in CUE_LABELS:
            if name not in present:
                continue
            trial = labels + [label]
            text = PREFIX + ", ".join(trial)
            if self._count(text) <= self.suffix_budget:
                labels.append(label)
                visible.append(name)
            else:
                omitted.append(name)
        if labels:
            return {"text": PREFIX + ", ".join(labels), "visible": visible, "omitted": omitted}
        return {"text": "", "visible": [],
                "omitted": [name for name, _ in CUE_LABELS if name in present]}

    def _metadata(self, row, candidate, present, suffix, encoded, radius, neighbors, fallback):
        key = self._key(row, candidate)
        cues = [name for name, _ in CUE_LABELS if name in present]
        if fallback in ("legacy_after_markers", "legacy_suffix_exceeds"):
            suffix = {"text": "", "visible": [], "omitted": cues}
        return {
            "candidate_id": self._candidate_ids.get(key),
            "role": "buyer",
            "message": candidate.message,
            "start": candidate.start,
            "end": candidate.end,
            "source": candidate.text,
            "cues": cues,
            "visible_cues": suffix["visible"],
            "omitted_cues": suffix["omitted"],
            "visible_labels": [LABELS[name] for name in suffix["visible"]],
            "omitted_labels": [LABELS[name] for name in suffix["omitted"]],
            "suffix": suffix["text"],
            "suffix_tokens": self._count(suffix["text"]),
            "suffix_budget": self.suffix_budget,
            "radius": radius,
            "neighbors": bool(neighbors),
            "used_tokens": len(encoded["input_ids"]),
            "fallback": fallback,
        }

    def _encode(self, row, candidate, radius, neighbors):
        query, context = _text_pair(row, candidate, radius, neighbors)
        present = self._facts(row, candidate)
        suffix = self._suffix(present)
        specials = self.tokenizer.num_special_tokens_to_add(pair=True)
        allowed = self.max_length - specials
        if self._count(query) > allowed or self._count(query + suffix["text"]) > allowed:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._audit[self._key(row, candidate)] = self._metadata(
                row, candidate, present, suffix, encoded, radius, neighbors,
                "legacy_suffix_exceeds")
            return encoded
        encoded = self.tokenizer(
            query + suffix["text"], context, truncation="only_second", padding=False,
            max_length=self.max_length, return_attention_mask=True,
        )
        encoded = {key: list(value) for key, value in encoded.items()}
        fallback = None
        if radius == FALLBACK_RADIUS and not neighbors:
            fallback = "radius_fallback"
        if not self._has_markers(encoded["input_ids"], self._open_id, self._close_id):
            if radius == FALLBACK_RADIUS and not neighbors:
                encoded = super()._encode(row, candidate, radius, neighbors)
                fallback = "legacy_after_markers"
            else:
                fallback = "marker_lost_before_fallback"
        self._audit[self._key(row, candidate)] = self._metadata(
            row, candidate, present, suffix, encoded, radius, neighbors, fallback)
        return encoded

    def _summarize(self):
        summary = {
            "candidates": len(self.rewrite_metadata),
            "with_cues": 0,
            "visible_labels": 0,
            "omitted_labels": 0,
            "fallbacks": 0,
            "cues": dict.fromkeys(LABELS, 0),
            "visible": dict.fromkeys(LABELS, 0),
            "omitted": dict.fromkeys(LABELS, 0),
        }
        for metadata in self.rewrite_metadata:
            summary["with_cues"] += int(bool(metadata["cues"]))
            summary["visible_labels"] += len(metadata["visible_cues"])
            summary["omitted_labels"] += len(metadata["omitted_cues"])
            summary["fallbacks"] += int(metadata["fallback"] is not None)
            for name in metadata["cues"]:
                summary["cues"][name] += 1
            for name in metadata["visible_cues"]:
                summary["visible"][name] += 1
            for name in metadata["omitted_cues"]:
                summary["omitted"][name] += 1
        return summary
