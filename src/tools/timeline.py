from candidates import extract_candidates
from encoder import Tokenized, _clean, _role, _text_pair


TIMELINE_MAX_TOKENS = 72
LOCAL_RADIUS = 200
FALLBACK_RADIUS = 60
REMOTE_DISTANCE = 2
MAX_TURNS = 4
QUOTE_RADIUS = 48


def _price_spans(message):
    if message.get("side") is False:
        candidates = extract_candidates([message])
    else:
        copied = {"side": False, "text": message.get("text") or ""}
        candidates = extract_candidates([copied])
    return {(candidate.start, candidate.end) for candidate in candidates}


def _collapse(spans):
    selected = []
    for start, end in sorted(spans, key=lambda span: (span[0], -(span[1] - span[0]), span[1])):
        if any(not (end <= left or start >= right) for left, right in selected):
            continue
        selected.append((start, end))
    return sorted(selected)


def _quote(text, spans):
    start = max(0, spans[0][0] - QUOTE_RADIUS)
    end = min(len(text), spans[-1][1] + QUOTE_RADIUS)
    return _clean(text[start:end])


def _entries(row, candidate):
    messages = row.get("messages")
    if not isinstance(messages, list) or not 0 <= candidate.message < len(messages):
        raise ValueError("Invalid candidate message")
    result = []
    for index, message in enumerate(messages):
        if abs(index - candidate.message) <= REMOTE_DISTANCE:
            continue
        if not isinstance(message, dict) or not isinstance(message.get("text"), str):
            continue
        spans = _collapse(_price_spans(message))
        if not spans:
            continue
        result.append({
            "message": index,
            "side": bool(message.get("side")),
            "role": _role(message),
            "spans": [(start, end, message["text"][start:end]) for start, end in spans],
            "quote": _quote(message["text"], spans),
        })
    if len(result) > MAX_TURNS:
        remote = len(result)
        result = result[:2] + result[-2:]
        return result, remote
    return result, len(result)


def _entry_text(entry):
    return f"#{entry['message']} {entry['role']}: {entry['quote']}"


def _ids(tokenizer, text):
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _fit_entries(tokenizer, entries, budget):
    accepted = []
    dropped = []
    text = ""
    for entry in entries:
        piece = _entry_text(entry)
        candidate = piece if not text else f"{text}\n{piece}"
        if len(_ids(tokenizer, candidate)) <= budget:
            text = candidate
            accepted.append(entry)
        else:
            dropped.append(entry)
    return accepted, dropped, text


def _marker_positions(ids, token_id):
    return [index for index, value in enumerate(ids) if value == token_id]


class TimelineTokenized(Tokenized):
    def __init__(self, rows, tokenizer, max_length=256, timeline_max_tokens=TIMELINE_MAX_TOKENS):
        if timeline_max_tokens < 0:
            raise ValueError("timeline_max_tokens must be non-negative")
        self.timeline_max_tokens = int(timeline_max_tokens)
        self._audit = {}
        self._open_id = tokenizer.convert_tokens_to_ids("[PRICE]")
        self._close_id = tokenizer.convert_tokens_to_ids("[/PRICE]")
        super().__init__(rows, tokenizer, max_length)
        self.timeline_metadata = [
            self._audit[(id(row), candidate.message, candidate.start, candidate.end)]
            for index, row in enumerate(self.rows)
            for start, end in [self.row_ranges[index]]
            for candidate in self.candidates[start:end]
        ]
        self.timeline_summary = self._summarize()

    @staticmethod
    def _key(row, candidate):
        return id(row), candidate.message, candidate.start, candidate.end

    def _remember(self, row, candidate, metadata):
        self._audit[self._key(row, candidate)] = metadata

    @staticmethod
    def _selected(entries):
        return [
            {"message": entry["message"], "side": entry["side"], "role": entry["role"],
             "spans": entry["spans"], "quote": entry["quote"]}
            for entry in entries
        ]

    def _legacy_metadata(self, row, candidate, radius, neighbors, encoded, reason,
                         entries=(), remote=0):
        query, context = _text_pair(row, candidate, radius, neighbors)
        query_ids = _ids(self.tokenizer, query)
        local_full = _ids(self.tokenizer, context)
        specials = self.tokenizer.num_special_tokens_to_add(pair=True)
        available = max(0, self.max_length - len(query_ids) - specials)
        used = min(len(local_full), max(0, len(encoded["input_ids"]) - len(query_ids) - specials))
        return {
            "selected_entries": self._selected(entries),
            "visible_entries": [],
            "dropped_entries": [entry["message"] for entry in entries],
            "timeline_tokens": 0, "local_tokens_full": len(local_full),
            "local_tokens_used": used, "local_truncated": used < len(local_full),
            "distant_turns_count": remote, "selected_turns_count": len(entries),
            "budget_available": available, "used_tokens": len(encoded["input_ids"]),
            "fallback": reason,
        }

    def _audit_metadata(self, entries, accepted, dropped, query_ids, local_full, local_used,
                        timeline_text, encoded, available, remote):
        timeline_ids = _ids(self.tokenizer, timeline_text) if timeline_text else []
        visible = []
        cursor_text = ""
        cursor_tokens = 0
        for entry in accepted:
            piece = _entry_text(entry)
            cursor_text = piece if not cursor_text else f"{cursor_text}\n{piece}"
            total = len(_ids(self.tokenizer, cursor_text))
            visible.append({"message": entry["message"], "tokens": total - cursor_tokens})
            cursor_tokens = total
        return {
            "selected_entries": self._selected(entries),
            "visible_entries": visible,
            "dropped_entries": [entry["message"] for entry in dropped],
            "timeline_tokens": len(timeline_ids),
            "local_tokens_full": len(local_full),
            "local_tokens_used": len(local_used),
            "local_truncated": len(local_used) < len(local_full),
            "distant_turns_count": remote, "selected_turns_count": len(entries),
            "budget_available": available,
            "used_tokens": len(encoded["input_ids"]),
            "fallback": None,
        }

    def _encode(self, row, candidate, radius, neighbors):
        if radius != LOCAL_RADIUS or not neighbors:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "fallback_params"))
            return encoded
        entries, remote = _entries(row, candidate)
        if not entries:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "no_remote"))
            return encoded
        query, context = _text_pair(row, candidate, radius, neighbors)
        query_ids = _ids(self.tokenizer, query)
        local_full = _ids(self.tokenizer, context)
        close_positions = _marker_positions(local_full, self._close_id)
        open_positions = _marker_positions(local_full, self._open_id)
        if len(close_positions) != 1 or len(open_positions) != 1:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "local_marker_missing",
                entries, remote))
            return encoded
        required = close_positions[0] + 1
        available = self.max_length - len(query_ids) - self.tokenizer.num_special_tokens_to_add(pair=True)
        timeline_budget = min(self.timeline_max_tokens, available - required)
        if timeline_budget <= 0:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "timeline_budget_empty",
                entries, remote))
            return encoded
        accepted, dropped, timeline_text = _fit_entries(self.tokenizer, entries, timeline_budget)
        if not accepted:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "timeline_empty",
                entries, remote))
            return encoded
        timeline_ids = _ids(self.tokenizer, timeline_text)
        local_budget = available - len(timeline_ids)
        local_used = local_full[:local_budget]
        if local_budget < required or len(_marker_positions(local_used, self._close_id)) != 1:
            encoded = super()._encode(row, candidate, radius, neighbors)
            self._remember(row, candidate, self._legacy_metadata(
                row, candidate, radius, neighbors, encoded, "local_marker_lost",
                entries, remote))
            return encoded
        encoded = self.tokenizer.prepare_for_model(
            query_ids, pair_ids=local_used + timeline_ids, add_special_tokens=True,
            truncation=False, return_attention_mask=True,
        )
        encoded = {key: list(value) for key, value in encoded.items()}
        if len(encoded["input_ids"]) > self.max_length:
            raise ValueError("Timeline input exceeds max_length")
        if not self._has_markers(encoded["input_ids"], self._open_id, self._close_id):
            raise ValueError("Price markers lost in timeline input")
        self._remember(row, candidate, self._audit_metadata(
            entries, accepted, dropped, query_ids, local_full, local_used, timeline_text,
            encoded, available, remote,
        ))
        return encoded

    def _summarize(self):
        summary = {
            "candidates": len(self.timeline_metadata), "selected_turns": 0, "visible_turns": 0,
            "dropped_turns": 0, "distant_turns": 0, "local_truncated": 0,
            "fallback_candidates": 0, "no_remote_candidates": 0, "no_chronology": 0,
            "timeline_tokens": 0, "used_tokens": 0,
        }
        for metadata in self.timeline_metadata:
            summary["selected_turns"] += len(metadata["selected_entries"])
            summary["visible_turns"] += len(metadata["visible_entries"])
            summary["dropped_turns"] += len(metadata["dropped_entries"])
            summary["distant_turns"] += metadata["distant_turns_count"]
            summary["local_truncated"] += int(metadata["local_truncated"])
            reason = metadata["fallback"]
            summary["fallback_candidates"] += int(reason not in (None, "no_remote"))
            summary["no_remote_candidates"] += int(reason == "no_remote")
            summary["no_chronology"] += int(reason == "no_remote")
            summary["timeline_tokens"] += metadata["timeline_tokens"]
            summary["used_tokens"] += metadata["used_tokens"]
        return summary
