import re
import unittest
from pathlib import Path

import torch

from baseline import Encoded
from candidates import Candidate
from encoder import Tokenized
from fusion_trial import check_alignment
from timeline import TimelineTokenized


def message(side, text):
    return {"side": side, "text": text}


def row(chat_id, messages, target="NONE", vertical="Goods"):
    return {"chat_id": chat_id, "group": chat_id, "vertical": vertical,
            "target": target, "messages": messages}


class FakeTokenizer:
    def __init__(self):
        self.ids = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[PRICE]": 3, "[/PRICE]": 4}
        self.next_id = 5
        self.pad_id = 0

    @staticmethod
    def _tokens(text):
        return re.findall(r"\[/?PRICE\]|[A-Za-zА-Яа-яЁё0-9]+|[^\sA-Za-zА-Яа-яЁё0-9]", text)

    def _id(self, token):
        if token not in self.ids:
            self.ids[token] = self.next_id
            self.next_id += 1
        return self.ids[token]

    def convert_tokens_to_ids(self, token):
        return self._id(token)

    def num_special_tokens_to_add(self, pair=True):
        return 3 if pair else 2

    def __call__(self, text, pair=None, add_special_tokens=True, truncation=False,
                 padding=False, max_length=None, return_attention_mask=True):
        first = [self._id(token) for token in self._tokens(text)]
        second = [self._id(token) for token in self._tokens(pair)] if pair is not None else None
        if second is not None and truncation == "only_second" and max_length is not None:
            room = max_length - len(first) - 3
            if len(second) > room:
                second = second[:max(0, room)]
                close = self.ids["[/PRICE]"]
                if close in second:
                    second = second[:second.index(close) + 1]
        if pair is None:
            identifiers = first
            types = [0] * len(first)
            if add_special_tokens:
                identifiers = [1] + first + [2]
                types = [0] * len(identifiers)
        else:
            identifiers = first + second
            types = [0] * len(first) + [1] * len(second)
            if add_special_tokens:
                identifiers = [1] + first + [2] + second + [2]
                types = [0] * (len(first) + 2) + [1] * (len(second) + 1)
        if truncation is True and max_length is not None:
            identifiers = identifiers[:max_length]
            types = types[:max_length]
        result = {"input_ids": identifiers, "token_type_ids": types}
        if return_attention_mask:
            result["attention_mask"] = [1] * len(identifiers)
        return result

    def prepare_for_model(self, ids, pair_ids, add_special_tokens=True, padding=False,
                          truncation=False, max_length=None, return_attention_mask=True):
        first = list(ids)
        second = list(pair_ids)
        identifiers = first + second
        types = [0] * len(first) + [1] * len(second)
        if add_special_tokens:
            identifiers = [1] + first + [2] + second + [2]
            types = [0] * (len(first) + 2) + [1] * (len(second) + 1)
        if truncation is True and max_length is not None:
            identifiers = identifiers[:max_length]
            types = types[:max_length]
        result = {"input_ids": identifiers, "token_type_ids": types}
        if return_attention_mask:
            result["attention_mask"] = [1] * len(identifiers)
        return result

    def pad(self, features, padding=True, return_tensors="pt"):
        length = max(len(item["input_ids"]) for item in features)
        result = {}
        for key in features[0]:
            fill = self.pad_id if key == "input_ids" else 0
            result[key] = torch.tensor([
                item[key] + [fill] * (length - len(item[key])) for item in features
            ])
        return result


def current_index(data, message_index):
    start, end = data.row_ranges[0]
    for index in range(start, end):
        if data.candidates[index].message == message_index:
            return index
    raise AssertionError("current candidate not found")


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def assert_markers(self, data):
        for feature in data.features:
            self.assertLessEqual(len(feature["input_ids"]), 256)
            self.assertEqual(feature["input_ids"].count(3), 1)
            self.assertEqual(feature["input_ids"].count(4), 1)

    def test_no_remote_price_returns_old_pair(self):
        rows = [row("a", [message(False, "Дорого"), message(True, "Нет"),
                          message(False, "За 12 тысяч заберу"), message(True, "Хорошо")])]
        base = Tokenized(rows, self.tokenizer, max_length=256)
        data = TimelineTokenized(rows, self.tokenizer, max_length=256)
        self.assertEqual(base.candidates, data.candidates)
        self.assertEqual(base.row_ranges, data.row_ranges)
        self.assertTrue(torch.equal(base.labels, data.labels))
        self.assertEqual(base.features, data.features)
        self.assertTrue(all(item["fallback"] == "no_remote" for item in data.timeline_metadata))
        self.assertEqual(data.timeline_summary["used_tokens"],
                         sum(len(feature["input_ids"]) for feature in data.features))
        self.assertEqual(data.timeline_summary["no_remote_candidates"], len(data.timeline_metadata))
        self.assertEqual(data.timeline_summary["fallback_candidates"], 0)
        self.assertTrue(all(item["budget_available"] > 0 for item in data.timeline_metadata))

    def test_long_no_history_records_budget_and_truncation(self):
        rows = [row("a", [
            message(True, "?" * 110), message(False, "!" * 110),
            message(False, "За 12 тысяч " + "!" * 300), message(True, "?" * 110),
            message(False, "!" * 110),
        ])]
        data = TimelineTokenized(rows, self.tokenizer, max_length=256)
        self.assertEqual(data.timeline_summary["used_tokens"],
                         sum(len(feature["input_ids"]) for feature in data.features))
        self.assertTrue(all(item["budget_available"] > 0 for item in data.timeline_metadata))
        self.assertTrue(any(item["local_truncated"] for item in data.timeline_metadata))
        self.assertGreater(sum(item["local_tokens_full"] for item in data.timeline_metadata), 0)

    def test_remote_buyer_offer_survives_seller_refusal(self):
        rows = [row("a", [message(False, "За 100 тысяч возьму"), message(True, "Нет, за 150 тысяч"),
                          message(False, "Дорого"), message(False, "Ну давай 120 тысяч"),
                          message(True, "Хорошо")], target="120 тысяч")]
        data = TimelineTokenized(rows, self.tokenizer)
        index = current_index(data, 3)
        metadata = data.timeline_metadata[index]
        self.assertIn(0, [entry["message"] for entry in metadata["selected_entries"]])
        self.assertIsNone(metadata["fallback"])
        self.assert_markers(data)

    def test_seller_price_is_context_with_role(self):
        rows = [row("a", [message(True, "За 200 тысяч отдам"), message(False, "Дорого"),
                          message(True, "За 180 тысяч"), message(False, "Нет"),
                          message(False, "Беру за 150 тысяч")])]
        data = TimelineTokenized(rows, self.tokenizer)
        metadata = data.timeline_metadata[current_index(data, 4)]
        seller = [entry for entry in metadata["selected_entries"] if entry["message"] == 0]
        self.assertEqual(len(seller), 1)
        self.assertTrue(seller[0]["side"])
        self.assertEqual(seller[0]["role"], "Продавец")

    def test_selection_is_deterministic_and_balanced(self):
        messages = []
        for index in range(11):
            if index == 5:
                messages.append(message(False, "Ну давай 120 тысяч"))
            elif index in (0, 1, 2, 8, 9, 10):
                messages.append(message(False, f"За {100 + index} тысяч возьму"))
            else:
                messages.append(message(True, "Обсуждаем"))
        rows = [row("a", messages)]
        first = TimelineTokenized(rows, self.tokenizer)
        second = TimelineTokenized(rows, self.tokenizer)
        metadata = first.timeline_metadata[current_index(first, 5)]
        self.assertEqual([entry["message"] for entry in metadata["selected_entries"]],
                         [0, 1, 9, 10])
        self.assertEqual(metadata["distant_turns_count"], 6)
        self.assertEqual(metadata["selected_turns_count"], 4)
        self.assertGreaterEqual(first.timeline_summary["distant_turns"], 6)
        self.assertEqual(first.timeline_metadata, second.timeline_metadata)
        self.assertEqual(first.timeline_summary, second.timeline_summary)

    def test_markers_and_budget_are_preserved(self):
        long_quote = "За 100 тысяч рублей и еще 200 тысяч рублей " * 2
        messages = [message(True, "Обсуждаем")] * 9
        messages[0] = message(False, long_quote)
        messages[1] = message(False, long_quote)
        messages[2] = message(False, long_quote)
        messages[3] = message(False, long_quote)
        messages[6] = message(False, "За 12 тысяч заберу")
        rows = [row("a", messages)]
        data = TimelineTokenized(rows, self.tokenizer, max_length=256)
        self.assert_markers(data)
        self.assertGreaterEqual(data.timeline_summary["visible_turns"], 1)
        metadata = data.timeline_metadata[current_index(data, 6)]
        selected = {entry["message"] for entry in metadata["selected_entries"]}
        visible = {entry["message"] for entry in metadata["visible_entries"]}
        dropped = set(metadata["dropped_entries"])
        self.assertEqual(visible | dropped, selected)
        self.assertFalse(visible & dropped)
        self.assertLessEqual(metadata["timeline_tokens"], 72)

    def test_different_strings_with_same_amount_are_kept(self):
        rows = [row("a", [message(False, "За 12 000 заберу"), message(False, "За 12к возьму"),
                          message(True, "Думаю"), message(True, "Ждем"),
                          message(False, "Ну давай 120 тысяч")])]
        data = TimelineTokenized(rows, self.tokenizer)
        metadata = data.timeline_metadata[current_index(data, 4)]
        texts = {span[2] for entry in metadata["selected_entries"] for span in entry["spans"]}
        self.assertIn("12 000", texts)
        self.assertIn("12к", texts)

    def test_overlapping_spans_collapse(self):
        rows = [row("a", [message(False, "За 12 000 рублей заберу"), message(True, "Нет"),
                          message(True, "Нет"), message(True, "Нет"),
                          message(False, "Ну давай 120 тысяч")])]
        data = TimelineTokenized(rows, self.tokenizer)
        metadata = data.timeline_metadata[current_index(data, 4)]
        entry = [item for item in metadata["selected_entries"] if item["message"] == 0][0]
        spans = entry["spans"]
        self.assertEqual(len(spans), 1)
        for index, (start, end, _) in enumerate(spans):
            for other_start, other_end, _ in spans[index + 1:]:
                self.assertTrue(end <= other_start or start >= other_end)

    def test_candidate_alignment_and_original_source(self):
        rows = [row("a", [message(False, "За 100 тысяч возьму"), message(True, "Нет"),
                          message(True, "Нет"), message(False, "Ну давай 120 тысяч")])]
        sparse = Encoded(rows)
        data = TimelineTokenized(rows, self.tokenizer)
        check_alignment(sparse, data)
        for record, (start, end) in zip(data.rows, data.row_ranges):
            for candidate in data.candidates[start:end]:
                text = record["messages"][candidate.message]["text"]
                self.assertEqual(text[candidate.start:candidate.end], candidate.text)

    def test_invalid_candidate_span_is_rejected(self):
        rows = [row("a", [message(False, "За 12 тысяч заберу")])]
        data = TimelineTokenized(rows, self.tokenizer)
        bad = Candidate(0, -1, 2, "ab", None)
        with self.assertRaises(ValueError):
            data._encode(rows[0], bad, 200, True)


def model_directory():
    for path in (Path("artifacts/models/rubert-tiny2"),
                 Path("..") / ".." / "artifacts/models/rubert-tiny2"):
        if (path / "tokenizer_config.json").exists():
            return path
    return None


class RealTokenizerTests(unittest.TestCase):
    def setUp(self):
        directory = model_directory()
        if directory is None:
            self.skipTest("pinned local tokenizer is unavailable")
        from transformers import AutoTokenizer
        self.directory = directory
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False, use_fast=True)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["[PRICE]", "[/PRICE]"]})

    def test_real_tokenizer_markers_and_prepare_pair(self):
        rows = [row("a", [message(False, "За 100 тысяч возьму"), message(True, "Нет"),
                          message(True, "Нет"), message(False, "За 12 тысяч заберу")])]
        data = TimelineTokenized(rows, self.tokenizer, max_length=256)
        open_id = self.tokenizer.convert_tokens_to_ids("[PRICE]")
        close_id = self.tokenizer.convert_tokens_to_ids("[/PRICE]")
        for feature in data.features:
            self.assertLessEqual(len(feature["input_ids"]), 256)
            self.assertEqual(feature["input_ids"].count(open_id), 1)
            self.assertEqual(feature["input_ids"].count(close_id), 1)
        query = "Товары: 12000"
        pair = "Покупатель: слева [PRICE]12000[/PRICE] справа"
        normal = self.tokenizer(query, pair, add_special_tokens=True, truncation=False,
                                return_attention_mask=True)
        query_ids = self.tokenizer(query, add_special_tokens=False)["input_ids"]
        pair_ids = self.tokenizer(pair, add_special_tokens=False)["input_ids"]
        prepared = self.tokenizer.prepare_for_model(
            query_ids, pair_ids=pair_ids, add_special_tokens=True,
            truncation=False, return_attention_mask=True)
        self.assertEqual(list(normal["input_ids"]), list(prepared["input_ids"]))
        if "token_type_ids" in normal and "token_type_ids" in prepared:
            self.assertEqual(list(normal["token_type_ids"]), list(prepared["token_type_ids"]))

    def test_real_model_forward_batch(self):
        if not (self.directory / "model.safetensors").exists():
            self.skipTest("pinned local weights are unavailable")
        from encoder import load_components
        tokenizer, model = load_components(str(self.directory), "cpu")
        rows = [row("a", [message(False, "Дорого"), message(True, "Нет"),
                          message(False, "За 12 тысяч заберу")])]
        data = TimelineTokenized(rows, tokenizer, max_length=256)
        batch, _ = data.batch(list(range(len(data.candidates))), "cpu")
        with torch.no_grad():
            output = model(**batch)
        self.assertEqual(tuple(output.shape), (len(data.candidates),))


if __name__ == "__main__":
    unittest.main()
