import unittest

from service_roles import Encoded, adjust, documents, origin
from service_intent import Dialogues
from service_augment import past


class ServiceRoleTests(unittest.TestCase):
    def test_past_copy_hides_future_repetitions(self):
        data = Encoded([dict(group="g", chat_id="id", vertical="Services", target="500",
                             messages=[dict(side=False, text="могу 500"),
                                       dict(side=True, text="за 500 мало"),
                                       dict(side=False, text="всё равно 500")])])
        first, last = past(data, origin(data))
        self.assertNotIn("повторил", first)
        self.assertNotIn("мало", first)
        self.assertIn("покупатель повторил", last)
        self.assertIn("цена продавца ранее", last)
        self.assertIn("мало", last)

    def test_one_intent_per_dialogue_and_no_inference_targets(self):
        events = []

        def tokenize(query, text, **kwargs):
            events.append(text)
            return {"input_ids": [1]}

        data = Encoded([dict(group="g", chat_id="id", vertical="Services", target="700",
                             messages=[dict(side=False, text="могу 500"),
                                       dict(side=True, text="мало"),
                                       dict(side=False, text="тогда 700")])])
        fit = Dialogues(data, tokenize, True)
        self.assertEqual(fit.labels.tolist(), [1])
        self.assertEqual(fit.candidates, [(0, 2)])
        del data.rows[0]["target"]
        ev = Dialogues(data, tokenize)
        self.assertEqual(ev.labels.tolist(), [0])
        self.assertEqual(events, ["Покупатель: могу 500\nПродавец: мало\nПокупатель: тогда 700"] * 2)

    def test_mask_and_isolate_service_offer(self):
        data = Encoded([dict(group=v, chat_id=v, vertical=v, target="NONE", messages=[
            dict(side=True, text="Цена 500"),
            dict(side=False, text="за 500 заберу"),
            dict(side=True, text="согласен"),
            dict(side=True, text="лишняя реплика"),
        ]) for v in ("Goods", "Services")])
        flags = origin(data)
        [(j, local)] = documents(data, flags, False)
        [(k, context)] = documents(data, flags, True)
        self.assertEqual(j, k)
        self.assertEqual(local, "за [сумма] заберу")
        self.assertIn("цена продавца ранее", context)
        self.assertIn("после продавец: согласен", context)
        self.assertNotIn("лишняя", context)
        self.assertNotIn("500", context)
        self.assertEqual(data.candidates[j].text, "500")
        self.assertEqual(adjust(data, [1, 1], [0.5, 0.5], [0, 1], 0.25), [0.5, 0.625])
