import io
import json
import unittest
from unittest.mock import patch

from tools.probe import generate


def response(ids):
    events = [
        {"choices": [{"text": "", "token_ids": [1]}]},
        {"choices": [{"text": "字", "token_ids": ids, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3}},
    ]
    return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n")


class TestProbe(unittest.TestCase):
    def test_id_and_visible_text_arrivals(self):
        case = {"id": 1, "prompt": [6, 7]}
        with patch("urllib.request.urlopen", return_value=response([2, 3])), \
                patch("tools.probe.time.perf_counter", side_effect=[0., .1, .3, .4]):
            data = generate("http://localhost", case, 3, True)
        self.assertAlmostEqual(data["id_ttft_ms"], 100.)
        self.assertAlmostEqual(data["ttft_ms"], 300.)
        self.assertAlmostEqual(data["id_tpot_ms"], 100.)
        self.assertAlmostEqual(data["max_chunk_gap_ms"], 200.)
        self.assertEqual(data["id_chunks"], 2)
        with patch("urllib.request.urlopen", return_value=response([2])), self.assertRaises(ValueError):
            generate("http://localhost", case, 3, True)
