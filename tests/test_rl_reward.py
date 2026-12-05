"""Code extraction, metric weights, request rounds, and reward combination of rl/reward.py.

The request test uses a local fake of the reward service.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import threading
import unittest

from reward.types import Metrics, RunResponse
from rl.reward import NOT_EXECUTABLE, combine_scores, compute_score, extract_code, measured, normalize_weights, request_round

METRICS = Metrics.model_validate({
    'executability': 1,
    'chamfer': {'rms_radius': 0.2, 'max_radius': 0.1},
    'dinov3': {'view_paired': 0.5, 'best_assignment': 0.8},
    'uni3d': 0.9,
    'uni3d_image': 0.3,
})
WEIGHTS = {'executability': 0.2, 'chamfer': 0.4, 'dinov3': 0.2, 'uni3d': 0.2, 'uni3d_image': 0.0}
SETTINGS = {'chamfer_normalization': 'rms_radius', 'chamfer_temperature': 0.5}


class ExtractCodeTest(unittest.TestCase):
    def test_single_block(self):
        self.assertEqual(extract_code('Plan.\n```python\nimport bpy\n```\nDone.', False), 'import bpy\n')

    def test_without_block_or_with_several_blocks_uses_whole_response(self):
        self.assertEqual(extract_code('import bpy', False), 'import bpy')
        several = '```python\na = 1\n```\n```python\nb = 2\n```'
        self.assertEqual(extract_code(several, False), several)

    def test_thinking_uses_the_answer_after_reasoning(self):
        response = 'Try:\n```python\ndraft = 1\n```\n</think>\n\nScript:\n```python\nimport bpy\n```\n'
        self.assertEqual(extract_code(response, True), 'import bpy\n')
        self.assertEqual(extract_code('Plan.\n</think>\n\nimport bpy', True), '\n\nimport bpy')

    def test_thinking_cut_off_has_no_code(self):
        self.assertIsNone(extract_code('Plan.\n```python\nimport bpy\n```\n', True))


class WeightsTest(unittest.TestCase):
    def test_weights_are_normalized(self):
        weights = normalize_weights({name: 2 * weight for name, weight in WEIGHTS.items()})
        self.assertEqual(list(weights), list(WEIGHTS))
        for got, want in zip(weights.values(), WEIGHTS.values()):
            self.assertAlmostEqual(got, want)

    def test_only_positive_measured_weights_are_requested(self):
        self.assertEqual(measured(normalize_weights(WEIGHTS)), ['chamfer', 'dinov3', 'uni3d'])

    def test_invalid_weights_raise(self):
        missing = {name: weight for name, weight in WEIGHTS.items() if name != 'uni3d_image'}
        for weights in (missing, WEIGHTS | {'betti': 1.0}, WEIGHTS | {'chamfer': -0.1}, dict.fromkeys(WEIGHTS, 0.0)):
            with self.assertRaises(ValueError):
                normalize_weights(weights)


class RoundTest(unittest.TestCase):
    def test_training_round_is_the_epoch(self):
        # Step s generates with the weights of step s - 1: with 46 steps per epoch, steps 1-46
        # (versions 0-45) are epoch 0 and step 47 (version 46) starts epoch 1.
        self.assertEqual([request_round('train', version, 46) for version in (0, 45, 46, 91, 92)], [0, 0, 1, 1, 2])

    def test_validation_round_is_the_global_step(self):
        # Validation after step s runs with the weights of step s.
        self.assertEqual([request_round('val', version, 46) for version in (0, 10, 46)], [0, 10, 46])


class FakeService(BaseHTTPRequestHandler):
    """Records request bodies and answers every run as not executable."""
    received: list[dict] = []

    def do_POST(self):
        FakeService.received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
        body = RunResponse(run_status='execution_error', metrics=NOT_EXECUTABLE, seconds={}, log='').model_dump_json()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, format, *args):
        pass


class RequestTest(unittest.IsolatedAsyncioTestCase):
    async def test_request_carries_split_and_round(self):
        server = HTTPServer(('127.0.0.1', 0), FakeService)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        FakeService.received.clear()
        settings = SETTINGS | {
            'run_id': 'test', 'steps_per_epoch': 46, 'service_url': f'http://127.0.0.1:{server.server_port}',
            'request_timeout': 10, 'metric_weights': WEIGHTS, 'thinking': False}
        for split, version in (('train', 46), ('val', 10)):
            await compute_score(
                'source', 'import bpy', 'Cube', {'split': split, 'global_steps': version}, **settings)
        self.assertEqual([(body['split'], body['round']) for body in FakeService.received], [('train', 1), ('val', 10)])


class CombineTest(unittest.TestCase):
    def test_weighted_sum_of_positive_weights(self):
        result = combine_scores(METRICS, weights=normalize_weights(WEIGHTS), **SETTINGS)
        self.assertAlmostEqual(result['chamfer'], math.exp(-0.2 / 0.5))
        self.assertAlmostEqual(result['score'], 0.2 + 0.4 * math.exp(-0.4) + 0.2 * 0.8 + 0.2 * 0.9)
        self.assertEqual((result['executability'], result['chamfer_distance']), (1.0, 0.2))
        self.assertNotIn('uni3d_image', result)

    def test_failure_scores_zero_with_the_same_keys(self):
        weights = normalize_weights(WEIGHTS)
        success = combine_scores(METRICS, weights=weights, **SETTINGS)
        failure = combine_scores(NOT_EXECUTABLE, weights=weights, **SETTINGS)
        self.assertEqual(set(success), set(failure))
        self.assertEqual(failure['score'], 0.0)
        self.assertEqual(failure['chamfer_distance'], -1.0)
        self.assertTrue(all(failure[name] == 0.0 for name in ('executability', 'chamfer', 'dinov3', 'uni3d')))

    def test_missing_requested_metric_raises(self):
        with self.assertRaises(ValueError):
            combine_scores(METRICS.model_copy(update={'uni3d': None}), weights=normalize_weights(WEIGHTS), **SETTINGS)


if __name__ == '__main__':
    unittest.main()
