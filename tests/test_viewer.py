import json
import io
import unittest
import urllib.error
import urllib.request

from PIL import Image

from psfra import Viewer, World


def _fake_image():
    return Image.new("RGB", (64, 48), (30, 90, 200))


class TestViewer(unittest.TestCase):
    def setUp(self):
        self.viewer = Viewer(lambda w: _fake_image(), port=0)
        self.viewer.start()
        self.base = self.viewer.url

    def tearDown(self):
        self.viewer.stop()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return r.status, r.headers.get("Content-Type"), r.read()

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()

    def test_held_keys_round_trip(self):
        self.viewer.step(World(dt=1 / 60))
        self.assertEqual(self._post("/key", {"keys": ["d", "w"]})[0], 200)
        self.assertEqual(self.viewer.held(), {"d", "w"})
        with urllib.request.urlopen(self.base + "/key", timeout=5) as r:
            self.assertEqual(json.loads(r.read()), ["d", "w"])
        self._post("/key", {"keys": []})
        self.assertEqual(self.viewer.held(), set())

    def test_held_keys_lowercased_and_bad_body_ignored(self):
        self._post("/key", {"keys": ["A"]})
        self.assertEqual(self.viewer.held(), {"a"})
        self._post("/key", {"nope": 1})
        self.assertEqual(self.viewer.held(), set())

    def test_page_offers_the_keys(self):
        self.viewer.step(World(dt=1 / 60))
        _, _, body = self._get("/")
        self.assertIn(b"held.add", body)

    def test_no_frame_yet_404s(self):
        self.assertIsNone(self.viewer.frame_bytes())
        try:
            self._get("/latest")
        except urllib.error.HTTPError as e:
            e.close()
            self.assertEqual(e.code, 404)
        else:
            self.fail("expected 404")

    def test_step_publishes_frame_and_stats(self):
        w = World(dt=1 / 60)
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 3.0))
        w.run(0.5, on_step=self.viewer.step)
        self.assertGreater(self.viewer.frames, 0)
        self.assertEqual(self.viewer.bodies, len(w.bodies))
        self.assertAlmostEqual(self.viewer.time, w.time, places=6)
        body = self.viewer.frame_bytes()
        self.assertEqual(body[:2], b"\xff\xd8")  # JPEG magic

    def test_latest_is_a_jpeg(self):
        self.viewer.step(World(dt=1 / 60))
        status, ctype, body = self._get("/latest")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "image/jpeg")
        self.assertEqual(body[:2], b"\xff\xd8")
        self.assertGreater(len(body), 0)

    def test_info_reports_counters(self):
        w = World(dt=1 / 60)
        w.add_ground()
        w.run(0.2, on_step=self.viewer.step)
        status, _, body = self._get("/info")
        info = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(info["frames"], self.viewer.frames)
        self.assertEqual(info["bodies"], len(w.bodies))

    def test_page_embeds_the_stream(self):
        status, _, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn(b'img src="/stream"', body)

    def test_stream_emits_multipart_frames(self):
        self.viewer.step(World(dt=1 / 60))
        with urllib.request.urlopen(self.base + "/stream", timeout=5) as r:
            self.assertIn("multipart/x-mixed-replace",
                          r.headers.get("Content-Type"))
            chunk = r.read(200)
        self.assertTrue(chunk.startswith(b"--frame"))
        self.assertIn(b"Content-Type: image/jpeg", chunk)

    def test_unknown_path_404(self):
        try:
            self._get("/nope")
        except urllib.error.HTTPError as e:
            e.close()
            self.assertEqual(e.code, 404)
        else:
            self.fail("expected 404")

    def test_context_manager_closes_the_server(self):
        with Viewer(lambda w: _fake_image(), port=0) as v:
            v.step(World(dt=1 / 60))
            status, _, _ = self._get_latest(v.url)
            self.assertEqual(status, 200)
        self.assertIsNone(v._server)

    def _get_latest(self, base):
        with urllib.request.urlopen(base + "/latest", timeout=5) as r:
            return r.status, r.headers.get("Content-Type"), r.read()


class TestViewerOnRealWorld(unittest.TestCase):
    def test_camera_frames_stream_end_to_end(self):
        from psfra import Camera

        w = World(dt=1 / 60)
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 3.0))
        cam = Camera(width=160, height=120)
        viewer = Viewer(lambda world: cam.render(world), port=0)
        with viewer:
            w.run(0.5, on_step=viewer.step)
            status, _, body = self._get(viewer.url + "/latest")
            self.assertEqual(status, 200)
            img = Image.open(io.BytesIO(body))
            self.assertEqual(img.size, (160, 120))

    def _get(self, url):
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.headers.get("Content-Type"), r.read()


if __name__ == "__main__":
    unittest.main()
