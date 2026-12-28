"""Tests for the app's server, in a temporary folder with a stand-in for the model. Needs ffmpeg.  uv run python tests/test_server.py"""
import http.client, io, json, os, sys, tempfile, threading, unittest, wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"app"))
import server as S

def tone(hz, sec=6):
    b = io.BytesIO()
    with wave.open(b, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes((8000*np.sin(2*np.pi*hz*np.arange(8000*sec)/8000)).astype("<i2").tobytes())
    return b.getvalue()

class Server(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); self.dir = Path(d.name)/"songs"
        def predict(path): return 6.0, 7.0, np.array([[6.0, 7.0]]), np.zeros(3072, np.float16)
        def serve(handler):
            h = ThreadingHTTPServer(("127.0.0.1", 0), handler); threading.Thread(target=h.serve_forever, daemon=True).start(); self.addCleanup(h.server_close); self.addCleanup(h.shutdown); return h.server_port
        self.port, self.remote = serve(S.H), serve(S.Remote)
        p = mock.patch.multiple(S, MINE=self.dir, INDEX=self.dir/"index.json", MOVED=self.dir/"moved.json", SOUND=self.dir/"sound", AUDIO=self.dir/"none", POP=self.dir/"none", PORT=self.port, library=lambda: [], predict=predict)
        p.start(); self.addCleanup(p.stop)
    def ask(self, method, path, body=None, port=None, **h):
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=20); c.request(method, path, body, {k.replace("_","-"): v for k, v in h.items()}); r = c.getresponse(); b = r.read(); c.close()
        return r.status, json.loads(b) if r.getheader("Content-Type") == "application/json" and b else b
    def add(self, hz=440): return self.ask("POST", "/api/add", tone(hz), X_Filename="song.wav")

    def test_add_play_remove(self):
        code, s = self.add(); self.assertEqual(code, 200); self.assertEqual((s["v"], s["a"]), (6, 7)); self.assertNotIn("curve", s)
        self.assertTrue(self.add()[1]["again"]); self.assertEqual(len(self.ask("GET", "/api/songs")[1]), 1)
        self.assertEqual(self.ask("GET", f"/api/curve/{s['id']}")[1], {"v":[6], "a":[7]})
        self.assertEqual(self.ask("GET", f"/audio/{s['id']}", Range="bytes=0-3"), (206, b"RIFF"))
        self.ask("POST", "/api/move", X_Song=s["id"], X_Place="2.00,3.00")
        self.assertEqual(self.ask("POST", "/api/remove", X_Song=s["id"]), (200, {"removed": True}))
        self.assertEqual((self.ask("GET", "/api/songs")[1], self.ask("GET", "/api/moved")[1]), ([], {})); self.assertEqual([p for p in self.dir.glob("my-*")], [])
    def test_bad_files_leave_nothing(self):
        for body, name in ((b"text", "a.txt"), (b"not audio", "a.mp3"), (tone(440, 2), "short.wav")): self.assertEqual(self.ask("POST", "/api/add", body, X_Filename=name)[0], 400)
        self.assertEqual(self.ask("GET", "/api/songs")[1], []); self.assertEqual(list(self.dir.glob("my-*")), [])
    def test_move(self):
        self.assertEqual(self.ask("POST", "/api/move", X_Song="12", X_Place="2.50,7.00"), (200, {"12":[2.5, 7]}))
        for place in ("0.50,5.00", "5.00,9.50", "nonsense"): self.assertEqual(self.ask("POST", "/api/move", X_Song="12", X_Place=place)[0], 400)
        self.assertEqual(self.ask("POST", "/api/move", X_Song="../x", X_Place="5.00,5.00")[0], 400)
        self.assertEqual(self.ask("GET", "/api/moved")[1], {"12":[2.5, 7]}); self.assertEqual(self.ask("POST", "/api/move", X_Song="12", X_Place="")[1], {})
    def test_crash_while_saving_keeps_the_old_file(self):
        self.dir.mkdir(); S.save(S.MOVED, {"1":[2, 3]})
        with mock.patch.object(os, "fsync", side_effect=OSError("disk full")), self.assertRaises(OSError): S.save(S.MOVED, {})
        self.assertEqual(S.moved(), {"1":[2, 3]})
        S.save(S.MOVED, {"2":[4, 5]}); self.assertEqual(S.moved(), {"2":[4, 5]})
    def test_adding_together_keeps_every_song(self):
        t = [threading.Thread(target=self.add, args=(hz,)) for hz in (300, 400, 500, 600)]; [x.start() for x in t]; [x.join() for x in t]
        self.assertEqual(len(self.ask("GET", "/api/songs")[1]), 4)
    def test_who_can_reach_it(self):
        for m in ("GET", "POST"): self.assertEqual(self.ask(m, "/api/songs", Host="evil.example")[0], 403)
        self.assertEqual(self.ask("GET", "/audio/../index.json")[0], 404)
        self.assertEqual(self.ask("GET", "/api/songs", port=self.remote, Host="tunnel.example"), (200, []))
        for p in ("/api/add", "/api/move", "/api/remove"): self.assertEqual(self.ask("POST", p, port=self.remote, X_Song="12", X_Place="5.00,5.00")[0], 403)
        self.assertFalse(S.MOVED.exists())

if __name__ == "__main__": unittest.main()
