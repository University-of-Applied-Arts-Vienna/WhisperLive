"""Failure paths: a client whose model cannot be loaded, or whose transcription
keeps failing, is sent an ERROR status and its connection is closed instead of
being left half-registered or retrying every block forever."""
import json
import unittest
from unittest import mock

from whisper_live.backend.base import ServeClientBase, ClientInitError
from whisper_live.server import TranscriptionServer, BackendType


class _FailingClient(ServeClientBase):
    """Minimal client whose transcription always raises."""

    def __init__(self, websocket):
        super().__init__("uid-1", websocket)
        self.calls = 0

    def transcribe_audio(self, input_sample):
        self.calls += 1
        raise RuntimeError("CUDA failed with error out of memory")

    def handle_transcription_output(self, result, duration):
        raise AssertionError("not reached")


class TestFailureStreak(unittest.TestCase):
    def _client(self):
        ws = mock.MagicMock()
        client = _FailingClient(ws)
        client.FAILURE_RETRY_DELAY_SECONDS = 0
        client.add_frames(__import__("numpy").zeros(16000 * 3, dtype="float32"))
        return client, ws

    def test_gives_up_after_streak_and_reports_error(self):
        client, ws = self._client()
        clock = iter(range(0, 1000, 5))  # each failure is 5 s after the previous one
        with mock.patch("whisper_live.backend.base.time.monotonic", side_effect=lambda: next(clock)):
            client.speech_to_text()   # must return (no endless retry)
        self.assertTrue(client.exit)
        sent = [json.loads(c.args[0]) for c in ws.send.call_args_list]
        self.assertEqual(sent[-1]["status"], "ERROR")
        self.assertIn("out of memory", sent[-1]["message"])
        ws.close.assert_called()
        # 0, 5, 10, 15 s keep retrying; at 20 s the streak limit is reached
        self.assertEqual(client.calls, 5)

    def test_success_resets_streak(self):
        ws = mock.MagicMock()
        ok = object()
        # fail, succeed, then fail twice 15 s apart: without the reset the
        # streak would span 0..115 s and trigger the ERROR
        outcomes = iter([RuntimeError("x"), ok, RuntimeError("y"), RuntimeError("z")])

        class Flaky(ServeClientBase):
            def transcribe_audio(self, input_sample):
                o = next(outcomes, StopIteration)
                if o is StopIteration:
                    self.exit = True
                    return ok
                if isinstance(o, Exception):
                    raise o
                return o

            def handle_transcription_output(self, result, duration):
                pass   # keeps the buffer, so every pass sees the same audio

        client = Flaky("uid-2", ws)
        client.language = "de"
        client.FAILURE_RETRY_DELAY_SECONDS = 0
        client.add_frames(__import__("numpy").zeros(16000 * 3, dtype="float32"))
        clock = iter([0, 100, 115, 1000])
        with mock.patch("whisper_live.backend.base.time.monotonic", side_effect=lambda: next(clock)), \
                mock.patch("whisper_live.backend.base.time.sleep"):
            client.speech_to_text()
        # the success between the failures reset the streak: no ERROR was sent
        self.assertFalse(any('"ERROR"' in str(c) for c in ws.send.call_args_list))


class TestNoAudioYet(unittest.TestCase):
    def test_waits_instead_of_spinning_before_first_audio(self):
        class Idle(ServeClientBase):
            def transcribe_audio(self, input_sample):
                raise AssertionError("no audio, nothing to transcribe")

            def handle_transcription_output(self, result, duration):
                pass

        client = Idle("uid-idle", mock.MagicMock())
        self.assertIsNone(client.frames_np)

        def fake_sleep(seconds):
            client.exit = True   # the loop must reach a sleep, or this never ends

        with mock.patch("whisper_live.backend.base.time.sleep", side_effect=fake_sleep) as sleep:
            client.speech_to_text()
        sleep.assert_called_once_with(0.1)


class TestInitFailure(unittest.TestCase):
    def test_client_init_error_is_not_registered(self):
        server = TranscriptionServer()
        server.backend = BackendType.FASTER_WHISPER
        server.client_manager = mock.MagicMock()
        server.single_model = True
        server.use_vad = True
        server.cache_path = "~/.cache/whisper-live/"
        server.batch_config = None
        ws = mock.MagicMock()
        ws.recv.return_value = json.dumps({"uid": "u", "language": "de", "task": "transcribe",
                                           "model": "large-v3", "use_vad": True})
        server.client_manager.is_server_full.return_value = False
        with mock.patch("whisper_live.backend.faster_whisper_backend.ServeClientFasterWhisper",
                        side_effect=ClientInitError("Failed to load model: OOM")):
            ok = server.handle_new_connection(ws, "large-v3", None, False)
        self.assertFalse(ok)
        server.client_manager.add_client.assert_not_called()
        ws.close.assert_called()


class TestModelSizeName(unittest.TestCase):
    def test_size_name_accepted_unknown_rejected(self):
        server = TranscriptionServer()
        with mock.patch("whisper_live.server.serve") as serve:
            serve.return_value.__enter__.return_value.serve_forever.return_value = None
            server.run("127.0.0.1", port=0, backend="faster_whisper",
                       faster_whisper_custom_model_path="large-v3", single_model=True)
        self.assertTrue(server.single_model)
        with self.assertRaises(ValueError):
            TranscriptionServer().run("127.0.0.1", port=0, backend="faster_whisper",
                                      faster_whisper_custom_model_path="no-such-model")


if __name__ == "__main__":
    unittest.main()
