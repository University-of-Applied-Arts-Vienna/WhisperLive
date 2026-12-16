"""Session takeover: a new connection that carries the same session key
(X-Alive-Event, set by the A-Live nginx) as an existing one replaces it at once:
the old connection's slot is freed before the capacity check, the old client is
told REPLACED and closed. Without a key, or with another key, nothing changes."""
import json
import threading
import unittest
from unittest import mock

from websockets.datastructures import Headers

from whisper_live.server import ClientManager, TranscriptionServer, BackendType, SESSION_KEY_HEADER


def _ws(session_key=None):
    ws = mock.MagicMock()
    headers = Headers({SESSION_KEY_HEADER: session_key} if session_key else {})
    ws.request.headers = headers
    return ws


class TestClientManagerTakeover(unittest.TestCase):
    def test_take_over_frees_the_slot(self):
        cm = ClientManager(max_clients=1, max_connection_time=600)
        old_ws, old_client = _ws("ev1"), mock.MagicMock()
        cm.add_client(old_ws, old_client, session_key="ev1")
        new_ws = _ws("ev1")
        self.assertTrue(cm.is_server_full(new_ws, {"uid": "n"}))
        new_ws.reset_mock()

        self.assertEqual(cm.take_over_session("ev1"), [(old_ws, old_client)])
        self.assertFalse(cm.is_server_full(new_ws, {"uid": "n"}))
        self.assertFalse(cm.get_client(old_ws))
        new_ws.send.assert_not_called()   # no WAIT

    def test_other_or_missing_key_is_left_alone(self):
        cm = ClientManager(max_clients=2, max_connection_time=600)
        ws_a, ws_b = _ws("ev1"), _ws()
        cm.add_client(ws_a, mock.MagicMock(), session_key="ev1")
        cm.add_client(ws_b, mock.MagicMock())
        self.assertEqual(cm.take_over_session("ev2"), [])
        self.assertEqual(cm.take_over_session(None), [])
        self.assertEqual(cm.take_over_session(""), [])
        self.assertTrue(cm.get_client(ws_a))
        self.assertTrue(cm.get_client(ws_b))

    def test_replaced_connection_counts_as_ended(self):
        cm = ClientManager(max_clients=1, max_connection_time=600)
        ws = _ws("ev1")
        cm.add_client(ws, mock.MagicMock(), session_key="ev1")
        cm.take_over_session("ev1")
        self.assertTrue(cm.is_client_timeout(ws))   # ends its receive loop, no KeyError


class TestServerTakeover(unittest.TestCase):
    def _server(self, max_clients=1):
        server = TranscriptionServer()
        server.backend = BackendType.FASTER_WHISPER
        server.client_manager = ClientManager(max_clients=max_clients, max_connection_time=600)
        server.single_model = True
        server.use_vad = True
        server.cache_path = "~/.cache/whisper-live/"
        server.batch_config = None
        return server

    @staticmethod
    def _options(uid):
        return json.dumps({"uid": uid, "language": "de", "task": "transcribe",
                           "model": "large-v3", "use_vad": True})

    def _connect(self, server, ws):
        with mock.patch("whisper_live.backend.faster_whisper_backend.ServeClientFasterWhisper") as cls:
            cls.side_effect = lambda websocket, **kw: mock.MagicMock(client_uid=kw["client_uid"])
            return server.handle_new_connection(ws, "large-v3", None, False)

    def test_reconnect_replaces_old_connection_when_full(self):
        server = self._server(max_clients=1)
        old_ws = _ws("ev1")
        old_ws.recv.return_value = self._options("old")
        self.assertTrue(self._connect(server, old_ws))
        old_client = server.client_manager.get_client(old_ws)

        closed = threading.Event()
        old_ws.close.side_effect = lambda *a, **k: closed.set()
        new_ws = _ws("ev1")
        new_ws.recv.return_value = self._options("new")
        self.assertTrue(self._connect(server, new_ws))   # not WAIT

        self.assertTrue(server.client_manager.get_client(new_ws))
        self.assertFalse(server.client_manager.get_client(old_ws))
        self.assertFalse(any('"WAIT"' in str(c) for c in new_ws.send.call_args_list))
        self.assertTrue(closed.wait(2), "old connection was not closed")
        sent = [json.loads(c.args[0]) for c in old_ws.send.call_args_list]
        self.assertEqual(sent[-1]["status"], "REPLACED")
        self.assertEqual(sent[-1]["uid"], "old")
        old_client.cleanup.assert_called()

    def test_without_key_full_server_still_says_wait(self):
        server = self._server(max_clients=1)
        old_ws = _ws()
        old_ws.recv.return_value = self._options("old")
        self.assertTrue(self._connect(server, old_ws))
        new_ws = _ws()
        new_ws.recv.return_value = self._options("new")
        self.assertFalse(self._connect(server, new_ws))
        self.assertEqual(json.loads(new_ws.send.call_args.args[0])["status"], "WAIT")
        self.assertTrue(server.client_manager.get_client(old_ws))
        old_ws.close.assert_not_called()

    def test_other_event_is_not_replaced(self):
        server = self._server(max_clients=2)
        ws_a, ws_b = _ws("ev1"), _ws("ev2")
        ws_a.recv.return_value = self._options("a")
        ws_b.recv.return_value = self._options("b")
        self.assertTrue(self._connect(server, ws_a))
        self.assertTrue(self._connect(server, ws_b))
        self.assertTrue(server.client_manager.get_client(ws_a))
        ws_a.close.assert_not_called()

    def test_replaced_connection_stops_taking_audio(self):
        server = self._server(max_clients=1)
        ws = _ws("ev1")
        ws.recv.return_value = self._options("old")
        self.assertTrue(self._connect(server, ws))
        server.client_manager.take_over_session("ev1")
        ws.recv.return_value = b"\x00" * 4096
        self.assertFalse(server.process_audio_frames(ws))   # no AttributeError


if __name__ == "__main__":
    unittest.main()
