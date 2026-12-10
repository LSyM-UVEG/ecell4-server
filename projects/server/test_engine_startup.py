"""Launcher regressions, without importing or running the simulator."""

import contextlib
import errno
import io
import socket
import sys
import unittest
from unittest.mock import Mock, patch

import engine_startup


class ListenerTests(unittest.TestCase):
    def test_denied_default_port_uses_fallback(self):
        # socket.create_server may report Windows errors as errno, without winerror.
        for error_code in (errno.EACCES, errno.EADDRINUSE, 10013, 10048):
            with self.subTest(error_code=error_code):
                with socket.create_server(("127.0.0.1", 0)) as available:
                    with patch.object(
                        engine_startup.socket, "create_server",
                        side_effect=[OSError(error_code, "unavailable"), available],
                    ) as create, contextlib.redirect_stderr(io.StringIO()) as errors:
                        selected = engine_startup.bind_listener("127.0.0.1")
                    self.assertIs(selected, available)
                    self.assertEqual(create.call_args.args[0], ("127.0.0.1", 8765))
                    self.assertIn("Trying another port", errors.getvalue())

    def test_two_occupied_ports_fall_back_to_an_os_assigned_listener(self):
        with socket.create_server(("127.0.0.1", 0)) as first:
            with socket.create_server(("127.0.0.1", 0)) as second:
                first_port = first.getsockname()[1]
                second_port = second.getsockname()[1]
                with patch.object(engine_startup, "DEFAULT_PORT", first_port), \
                        patch.object(engine_startup, "FALLBACK_PORT", second_port), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with engine_startup.bind_listener("127.0.0.1") as selected:
                        self.assertNotIn(selected.getsockname()[1], (0, first_port, second_port))
                        # The selected port is already listening, not just probed and released.
                        selected.settimeout(2)
                        with socket.create_connection(selected.getsockname(), timeout=2):
                            connection, _ = selected.accept()
                            connection.close()

    def test_explicit_occupied_port_does_not_change(self):
        with socket.create_server(("127.0.0.1", 0)) as occupied:
            with self.assertRaises(OSError):
                engine_startup.bind_listener("127.0.0.1", occupied.getsockname()[1])

    def test_bad_host_does_not_trigger_port_fallback(self):
        with patch.object(
            engine_startup.socket, "create_server",
            side_effect=OSError(errno.EADDRNOTAVAIL, "invalid host"),
        ) as create:
            with self.assertRaises(OSError):
                engine_startup.bind_listener("192.0.2.1")
            self.assertEqual(create.call_count, 1)

    def test_all_ports_denied_returns_an_error(self):
        with patch.object(
            engine_startup.socket, "create_server",
            side_effect=OSError(errno.EACCES, "denied"),
        ) as create, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(engine_startup.run_server(object(), []), 1)
            self.assertEqual(create.call_count, 3)


class StartupTests(unittest.TestCase):
    def test_server_receives_the_open_socket_and_prints_its_actual_port(self):
        uvicorn = Mock()
        uvicorn.Server.return_value.started = True
        captured = {}

        def serve(*, sockets):
            self.assertEqual(len(sockets), 1)
            captured["socket"] = sockets[0]
            captured["port"] = sockets[0].getsockname()[1]
            self.assertGreater(captured["port"], 0)
            # A second listener cannot take over the advertised address.
            with self.assertRaises(OSError):
                with socket.create_server(("127.0.0.1", captured["port"])):
                    pass

        uvicorn.Server.return_value.run.side_effect = serve
        app = object()
        with patch.dict(sys.modules, {"uvicorn": uvicorn}), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            status = engine_startup.run_server(app, ["--host", "127.0.0.1", "--port", "0"])
        self.assertEqual(status, 0)
        uvicorn.Config.assert_called_once_with(app, host="127.0.0.1", port=captured["port"])
        self.assertIn(f"Engine Server URL in the web interface to: http://127.0.0.1:{captured['port']}", output.getvalue())
        self.assertEqual(captured["socket"].fileno(), -1)

    def test_explicit_denied_port_exits_with_actionable_message(self):
        with patch.object(
            engine_startup.socket, "create_server",
            side_effect=OSError(errno.EACCES, "denied"),
        ) as create, contextlib.redirect_stderr(io.StringIO()) as errors, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            status = engine_startup.run_server(object(), ["--port", "62491"])
        self.assertEqual(status, 1)
        self.assertEqual(create.call_count, 1)
        self.assertIn("--port 0", errors.getvalue())
        self.assertEqual(output.getvalue(), "")

    def test_invalid_port_is_rejected_before_binding(self):
        for value in ("-1", "65536", "not-a-port"):
            with self.subTest(value=value), \
                    patch.object(engine_startup, "bind_listener") as bind, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    engine_startup.run_server(object(), ["--port", value])
                self.assertEqual(result.exception.code, 2)
                bind.assert_not_called()

    def test_failed_server_startup_closes_listener(self):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            uvicorn = Mock()
            uvicorn.Server.return_value.run.side_effect = RuntimeError("startup failed")
            with patch.dict(sys.modules, {"uvicorn": uvicorn}), \
                    patch.object(engine_startup, "bind_listener", return_value=listener), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "startup failed"):
                    engine_startup.run_server(object(), [])
            self.assertEqual(listener.fileno(), -1)

    def test_unsuccessful_startup_returns_nonzero(self):
        uvicorn = Mock()
        uvicorn.Server.return_value.started = False
        with patch.dict(sys.modules, {"uvicorn": uvicorn}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(engine_startup.run_server(object(), ["--port", "0"]), 1)


if __name__ == "__main__":
    unittest.main()
