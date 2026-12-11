# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a packaged Switchyard plugin in a native Relay completion retry with a mock provider."""

import argparse
import asyncio
import json
import os
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import nemo_relay as relay
from nemo_relay import codecs, plugin, subscribers


class Provider(BaseHTTPRequestHandler):
    calls = Counter()
    lock = threading.Lock()

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status = 200
        if self.path == "/decision":
            body = {
                "answers": {
                    "route": {
                        "type": "choice",
                        "choice": "capable_first",
                        "confidence": 1,
                        "probabilities": {"capable_first": 1, "efficient_first": 0},
                    }
                },
                "usage": {"provider_cost": 0.01},
            }
        else:
            key = request["messages"][-1]["content"]
            with self.lock:
                self.calls[key] += 1
                first = self.calls[key] == 1
            if first:
                status, body = 503, {"error": {"message": "busy"}, "usage": {"cost": 0.02}}
            else:
                body = {
                    "model": "answer",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"cost": 0.04},
                }
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


async def check(manifest, directory):
    events = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    config = directory / "plugins.toml"
    config.write_text(f'''[[plugins.dynamic]]
manifest = {json.dumps(str(manifest.resolve()))}
[plugins.policy.overrides."nvidia.switchyard"]
attestation = "integrity_only"
[plugins.dynamic.config.switchyard_config]
schema_version = 1
[plugins.dynamic.config.switchyard_config.llm_clients.local]
format = "openai_chat"
base_url = "{url}/v1"
max_retries = 1
failure_cooldown_ms = 0
[plugins.dynamic.config.switchyard_config.targets]
strong = {{id="answer", llm_client="local"}}
weak = {{id="other", llm_client="local"}}
[plugins.dynamic.config.switchyard_config.decision_clients.judge]
format="system_one"
endpoint="{url}/decision"
api_key_env="SWITCHYARD_FIXTURE_KEY"
timeout_ms=2000
[plugins.dynamic.config.switchyard_config.decision_targets.judge]
id="decision/model"
decision_client="judge"
[plugins.dynamic.config.switchyard_config.routes.default]
id="switchyard/test"
type="llm_classifier"
classifier_target="judge"
strong_target="strong"
weak_target="weak"
[plugins.dynamic.config.switchyard_config.routes.default.decision]
instructions="Choose a route"
cutoff=0.5
apply_cutoff_to="capable_first"
choices=[{{id="capable_first",description="strong"}},{{id="efficient_first",description="weak"}}]
''')
    subscribers.register("switchyard-attempt-fixture", lambda e: events.append(e.to_dict()))
    os.environ["SWITCHYARD_FIXTURE_KEY"] = "fixture"
    activation = None
    try:
        activation = await plugin.initialize(plugin.PluginConfig(), config)

        async def unexpected(_request):
            raise AssertionError("native interception was bypassed")

        async def invoke(name):
            with relay.scope.scope(name, relay.ScopeType.Agent):
                await relay.llm.execute(
                    "openai.chat_completions",
                    relay.LLMRequest(
                        {},
                        {
                            "model": "switchyard/test",
                            "messages": [{"role": "user", "content": name}],
                        },
                    ),
                    unexpected,
                    codec=codecs.OpenAIChatCodec(),
                    response_codec=codecs.OpenAIChatCodec(),
                )

        await asyncio.gather(invoke("one"), invoke("two"))
        await subscribers.flush_async()
        for name in ["one", "two"]:
            root = next(
                e["uuid"]
                for e in events
                if e.get("name") == name and e.get("scope_category") == "start"
            )
            scoped = [event for event in events if event.get("propagation_root_uuid") == root]
            decisions = [
                event["data"]
                for event in scoped
                if event.get("name") == "switchyard.routing.decision_call"
            ]
            attempts = [
                event["data"]
                for event in scoped
                if event.get("name") == "switchyard.accounting.settled"
            ]
            assert len(decisions) == 1 and decisions[0]["cost"]["usd"] == 0.01, decisions
            assert len(attempts) == 2, attempts
            failed, retry = attempts
            first, second = failed["record"], retry["record"]
            assert (first["attempt"], second["attempt"]) == (1, 2), attempts
            assert (first["outcome"], second["outcome"]) == ("error", "success"), attempts
            assert first["id"] != second["id"], attempts
            assert first["logical_call_id"] == second["logical_call_id"], attempts
            for attempt, expected in ((failed, 0.02), (retry, 0.04)):
                record = attempt["record"]
                assert (
                    record["unit"] == "completion_attempt" and record["provider_model"] == "answer"
                )
                assert attempt["cost"] == {"source": "provider_reported", "usd": expected}
            print(f"{name}: one decision charge and two distinct completion-attempt charges")
    finally:
        if activation:
            await activation.close()
        subscribers.deregister("switchyard-attempt-fixture")
        server.shutdown()
        server.server_close()
        worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(check(parser.parse_args().manifest, Path(directory)))
