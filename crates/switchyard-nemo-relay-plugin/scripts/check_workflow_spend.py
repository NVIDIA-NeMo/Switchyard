# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a packaged Switchyard plugin in a native Relay workflow with a mock provider."""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import nemo_relay as relay
from nemo_relay import codecs, plugin, subscribers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from workflow_spend import summarize  # noqa: E402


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
    subscribers.register("switchyard-spend", lambda e: events.append(e.to_dict()))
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
            report = summarize(events, root)
            metrics = Counter(
                e.get("name") for e in events if e.get("propagation_root_uuid") == root
            )
            assert metrics["switchyard.accounting.units"] == 3
            assert metrics["switchyard.accounting.cost"] == 3
            assert metrics["switchyard.accounting.retries"] == 1
            assert (report["terminal_units"], report["retries"], report["total_usd"]) == (
                3,
                1,
                0.07,
            ), report
            print(json.dumps(report))
    finally:
        if activation:
            await activation.close()
        subscribers.deregister("switchyard-spend")
        server.shutdown()
        server.server_close()
        worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(check(parser.parse_args().manifest, Path(directory)))
