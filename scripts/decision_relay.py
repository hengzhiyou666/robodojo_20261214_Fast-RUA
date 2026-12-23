"""Loopback-only Chat Completions adapter for a single local RGB decision experiment.

The model receives exactly the messages and tools of the policy request. Pictures are
losslessly extracted to content-addressed files. Nothing in this service reads the
simulator, decides a tool, executes an action or requests a model from a cloud API.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tempfile
import time
import uuid


def publish(path, data):
    """Never expose an incomplete request or replace an already submitted reply."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.link(tmp.name, path)
    finally:
        os.unlink(tmp.name)


def export_request(root, number, payload):
    body = json.loads(payload)
    if body.get("stream") or not body.get("messages") or not body.get("tools"):
        raise ValueError("Expected non-streaming messages with tools")
    for message in body["messages"]:
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part["type"] != "image_url":
                continue
            url = part["image_url"]["url"]
            header, _, data = url.partition(",")
            if header != "data:image/jpeg;base64":
                raise ValueError("Only inline RGB JPEG images are supported")
            image = base64.b64decode(data, validate=True)
            name = hashlib.sha256(image).hexdigest() + ".jpg"
            if not (root / name).exists():
                publish(root / name, image)
            part["image_url"] = {"file": name}
    request = dict(id=uuid.uuid4().hex, messages=body["messages"], tools=body["tools"])
    publish(root / f"{number:03}.request.json", json.dumps(request, ensure_ascii=False).encode())
    return request


def completion(request, answer):
    # Validate the envelope, not the model's choice. The ordinary managed
    # dispatcher checks every tool, argument, identity and motion as usual.
    if (not isinstance(answer, dict) or answer.get("id") != request["id"]
            or not isinstance(answer.get("name"), str) or not isinstance(answer.get("arguments"), dict)):
        raise ValueError("Expected one named call bound to the pending request")
    fn = dict(name=answer["name"], arguments=json.dumps(answer["arguments"], allow_nan=False))
    call = dict(id="call_" + request["id"], type="function", function=fn)
    msg = dict(role="assistant", content="", tool_calls=[call])
    return {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.respond(200 if self.path == "/health" else 404, {})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.respond(404, {})
        root = self.server.root
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16_000_000:
                raise ValueError("Invalid request size")
            number = self.server.turn + 1
            request = export_request(root, number, self.rfile.read(size))
            self.server.turn = number
            reply = root / f"{number:03}.answer.json"
            deadline = time.monotonic() + 840
            while not reply.is_file():
                if time.monotonic() >= deadline:
                    return self.respond(400, {"error": "Local decision timed out"})
                time.sleep(.1)
            result = completion(request, json.loads(reply.read_text()))
        except (ValueError, OSError, TypeError, KeyError) as error:
            return self.respond(400, {"error": str(error)})
        self.respond(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", type=int, help="Start a new one-episode exchange")
    mode.add_argument("--reply", type=int, help="Reply to one request, with --call JSON")
    parser.add_argument("--call", help='JSON containing name and arguments')
    args = parser.parse_args()
    if args.port is not None:
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            args.directory.mkdir(mode=0o700)
            server.root = args.directory
            server.turn = 0
            server.serve_forever()
    else:
        if not args.call or args.reply <= 0:
            parser.error("Supply --reply N --call JSON")
        request = json.loads((args.directory / f"{args.reply:03}.request.json").read_text())
        answer = json.loads(args.call)
        if not isinstance(answer, dict) or set(answer) != {"name", "arguments"}:
            parser.error("Expected name and arguments")
        answer["id"] = request["id"]
        completion(request, answer)
        publish(args.directory / f"{args.reply:03}.answer.json", json.dumps(answer).encode())


if __name__ == "__main__":
    main()
