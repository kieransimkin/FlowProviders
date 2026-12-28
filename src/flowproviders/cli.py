"""JSON CLI for discovery, explicit inference and durable job handles."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .catalog import access_routes, list_providers
from .configuration import configuration_schema
from .errors import DomainError, InvalidInputError
from .universal import JobWaitCancelled, JobWaitTimeout, UniversalProviderClient
from .universal_types import InferenceRequest, InferenceResult, InputFile, MAX_BODY_BYTES, MAX_TRANSFER_BYTES


def _read(path: str) -> Any:
    if path == "-":
        value = sys.stdin.read(MAX_BODY_BYTES + 1)
    else:
        with open(path, encoding="utf-8") as stream:
            value = stream.read(MAX_BODY_BYTES + 1)
    if len(value.encode("utf-8")) > MAX_BODY_BYTES:
        raise InvalidInputError("CLI JSON input exceeds its byte bound.")
    try:
        return json.loads(value, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, RecursionError):
        raise InvalidInputError("CLI input must contain finite JSON.") from None


def request_from_document(document: Any, *, base_directory: Path = Path.cwd()) -> InferenceRequest:
    """CLI file descriptors use explicit paths; network request JSON never does."""
    if not isinstance(document, dict):
        raise InvalidInputError("The request document must be a JSON object.")
    fields = dict(document)
    files: dict[str, InputFile] = {}
    for name, descriptor in fields.pop("files", {}).items():
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("path"), str):
            raise InvalidInputError("CLI file descriptors require path and optional mime_type.")
        path = base_directory / descriptor["path"]
        if path.stat().st_size > MAX_TRANSFER_BYTES:
            raise InvalidInputError("Input file exceeds the transfer limit.")
        with path.open("rb") as stream:
            data = stream.read(MAX_TRANSFER_BYTES + 1)
        files[name] = InputFile(path.name, data, descriptor.get("mime_type", "application/octet-stream"))
    try:
        return InferenceRequest(**fields, files=files)
    except TypeError:
        raise InvalidInputError("Unknown or missing inference request fields.") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flowproviders", description="Universal AI providers; explicit model selection and account credentials required for inference.")
    parser.add_argument("--options", metavar="JSON_FILE", help="Provider options object keyed by provider ID; no API keys")
    parser.add_argument("--progress", action="store_true", help="Emit safe elapsed-time and provider job status to stderr (also enabled on interactive stderr)")
    parser.add_argument("--include-data", action="store_true", help="Include artifact base64 bytes in result JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    providers = commands.add_parser("providers", help="List provider profiles and operations")
    providers.add_argument("--operation")
    providers.add_argument("--access")
    commands.add_parser("offers", help="All researched free/trial/excluded access offers and sources")
    for name in ("plan", "schema", "models", "tools"):
        command = commands.add_parser(name)
        command.add_argument("provider")
    for name in ("submit", "run", "poll", "wait", "cancel"):
        command = commands.add_parser(name)
        command.add_argument("file", help="Request or saved result JSON; - reads stdin")
    download = commands.add_parser("download", help="Save one artifact without forwarding provider credentials")
    download.add_argument("file", help="Saved result JSON")
    download.add_argument("destination")
    download.add_argument("--index", type=int, default=0)
    download.add_argument("--allow-host", action="append", default=[])
    download.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.monotonic()
    def progress(message):
        if args.progress or sys.stderr.isatty():
            print(f"FlowProviders: {message} ({time.monotonic()-started:.1f}s elapsed)",
                  file=sys.stderr, flush=True)
    def update(result):
        progress(f"provider job status: {result.status}")
    try:
        if args.command == "providers":
            output = [s.to_dict() for s in list_providers(args.operation, args.access)]
        elif args.command == "offers":
            output = list(access_routes())
        elif args.command == "schema":
            output = [v.to_dict() for v in configuration_schema(args.provider)]
        else:
            options = _read(args.options) if args.options else {}
            if not isinstance(options, dict):
                raise InvalidInputError("CLI options must be an object keyed by provider ID.")
            # Invoking an explicit inference CLI command is the operator action.
            # Embedded applications instead supply their own policy callback.
            with UniversalProviderClient(authorize=lambda request: None, options=options) as client:
                progress(f"starting {args.command}")
                if args.command == "plan":
                    output = client.access_plan(args.provider).to_dict()
                elif args.command == "models":
                    output = [m.to_dict() for m in client.list_models(args.provider)]
                elif args.command == "tools":
                    output = list(client.list_tools(args.provider))
                elif args.command in {"submit", "run"}:
                    base = Path.cwd() if args.file == "-" else Path(args.file).resolve().parent
                    request = request_from_document(_read(args.file), base_directory=base)
                    progress("submitting explicit inference request")
                    result = client.submit(request) if args.command == "submit" else client.run(request, on_update=update)
                    output = result.to_dict(include_data=args.include_data)
                else:
                    result = InferenceResult.from_dict(_read(args.file))
                    if args.command == "download":
                        if not 0 <= args.index < len(result.artifacts):
                            raise InvalidInputError("Artifact index is outside the saved result.")
                        path = client.download(result.artifacts[args.index], args.destination,
                            allowed_hosts=tuple(args.allow_host), overwrite=args.overwrite)
                        output = {"path": str(path)}
                    else:
                        if args.command == "wait":
                            output = client.wait(result, on_update=update).to_dict(include_data=args.include_data)
                        else:
                            output = getattr(client, args.command)(result).to_dict(include_data=args.include_data)
        if args.command not in {"providers", "offers", "schema"}:
            progress("operation returned")
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (JobWaitCancelled, JobWaitTimeout) as error:
        print(json.dumps({"error": error.to_dict(), "result": error.result.to_dict(include_data=args.include_data)}, ensure_ascii=False, indent=2))
        return 3
    except DomainError as error:
        record = {"error": error.to_dict()}
        if isinstance(getattr(error, "result", None), InferenceResult):
            record["result"] = error.result.to_dict(include_data=args.include_data)
        print(json.dumps(record, ensure_ascii=False), file=sys.stderr)
        return 2
    except OSError:
        print(json.dumps({"error": {"code": "local_file_error", "message": "Cannot read or write the requested local file."}}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
