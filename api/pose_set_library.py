"""HTTP adapter for the project-owned pose set library."""

import asyncio
import json

from aiohttp import web

from ..nodes import pose_sets
from ..utils import validate_privileged_request


def register_routes(routes):
    async def respond(operation):
        try:
            return await asyncio.to_thread(operation)
        except FileNotFoundError as error:
            return web.json_response({"error": str(error)}, status=404)
        except (ValueError, TypeError, KeyError) as error:
            return web.json_response({"error": str(error)}, status=400)
        except Exception as error:
            return web.json_response({"error": str(error)}, status=500)

    @routes.get("/vnccs/pose-sets")
    async def catalog(request):
        return await respond(lambda: web.json_response(pose_sets.catalog()))

    @routes.get("/vnccs/pose-sets/preview-sources")
    async def sources(request):
        return await respond(lambda: web.json_response(pose_sets.preview_sources()))

    @routes.get("/vnccs/pose-sets/export")
    async def export(request):
        return await respond(lambda: web.json_response({"version": 1, "sets": pose_sets.local_sets()},
            headers={"Content-Disposition": 'attachment; filename="pose_sets.json"'}))

    @routes.get("/vnccs/pose-sets/{source}/{id}/preview/{index}")
    async def preview(request):
        def read():
            raw = pose_sets.get_preview(request.match_info["source"], request.match_info["id"], request.match_info["index"])
            return web.Response(body=raw, content_type="image/webp")
        return await respond(read)

    @routes.get("/vnccs/pose-sets/{source}/{id}")
    async def get(request):
        return await respond(lambda: web.json_response(pose_sets.get_set(request.match_info["source"], request.match_info["id"])))

    @routes.post("/vnccs/pose-sets/{action}")
    async def mutate(request):
        try:
            validate_privileged_request(request)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=403)
        try:
            # A set may include 600 encoded thumbnails. Control messages carry only IDs and flags.
            limit = 128 * 1024 * 1024 if request.match_info["action"] == "save" else 4096
            raw = bytearray()
            async for chunk in request.content.iter_chunked(65536):
                if len(raw) + len(chunk) > limit:
                    return web.json_response({"error": "Pose library request is too large"}, status=413)
                raw.extend(chunk)
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Request must be an object")
        except (ValueError, TypeError) as error:
            return web.json_response({"error": str(error)}, status=400)
        def apply():
            action = request.match_info["action"]
            if action == "save":
                pose_sets.save_set(data)
            elif action == "delete":
                pose_sets.delete_set(data.get("id"), data.get("source", "local"))
            elif action == "repository":
                pose_sets.repository_action(data)
            else:
                raise ValueError("Unknown pose library action")
            try:
                result = pose_sets.catalog()
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
                result = {"errors": [{"path": "PoseSetLibrary",
                    "message": f"Changes saved, but the library could not be refreshed: {error}"}]}
            return web.json_response({"ok": True, **result})
        return await respond(apply)
