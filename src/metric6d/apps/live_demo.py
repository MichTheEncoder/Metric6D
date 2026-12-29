"""Metric6D 3D Object Asset Manager: FastAPI web server, REST API, and batch cache CLI.

Examples:
  # 1. Index all built-in assets (Curated + RoboDojo + RoboTwin)
  python tools/live_demo.py index

  # 2. Launch the web UI and REST API
  python tools/live_demo.py serve --host 127.0.0.1 --port 8000

  # 3. Pre-render thumbnails (and optionally normalized GLBs) in parallel
  python tools/live_demo.py build-thumbs --source robotwin --workers 8 --device cpu
  python tools/live_demo.py build-thumbs --source robodojo --workers 8 --device cpu --limit 100
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from metric6d.demo.assets import AssetLibrary
from metric6d.demo.live_engine import LiveTrackingEngine
from metric6d.utils import get_paths

DEFAULT_UI_DIR = get_paths()["repo_root"] / "tools" / "live_demo_ui"


class AssetPatchBody(BaseModel):
    name: str | None = None
    name_zh: str | None = None
    category: str | None = None
    subcategory: str | None = None
    featured: bool | None = None
    capacity_spec: str | None = None
    mass_kg: float | str | None = None
    colors: list[str] | str | None = None
    pattern_notes: str | None = None
    materials: list[str] | str | None = None
    shapes: list[str] | str | None = None
    description: str | None = None
    tags: list[str] | str | None = None
    prompts: list[str] | str | None = None
    symmetry_axis: list[float] | str | None = None
    target_max_extent_mm: float | str | None = None


class AssetCloneBody(BaseModel):
    name: str
    name_zh: str = ""
    target_max_extent_mm: float | None = None
    capacity_spec: str | None = None
    pattern_notes: str | None = None


class BuildBankBody(BaseModel):
    backbone: str = "dinov3-vitl16-pretrain-lvd1689m"
    num_templates: int = 600
    device: str = "cuda"
    force: bool = False


def _discover_demo_videos(repo_root: Path) -> list[dict[str, Any]]:
    """List local raw sample MP4 clips (if present) for camera-free testing in the UI."""
    candidates = [
        ("oriental_leaf_spin.mp4", repo_root / "data" / "20261221-142018.mp4", "东方树叶 500ml 实拍视频", "curated__oriental_leaf_500ml", 41.0),
        ("oriental_leaf_fast.mp4", repo_root / "data" / "20261221-144208.mp4", "东方树叶 500ml 高速翻转", "curated__oriental_leaf_500ml", 65.0),
        ("desk_scene_raw.mp4", repo_root / "data" / "20261221-144811.mp4", "桌面多物体实拍视频", "curated__oriental_leaf_500ml", 41.0),
        ("six_bottles_raw.mp4", repo_root / "data" / "20261221-161704.mp4", "6 瓶东方树叶堆叠实拍", "curated__oriental_leaf_500ml", 65.0),
        ("cola_recon_raw.mp4", repo_root / "data" / "recon" / "cola.mp4", "可口可乐 330ml 细罐实拍", "curated__cola_330ml_recon", 55.0),
    ]
    out: list[dict[str, Any]] = []
    for key, path, label, suggested_asset, suggested_fov in candidates:
        if path.is_file():
            out.append(
                {
                    "id": key,
                    "label": label,
                    "suggested_asset_id": suggested_asset,
                    "suggested_fov_deg": suggested_fov,
                    "url": f"/api/demo-videos/{key}",
                    "_path": str(path),
                }
            )
    return out


def create_app(
    library: AssetLibrary,
    ui_dir: Path | None = None,
    live_engine: LiveTrackingEngine | None = None,
) -> FastAPI:
    app = FastAPI(title="Metric6D 3D Asset Manager & Live Tracker", version="0.2.0")
    ui_root = Path(ui_dir) if ui_dir is not None else DEFAULT_UI_DIR
    engine = live_engine if live_engine is not None else LiveTrackingEngine(library)
    demo_videos = _discover_demo_videos(library.repo_root)
    demo_video_map = {v["id"]: Path(v["_path"]) for v in demo_videos}

    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        return library.stats()

    @app.get("/api/assets")
    def api_list_assets(
        q: str = Query(default=""),
        source: str = Query(default="all"),
        category: str = Query(default=""),
        featured_only: bool = Query(default=False),
        ready_only: bool = Query(default=False),
        min_size_mm: float | None = Query(default=None),
        max_size_mm: float | None = Query(default=None),
        sort: str = Query(default="featured"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=48, ge=1, le=200),
    ) -> dict[str, Any]:
        return library.search(
            q=q,
            source=source,
            category=category,
            featured_only=featured_only,
            ready_only=ready_only,
            min_size_mm=min_size_mm,
            max_size_mm=max_size_mm,
            sort=sort,
            page=page,
            page_size=page_size,
        )

    @app.post("/api/assets/reindex")
    def api_reindex() -> dict[str, Any]:
        t0 = time.perf_counter()
        count = library.reindex()
        return {"count": count, "elapsed_s": round(time.perf_counter() - t0, 2), "stats": library.stats()}

    @app.post("/api/assets/sync-remote")
    def api_sync_remote(
        repo: str | None = Query(default=None),
        provider: str = Query(default="auto"),
        revision: str = Query(default="main"),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = library.sync_remote_index(repo=repo, provider=provider, revision=revision)
            return {**res, "elapsed_s": round(time.perf_counter() - t0, 2)}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Remote sync failed: {e}")

    @app.post("/api/assets/upload")
    async def api_upload_asset(
        file: UploadFile = File(...),
        name: str = Form(default=""),
        name_zh: str = Form(default=""),
        category: str = Form(default="custom"),
        unit_mode: str = Form(default="auto"),
        target_max_extent_mm: str = Form(default=""),
        capacity_spec: str = Form(default=""),
        pattern_notes: str = Form(default=""),
        colors: str = Form(default=""),
        materials: str = Form(default=""),
        shapes: str = Form(default=""),
        prompts: str = Form(default=""),
        symmetry_axis: str = Form(default=""),
        description: str = Form(default=""),
    ) -> dict[str, Any]:
        raw = await file.read()
        target_mm = float(target_max_extent_mm) if target_max_extent_mm.strip() else None
        sym: list[float] | None = None
        if symmetry_axis.strip() and symmetry_axis.strip().lower() != "none":
            parts = [float(x) for x in symmetry_axis.replace(";", ",").split(",") if x.strip()]
            if len(parts) == 3:
                sym = parts
        try:
            rec = await asyncio.to_thread(
                library.upload_asset,
                file.filename or "upload.glb",
                raw,
                name=name,
                name_zh=name_zh,
                category=category,
                unit_mode=unit_mode,
                target_max_extent_mm=target_mm,
                capacity_spec=capacity_spec,
                pattern_notes=pattern_notes,
                colors=colors,
                materials=materials,
                shapes=shapes,
                prompts=prompts,
                symmetry_axis=sym,
                description=description,
            )
            return {"asset": rec.to_public_dict()}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to import asset: {e}")

    @app.get("/api/assets/{asset_id}")
    def api_get_asset(asset_id: str) -> dict[str, Any]:
        rec = library.get(asset_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return {"asset": rec.to_public_dict()}

    @app.post("/api/assets/{asset_id}/prepare")
    def api_prepare_asset(asset_id: str, force: bool = Query(default=False)) -> dict[str, Any]:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        try:
            library.ensure_normalized_glb(asset_id, force=force)
            library.ensure_thumbnail(asset_id, force=force, device="cpu")
            rec = library.get(asset_id)
            assert rec is not None
            return {"asset": rec.to_public_dict()}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/assets/{asset_id}/build-bank")
    def api_build_bank(asset_id: str, body: BuildBankBody | None = None) -> dict[str, Any]:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        cfg = body or BuildBankBody()
        try:
            t0 = time.perf_counter()
            library.build_template_bank(
                asset_id,
                backbone=cfg.backbone,
                num_templates=cfg.num_templates,
                device=cfg.device,
                force=cfg.force,
            )
            rec = library.get(asset_id)
            assert rec is not None
            return {"asset": rec.to_public_dict(), "elapsed_s": round(time.perf_counter() - t0, 2)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/assets/{asset_id}/mesh")
    def api_get_mesh(asset_id: str) -> FileResponse:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        try:
            glb_path = library.ensure_normalized_glb(asset_id)
            # Also lazily generate a thumbnail if none exists so cards get populated automatically
            if library.get_existing_thumbnail(asset_id) is None:
                try:
                    library.ensure_thumbnail(asset_id, device="cpu")
                except Exception:
                    pass
            return FileResponse(
                path=str(glb_path),
                media_type="model/gltf-binary",
                filename=f"{asset_id}.glb",
                headers={"Cache-Control": "no-cache"},
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/assets/{asset_id}/thumb")
    def api_get_thumb(asset_id: str, generate: int = Query(default=0)) -> FileResponse:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        tp = library.get_existing_thumbnail(asset_id)
        if tp is None:
            if not generate:
                raise HTTPException(status_code=404, detail="Thumbnail not yet rendered")
            try:
                tp = library.ensure_thumbnail(asset_id, device="cpu")
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        media = "image/jpeg" if tp.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return FileResponse(path=str(tp), media_type=media, headers={"Cache-Control": "public, max-age=3600"})

    @app.patch("/api/assets/{asset_id}")
    def api_patch_asset(asset_id: str, body: AssetPatchBody) -> dict[str, Any]:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        patch = {k: v for k, v in body.model_dump(exclude_unset=True).items()}
        try:
            rec = library.update_asset(asset_id, patch)
            return {"asset": rec.to_public_dict()}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/assets/{asset_id}/clone")
    def api_clone_asset(asset_id: str, body: AssetCloneBody) -> dict[str, Any]:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        try:
            rec = library.clone_asset(
                asset_id,
                name=body.name,
                name_zh=body.name_zh,
                target_max_extent_mm=body.target_max_extent_mm,
                capacity_spec=body.capacity_spec,
                pattern_notes=body.pattern_notes,
            )
            return {"asset": rec.to_public_dict()}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/api/assets/{asset_id}")
    def api_delete_asset(asset_id: str) -> dict[str, Any]:
        if library.get(asset_id) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        try:
            library.delete_asset(asset_id)
            return {"deleted": asset_id}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/live/status")
    def api_live_status() -> dict[str, Any]:
        return engine.status_dict()

    @app.get("/api/demo-videos")
    def api_demo_videos() -> dict[str, Any]:
        return {
            "videos": [{k: v for k, v in item.items() if not k.startswith("_")} for item in demo_videos]
        }

    @app.get("/api/demo-videos/{video_id}")
    def api_get_demo_video(video_id: str) -> FileResponse:
        p = demo_video_map.get(video_id)
        if p is None or not p.is_file():
            raise HTTPException(status_code=404, detail="Demo video not found")
        return FileResponse(str(p), media_type="video/mp4")

    @app.websocket("/ws/track")
    async def ws_track(websocket: WebSocket) -> None:
        """Drop-oldest bidirectional live tracking WebSocket.

        Client -> Server:
          - Binary: [4-byte uint32 big-endian frame_seq] + [JPEG bytes]
          - Text JSON: {cmd: 'select_asset' | 'set_config' | 'click' | 'reset' | 'lock_guide'}
        Server -> Client:
          - Text JSON: {type: 'status' | 'pose' | 'click_result' | 'error', ...}
        """
        await websocket.accept()
        send_lock = asyncio.Lock()

        async def send_json_safe(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        try:
            await send_json_safe({"type": "status", **await asyncio.to_thread(engine.status_dict)})
        except WebSocketDisconnect:  # the client left while the engine was busy
            return

        latest_slot: dict[str, Any] = {"seq": 0, "jpeg": None, "dropped": 0}
        frame_event = asyncio.Event()
        stop_event = asyncio.Event()

        def _decode_and_process(jpeg_bytes: bytes, seq: int) -> dict[str, Any] | None:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return engine.process_frame(rgb, seq=seq)

        async def worker() -> None:
            import torch

            last_log_ts = 0.0
            prev_state = ""
            while not stop_event.is_set():
                await frame_event.wait()
                if stop_event.is_set():
                    break
                frame_event.clear()
                jpeg_bytes = latest_slot["jpeg"]
                seq = int(latest_slot["seq"])
                dropped = int(latest_slot["dropped"])
                latest_slot["jpeg"] = None
                latest_slot["dropped"] = 0
                if not jpeg_bytes:
                    continue
                try:
                    result = await asyncio.to_thread(_decode_and_process, jpeg_bytes, seq)
                    if result is None:
                        continue
                    result["server_dropped"] = dropped
                    now_ts = time.perf_counter()
                    st_name = str(result.get("state", ""))
                    inf_ms = float(result.get("infer_ms", 0.0))
                    fb = bool(result.get("fallback_used", False))
                    if st_name != prev_state or inf_ms >= 90.0 or fb or (now_ts - last_log_ts) >= 2.0:
                        prev_state = st_name
                        last_log_ts = now_ts
                        tracks_r = result.get("tracks") or []
                        tinfo = (
                            f"score={tracks_r[0]['score']:.2f} logit={tracks_r[0]['logit']:+.2f} lost={tracks_r[0]['lost_frames']}"
                            if tracks_r
                            else "tracks=0"
                        )
                        vram_s = (
                            f"{torch.cuda.memory_allocated() / 1024**3:.2f}GB"
                            if torch.cuda.is_available()
                            else "cpu"
                        )
                        print(
                            f"[LIVE] state={st_name:9s} mode={result.get('mode')} seq={seq:4d} "
                            f"fps={result.get('fps', 0.0):4.1f} infer={inf_ms:6.1f}ms fb={int(fb)} "
                            f"drop={dropped} {tinfo} vram={vram_s}",
                            flush=True,
                        )
                    await send_json_safe(result)
                except WebSocketDisconnect:
                    break
                except Exception as e:
                    import traceback

                    print(f"[LIVE ERROR] worker: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    try:
                        await send_json_safe({"type": "error", "message": f"{type(e).__name__}: {e}"})
                    except Exception:
                        break

        worker_task = asyncio.create_task(worker())
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if len(raw) > 4:
                        seq = struct.unpack(">I", raw[:4])[0]
                        if latest_slot["jpeg"] is not None:
                            latest_slot["dropped"] = int(latest_slot["dropped"]) + 1
                        latest_slot["seq"] = seq
                        latest_slot["jpeg"] = raw[4:]
                        frame_event.set()
                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except Exception:
                        continue
                    cmd = str(data.get("cmd", "")).lower()
                    try:
                        if cmd == "select_asset":
                            asset_id = str(data.get("asset_id", "")).strip()
                            if not asset_id:
                                await send_json_safe({"type": "error", "message": "Missing asset_id"})
                                continue
                            # Apply optional config overrides before loading bank
                            await asyncio.to_thread(engine.update_config, data)
                            await send_json_safe(
                                {"type": "busy", "message": "正在加载 Metric6D 模型与 3D 资产模板库..."}
                            )
                            st = await asyncio.to_thread(engine.select_asset, asset_id)
                            await send_json_safe({"type": "status", **st})
                        elif cmd == "set_config":
                            st = await asyncio.to_thread(engine.update_config, data)
                            await send_json_safe({"type": "status", **st})
                        elif cmd == "reset":
                            st = await asyncio.to_thread(engine.reset_tracks)
                            await send_json_safe({"type": "status", **st})
                        elif cmd == "click":
                            x_n = float(data.get("x_norm", 0.5))
                            y_n = float(data.get("y_norm", 0.5))
                            replace = bool(data.get("replace", True))
                            await send_json_safe({"type": "busy", "message": "SAM 3 分割与 6DoF 锁姿中..."})
                            res = await asyncio.to_thread(engine.handle_click, x_n, y_n, replace=replace)
                            await send_json_safe({"type": "click_result", **res})
                            await send_json_safe({"type": "status", **await asyncio.to_thread(engine.status_dict)})
                        elif cmd == "lock_guide":
                            await send_json_safe({"type": "busy", "message": "引导框 6DoF 锁姿中..."})
                            res = await asyncio.to_thread(engine.lock_guide_now)
                            await send_json_safe({"type": "click_result", **res})
                            await send_json_safe({"type": "status", **await asyncio.to_thread(engine.status_dict)})
                    except WebSocketDisconnect:
                        break
                    except Exception as e:
                        import traceback

                        print(f"[LIVE ERROR] cmd={cmd}: {type(e).__name__}: {e}", flush=True)
                        traceback.print_exc()
                        try:
                            await send_json_safe({"type": "error", "message": f"{type(e).__name__}: {e}"})
                        except Exception:
                            break
        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            frame_event.set()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    # Serve UI & offline vendor bundles
    if (ui_root / "vendor").is_dir():
        app.mount("/vendor", StaticFiles(directory=str(ui_root / "vendor")), name="vendor")
    if ui_root.is_dir():
        app.mount("/static", StaticFiles(directory=str(ui_root)), name="static")

    @app.get("/")
    def serve_index() -> Any:
        index_html = ui_root / "index.html"
        if index_html.is_file():
            return FileResponse(
                str(index_html),
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-cache"},
            )
        return JSONResponse({"status": "ok", "message": "Metric6D Asset Manager API running"})

    return app


def _worker_build_one(args_tuple: tuple[str, str, str, bool, bool]) -> tuple[str, bool, str]:
    assets_dir, asset_id, device, force, need_glb_only = args_tuple
    lib = AssetLibrary(assets_dir=assets_dir, auto_load=True)
    try:
        lib.ensure_normalized_glb(asset_id, force=force, persist_catalog=False)
        if not need_glb_only:
            lib.ensure_thumbnail(asset_id, force=force, device=device, persist_catalog=False)
        return asset_id, True, ""
    except Exception as e:
        return asset_id, False, f"{type(e).__name__}: {e}"


def cmd_index(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    lib = AssetLibrary(assets_dir=args.assets_dir, auto_load=False)
    n = lib.reindex()
    st = lib.stats()
    print(f"Indexed {n} unique 3D assets in {time.perf_counter() - t0:.2f}s -> {lib.catalog_path}")
    print(f"  By source   : {json.dumps(st['by_source'], ensure_ascii=False)}")
    print(f"  Ready GLB   : {st['ready_glb']} | Ready Thumb: {st['ready_thumb']} | Ready Bank: {st['ready_bank']}")
    print(f"  Blender     : {'available' if st['blender_available'] else 'NOT FOUND'}")
    top_cats = list(st["by_category"].items())[:12]
    print(f"  Top categories: {', '.join(f'{k}({v})' for k, v in top_cats)}")


def cmd_build_thumbs(args: argparse.Namespace) -> None:
    lib = AssetLibrary(assets_dir=args.assets_dir, auto_load=True)
    recs = lib.all_records()
    if args.source != "all":
        recs = [r for r in recs if r.source == args.source]
    if args.featured_only:
        recs = [r for r in recs if r.featured]
    if not args.force:
        recs = [r for r in recs if (not r.has_thumb) or (args.also_glb and not r.has_normalized_glb)]
    if args.limit > 0:
        recs = recs[: args.limit]
    if not recs:
        print("Nothing to build; all selected assets already have cached thumbnails.")
        return

    print(
        f"Building thumbnails for {len(recs)} assets "
        f"(source={args.source}, workers={args.workers}, device={args.device})...",
        flush=True,
    )
    t0 = time.perf_counter()
    ok, fail = 0, 0
    errors: list[tuple[str, str]] = []

    if args.device == "cuda" or args.workers <= 1:
        for i, rec in enumerate(recs, 1):
            try:
                lib.ensure_normalized_glb(rec.id, force=args.force, persist_catalog=False)
                if not args.glb_only:
                    lib.ensure_thumbnail(rec.id, force=args.force, device=args.device, persist_catalog=False)
                ok += 1
            except Exception as e:
                fail += 1
                errors.append((rec.id, f"{type(e).__name__}: {e}"))
            if i % 25 == 0 or i == len(recs):
                dt = time.perf_counter() - t0
                print(f"  [{i}/{len(recs)}] ok={ok} fail={fail} ({i / max(dt, 1e-3):.1f} items/s)", flush=True)
        lib._save_catalog()
    else:
        tasks = [(str(lib.assets_dir), r.id, "cpu", args.force, bool(args.glb_only)) for r in recs]
        # Run worker processes to parallelize CPU rendering & Blender invocations safely
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker_build_one, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                aid, success, err = fut.result()
                if success:
                    ok += 1
                else:
                    fail += 1
                    errors.append((aid, err))
                if i % 25 == 0 or i == len(recs):
                    dt = time.perf_counter() - t0
                    print(f"  [{i}/{len(recs)}] ok={ok} fail={fail} ({i / max(dt, 1e-3):.1f} items/s)", flush=True)
        # Refresh consolidated catalog flags once after parallel run
        lib.reindex()

    print(f"Done in {time.perf_counter() - t0:.1f}s: ok={ok}, fail={fail}")
    if errors:
        print("Sample errors:")
        for aid, err in errors[:10]:
            print(f"  {aid}: {err}")


def cmd_build_banks(args: argparse.Namespace) -> None:
    lib = AssetLibrary(assets_dir=args.assets_dir, auto_load=True)
    recs = lib.all_records()
    if args.source != "all":
        recs = [r for r in recs if r.source == args.source]
    if args.featured_only:
        recs = [r for r in recs if r.featured]
    if not args.force:
        recs = [r for r in recs if not r.has_template_bank]
    if args.limit > 0:
        recs = recs[: args.limit]
    if not recs:
        print("All selected assets already have cached template banks.")
        return
    print(f"Precomputing {args.num_templates}-view template banks for {len(recs)} assets on {args.device}...")
    t0 = time.perf_counter()
    for i, rec in enumerate(recs, 1):
        lib.build_template_bank(
            rec.id,
            backbone=args.backbone,
            num_templates=args.num_templates,
            device=args.device,
            force=args.force,
        )
        print(f"  [{i}/{len(recs)}] {rec.id} ({time.perf_counter() - t0:.1f}s)", flush=True)


def cmd_download_assets(args: argparse.Namespace) -> None:
    lib = AssetLibrary(
        assets_dir=args.assets_dir,
        remote_repo=args.remote_repo,
        remote_provider=args.provider,
        remote_revision=args.revision,
        auto_load=False,
    )
    t0 = time.perf_counter()
    mode = "index + thumbnails + GLBs" if args.with_glbs else "index + thumbnails (~36 MB, GLBs lazy on demand)"
    print(f"Downloading remote 3D assets ({mode})...", flush=True)

    def _on_prog(i: int, total: int, aid: str, ok: bool) -> None:
        if i % 25 == 0 or i == total or not ok:
            dt = time.perf_counter() - t0
            print(f"  [{i}/{total}] {aid} ({'ok' if ok else 'FAIL'}, {i / max(dt, 1e-3):.1f} items/s)", flush=True)

    res = lib.download_remote_assets(
        repo=args.remote_repo,
        provider=args.provider,
        revision=args.revision,
        token=args.token,
        with_glbs=args.with_glbs,
        source=args.source,
        featured_only=args.featured_only,
        limit=args.limit,
        workers=args.workers,
        force=args.force,
        progress_cb=_on_prog,
    )
    st = res["stats"]
    print(
        f"Remote sync complete in {time.perf_counter() - t0:.1f}s: "
        f"{st['total']} assets, {st['ready_thumb']} thumbs ({res.get('thumbs_extracted', 0)} unpacked), "
        f"{st['ready_glb']} local GLBs"
    )
    if args.with_glbs:
        print(f"  GLBs fetched: ok={res['glb_ok']}, fail={res['glb_fail']} / {res['glb_total']}")
    print("Saved remote config to remote.json — future `serve` runs will fetch missing GLBs automatically on demand.")


def cmd_publish_assets(args: argparse.Namespace) -> None:
    lib = AssetLibrary(assets_dir=args.assets_dir, auto_load=True)
    t0 = time.perf_counter()
    if args.export_only:
        out_dir = args.export_dir or (lib.assets_dir / "export_bundle")
        exp = lib.export_remote_bundle(
            out_dir,
            source=args.source,
            hardlink=not args.no_hardlink,
            repo_hint=args.remote_repo or "<owner>/metric6d-3d-assets",
            provider_hint=args.provider,
        )
        print(
            f"Exported portable bundle in {time.perf_counter() - t0:.1f}s -> {exp['export_dir']}\n"
            f"  Assets : {exp['count']} ({json.dumps(exp['by_source'], ensure_ascii=False)})\n"
            f"  GLBs   : {exp['glb_count']} ({exp['total_glb_mb']} MB)\n"
            f"  Thumbs : {exp['thumb_count']} (thumbs.tar.gz = {exp['thumbs_tar_mb']} MB)"
        )
        return

    if not args.remote_repo:
        raise SystemExit("--remote-repo is required unless --export-only is set")
    print(
        f"Exporting and publishing 3D asset bundle (source={args.source}) to "
        f"{args.provider}:{args.remote_repo} (revision={args.revision})...",
        flush=True,
    )
    res = lib.publish_remote_bundle(
        args.remote_repo,
        provider=args.provider,
        revision=args.revision,
        private=args.private,
        source=args.source,
        export_dir=args.export_dir,
        token=args.token,
    )
    exp = res["export"]
    up = res["upload"]
    print(f"Published {exp['count']} assets ({exp['total_glb_mb']} MB GLBs + {exp['thumbs_tar_mb']} MB thumbs) in {time.perf_counter() - t0:.1f}s")
    print(f"  Remote URL : {up['url']}")
    print("  Client run :")
    print(f"    python tools/live_demo.py serve --remote-repo {args.remote_repo} --remote-provider {up['provider']}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    lib = AssetLibrary(
        assets_dir=args.assets_dir,
        remote_repo=args.remote_repo,
        remote_provider=args.remote_provider,
        remote_revision=args.remote_revision,
        auto_load=not args.reindex,
    )
    if args.reindex:
        lib.reindex()
    elif args.remote_repo and lib.stats()["total"] <= 16:
        # First-time startup with --remote-repo: pull ~36 MB catalog + thumbnails automatically
        print(f"Bootstrapping remote asset index from {args.remote_provider}:{args.remote_repo}...", flush=True)
        lib.sync_remote_index(
            repo=args.remote_repo,
            provider=args.remote_provider,
            revision=args.remote_revision,
        )
    engine = LiveTrackingEngine(
        lib,
        device=args.device,
        backbone=args.backbone,
        refiner_ckpt=args.refiner,
        vram_profile=args.vram_profile,
        compile_model=args.compile,
    )
    st = lib.stats()
    print(
        f"Metric6D 3D Asset Manager & Live Tracker ready: {st['total']} assets "
        f"(curated={st['by_source'].get('curated', 0)}, "
        f"robodojo={st['by_source'].get('robodojo', 0)}, "
        f"robotwin={st['by_source'].get('robotwin', 0)}, "
        f"upload={st['by_source'].get('upload', 0)})"
    )
    if st.get("remote"):
        rm = st["remote"]
        print(f"Remote on-demand asset hub: {rm['provider']}:{rm['repo']}@{rm['revision']}")
    print(
        f"Live tracking config: device={engine.device} backbone={engine.backbone} "
        f"vram_profile={engine.vram_profile} ckpt={engine.refiner_ckpt.name}"
    )
    print(f"Open in browser: http://{args.host}:{args.port}/")
    app = create_app(lib, live_engine=engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Metric6D 3D Object Asset Manager")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Working directory for catalog & caches")
    sub = parser.add_subparsers(dest="command")

    p_srv = sub.add_parser("serve", help="Start the Asset Manager & Live Tracking Web UI + API")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reindex", action="store_true", help="Force re-scan of source catalogs on startup")
    p_srv.add_argument("--remote-repo", default=None, help="Remote HF/ModelScope dataset ID or HTTP URL for lazy GLB download")
    p_srv.add_argument("--remote-provider", choices=("auto", "hf", "modelscope", "http"), default="auto")
    p_srv.add_argument("--remote-revision", default="main")
    p_srv.add_argument("--device", default="cuda", help="Inference device for live tracking (cuda or cpu)")
    p_srv.add_argument("--backbone", choices=("vitl", "vitb"), default="vitl", help="Metric6D backbone tier")
    p_srv.add_argument("--weights", "--refiner", dest="refiner", type=Path, default=None, help="Path to Metric6D.pt checkpoint (defaults to weights/Metric6D.pt or METRIC6D_WEIGHTS)")
    p_srv.add_argument(
        "--vram-profile",
        choices=("auto", "full", "low", "ultra_low"),
        default="auto",
        help="VRAM budget profile (auto detects 6GB/8GB vs >=10GB GPU)",
    )
    p_srv.add_argument("--compile", action="store_true", help="Enable torch.compile CUDA Graphs for faster tracking")

    sub.add_parser("index", help="Scan and index Curated + RoboDojo + RoboTwin assets")

    p_th = sub.add_parser("build-thumbs", help="Batch-render missing thumbnails and normalized GLBs")
    p_th.add_argument("--source", choices=("all", "curated", "robodojo", "robotwin", "upload"), default="all")
    p_th.add_argument("--workers", type=int, default=8)
    p_th.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p_th.add_argument("--limit", type=int, default=0)
    p_th.add_argument("--featured-only", action="store_true")
    p_th.add_argument("--also-glb", action="store_true")
    p_th.add_argument("--glb-only", action="store_true")
    p_th.add_argument("--force", action="store_true")

    p_bk = sub.add_parser("build-banks", help="Precompute 600-view DINOv3 template banks")
    p_bk.add_argument("--source", choices=("all", "curated", "robodojo", "robotwin", "upload"), default="curated")
    p_bk.add_argument("--backbone", default="dinov3-vitl16-pretrain-lvd1689m")
    p_bk.add_argument("--num-templates", type=int, default=600)
    p_bk.add_argument("--device", default="cuda")
    p_bk.add_argument("--limit", type=int, default=0)
    p_bk.add_argument("--featured-only", action="store_true")
    p_bk.add_argument("--force", action="store_true")

    p_dl = sub.add_parser("download-assets", help="Pull remote catalog + thumbnails (~36 MB), and optionally GLBs")
    p_dl.add_argument("--remote-repo", default=None, help="HF/ModelScope dataset ID or HTTP base URL (or METRIC6D_ASSET_REPO)")
    p_dl.add_argument("--provider", choices=("auto", "hf", "modelscope", "http"), default="auto")
    p_dl.add_argument("--revision", default="main")
    p_dl.add_argument("--token", default=None, help="Optional auth token (prefer HF_TOKEN / MODELSCOPE_API_TOKEN env)")
    p_dl.add_argument("--with-glbs", action="store_true", help="Also pre-download GLB meshes instead of lazy on-demand fetch")
    p_dl.add_argument("--source", choices=("all", "curated", "robodojo", "robotwin"), default="all")
    p_dl.add_argument("--featured-only", action="store_true")
    p_dl.add_argument("--limit", type=int, default=0)
    p_dl.add_argument("--workers", type=int, default=6)
    p_dl.add_argument("--force", action="store_true")

    p_pub = sub.add_parser("publish-assets", help="Export and publish normalized 3D asset bundle to HF or ModelScope")
    p_pub.add_argument("--remote-repo", default=None, help="Target HF/ModelScope dataset repo ID (e.g. <owner>/metric6d-3d-assets)")
    p_pub.add_argument("--provider", choices=("hf", "modelscope"), default="hf")
    p_pub.add_argument("--revision", default="main")
    p_pub.add_argument("--private", action="store_true", help="Create remote dataset as private")
    p_pub.add_argument("--source", choices=("all", "curated", "robodojo", "robotwin"), default="all")
    p_pub.add_argument("--export-dir", type=Path, default=None, help="Optional staging directory for the exported bundle")
    p_pub.add_argument("--export-only", action="store_true", help="Only build the portable bundle locally without uploading")
    p_pub.add_argument("--no-hardlink", action="store_true", help="Copy files instead of hardlinking when staging")
    p_pub.add_argument("--token", default=None, help="Optional upload token (prefer HF_TOKEN / MODELSCOPE_API_TOKEN env)")

    args = parser.parse_args(argv)
    cmd = args.command or "serve"
    if cmd == "index":
        cmd_index(args)
    elif cmd == "build-thumbs":
        cmd_build_thumbs(args)
    elif cmd == "build-banks":
        cmd_build_banks(args)
    elif cmd == "download-assets":
        cmd_download_assets(args)
    elif cmd == "publish-assets":
        cmd_publish_assets(args)
    else:
        if not hasattr(args, "host"):
            args.host = "127.0.0.1"
            args.port = 8000
            args.reindex = False
            args.remote_repo = None
            args.remote_provider = "auto"
            args.remote_revision = "main"
            args.device = "cuda"
            args.backbone = "vitl"
            args.refiner = None
            args.vram_profile = "auto"
            args.compile = False
        cmd_serve(args)


if __name__ == "__main__":
    main()
