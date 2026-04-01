from __future__ import annotations

from fastapi.responses import FileResponse

from ai_scientist.api.app import create_app


def test_root_route_serves_ui_file() -> None:
    app = create_app()
    route_map = {route.path: route for route in app.routes if hasattr(route, "endpoint")}
    response = route_map["/"].endpoint()
    assert isinstance(response, FileResponse)
    assert str(response.path).endswith("src/ai_scientist/api/static/index.html")


def test_static_assets_exist() -> None:
    app = create_app()
    route_map = {route.path: route for route in app.routes if hasattr(route, "endpoint")}
    response = route_map["/"].endpoint()
    base = response.path.parent
    assert (base / "app.css").exists()
    assert (base / "app.js").exists()
