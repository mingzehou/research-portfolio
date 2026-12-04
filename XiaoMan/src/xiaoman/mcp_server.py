"""Optional read-only MCP tools for agricultural service workflows."""

from __future__ import annotations

from xiaoman.config import get_settings
from xiaoman.integrations.agriculture import DemoAgricultureBackend, HttpAgricultureBackend


def build_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError("MCP 工具是可选依赖，请安装：pip install -e '.[mcp]'") from exc

    server = FastMCP("longshang-agri-service")
    settings = get_settings()
    backend = (
        HttpAgricultureBackend(
            settings.agriculture_api_base_url,
            settings.agriculture_api_token,
            settings.request_timeout_seconds,
        )
        if settings.agriculture_api_base_url
        else DemoAgricultureBackend()
    )

    @server.tool()
    def get_equipment(equipment_id: str, tenant_id: str = "demo-farm") -> dict:
        """查询租户内机具档案；工具只读取企业服务数据。"""
        return {"item": backend.get_equipment(equipment_id, tenant_id)}

    @server.tool()
    def get_service_history(equipment_id: str, tenant_id: str = "demo-farm") -> dict:
        """读取机具维修和保养记录。"""
        return {"items": backend.get_service_history(equipment_id, tenant_id)}

    @server.tool()
    def get_part_inventory(part_id: str, tenant_id: str = "demo-farm") -> dict:
        """查询配件库存快照和适配机型。"""
        return {"item": backend.get_part(part_id, tenant_id)}

    @server.tool()
    def get_pesticide_registration(registration_id: str, tenant_id: str = "demo-farm") -> dict:
        """按登记证号读取企业核验记录和标签来源。"""
        return {"item": backend.get_pesticide_registration(registration_id, tenant_id)}

    @server.tool()
    def get_trial(trial_id: str, tenant_id: str = "demo-farm") -> dict:
        """读取研发试验方案版本及已保存观察值。"""
        return {"item": backend.get_trial(trial_id, tenant_id)}

    @server.tool()
    def get_sales_order(sales_order_id: str, tenant_id: str = "demo-farm") -> dict:
        """查询农资销售订单行项目和交付状态。"""
        return {"item": backend.get_sales_order(sales_order_id, tenant_id)}

    @server.tool()
    def get_product_batch(batch_id: str, tenant_id: str = "demo-farm") -> dict:
        """按批号读取产品档案、出库数量和关联订单。"""
        return {"item": backend.get_product_batch(batch_id, tenant_id)}

    @server.tool()
    def list_agriculture_catalog(tenant_id: str = "demo-farm") -> dict:
        """列出租户已接入的机具、产品、试验和配件目录。"""
        return backend.list_assets(tenant_id)

    return server


def main() -> None:
    build_server().run()
