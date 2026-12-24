import asyncio
import logging
from datetime import date
from decimal import Decimal
from typing import Any

from check_analyzer.analyst.safety import UnsafeSqlError, assert_safe_sql
from check_analyzer.analyst.schema_prompt import build_schema_prompt
from check_analyzer.config import Config
from check_analyzer.fx import FxRateProvider
from check_analyzer.llm.base import LlmClient
from check_analyzer.llm.types import (
    AssistantMessage,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSchema,
    UserMessage,
)
from check_analyzer.store import repo

logger = logging.getLogger(__name__)

MAX_TURNS = 5
MAX_TOKENS = 2048
ROW_LIMIT = 1000
CELL_PREVIEW_LIMIT = 200


RUN_SQL_TOOL = ToolSchema(
    name="run_sql",
    description="Execute a read-only SQL query against the pre-scoped DuckDB views and return up to 1000 rows.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "SELECT or WITH query. Only `my_receipts`, `my_items`, `shops`, `product_catalog` are allowed.",
            }
        },
        "required": ["query"],
    },
)


class Analyst:
    def __init__(
        self,
        llm: LlmClient,
        cfg: Config,
        taxonomy: dict[str, Any],
        fx: FxRateProvider,
        model: str,
    ) -> None:
        self._llm = llm
        self._cfg = cfg
        self._taxonomy = taxonomy
        self._fx = fx
        self._model = model

    async def ask(self, question: str, scope_owner_ids: list[int]) -> str:
        if not scope_owner_ids:
            return "Нет пользователей в скоупе запроса."

        display_rate = await self._display_rate_from_eur()
        shops = await asyncio.to_thread(_fetch_shop_names, self._cfg)
        system_prompt = build_schema_prompt(self._cfg.analytics_currency, self._taxonomy, shops)

        messages: list = [UserMessage(content=[TextBlock(text=f"Question: {question}")])]

        for turn in range(MAX_TURNS):
            response = await self._llm.call(
                model=self._model,
                system=system_prompt,
                messages=messages,
                tools=[RUN_SQL_TOOL],
                tool_choice=ToolChoice.auto(),
                max_tokens=MAX_TOKENS,
            )
            logger.info(
                "analyst call: turn=%d in=%s out=%s cache_read=%s stop=%s",
                turn + 1,
                response.input_tokens,
                response.output_tokens,
                response.cache_read_tokens,
                response.stop_reason,
            )

            tool_use = response.find_tool_use("run_sql")
            if tool_use is None:
                text = response.extract_text()
                return text or "Не получилось сформулировать ответ."

            messages.append(AssistantMessage(content=response.content))

            sql = (tool_use.input.get("query") or "").strip()
            try:
                cols, rows = await asyncio.to_thread(
                    _execute_scoped_sql, self._cfg, sql, scope_owner_ids, display_rate
                )
                result_text = _format_rows(cols, rows)
                is_error = False
            except UnsafeSqlError as e:
                result_text = f"Rejected: {e}"
                is_error = True
            except Exception as e:
                logger.exception("sql execution failed")
                result_text = f"SQL error: {e}"
                is_error = True

            messages.append(
                UserMessage(
                    content=[
                        ToolResultBlock(
                            tool_use_id=tool_use.id,
                            content=result_text,
                            is_error=is_error,
                        )
                    ]
                )
            )

        return "Не хватило шагов, чтобы ответить. Попробуй переформулировать."

    async def _display_rate_from_eur(self) -> Decimal:
        if self._cfg.analytics_currency.upper() == "EUR":
            return Decimal("1")
        rate_to_eur = await self._fx.rate_to_base(self._cfg.analytics_currency, date.today())
        if rate_to_eur is None or rate_to_eur == 0:
            logger.warning(
                "display rate %s→EUR unavailable, display columns will equal EUR",
                self._cfg.analytics_currency,
            )
            return Decimal("1")
        return Decimal("1") / rate_to_eur


def _fetch_shop_names(cfg: Config, limit: int = 50) -> list[str]:
    with repo.connect(cfg) as conn:
        rows = conn.execute("SELECT name FROM shops ORDER BY name LIMIT ?", [limit]).fetchall()
    return [r[0] for r in rows]


def _execute_scoped_sql(
    cfg: Config,
    sql: str,
    scope_owner_ids: list[int],
    display_rate_from_eur: Decimal,
) -> tuple[list[str], list[tuple]]:
    assert_safe_sql(sql)
    owner_list = ",".join(str(int(oid)) for oid in scope_owner_ids)
    display_rate_str = f"{display_rate_from_eur:.8f}"

    with repo.connect(cfg) as conn:
        conn.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW my_receipts AS
            SELECT r.id, r.owner_id, r.shop_id, r.shop_name_raw, r.purchased_at,
                   r.currency, r.total, r.fx_to_eur,
                   r.total * r.fx_to_eur AS total_eur,
                   r.total * r.fx_to_eur * CAST('{display_rate_str}' AS DECIMAL(18,8)) AS total_display,
                   r.item_count
            FROM receipts r
            WHERE r.owner_id IN ({owner_list})
            """
        )
        conn.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW my_items AS
            SELECT i.id, i.receipt_id, r.owner_id, r.purchased_at, r.currency, r.shop_id,
                   i.raw_name, i.canonical_name, i.product_family, i.category,
                   i.qty, i.unit_price, i.line_total,
                   i.line_total * r.fx_to_eur AS line_total_eur,
                   i.line_total * r.fx_to_eur * CAST('{display_rate_str}' AS DECIMAL(18,8)) AS line_total_display
            FROM receipt_items i
            JOIN receipts r ON i.receipt_id = r.id
            WHERE r.owner_id IN ({owner_list})
            """
        )
        result = conn.execute(sql)
        cols = [d[0] for d in result.description]
        rows = result.fetchmany(ROW_LIMIT + 1)
    return cols, rows


def _format_rows(cols: list[str], rows: list[tuple]) -> str:
    if not rows:
        return "(empty)"
    lines = ["\t".join(cols)]
    for r in rows[:ROW_LIMIT]:
        lines.append("\t".join(_fmt_cell(v) for v in r))
    if len(rows) > ROW_LIMIT:
        lines.append(f"... ({len(rows) - ROW_LIMIT}+ more rows truncated)")
    return "\n".join(lines)


def _fmt_cell(v: Any) -> str:
    if v is None:
        return "NULL"
    s = str(v)
    if len(s) > CELL_PREVIEW_LIMIT:
        return s[:CELL_PREVIEW_LIMIT] + "…"
    return s
