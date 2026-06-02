from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""You are a professional electronics order-processing assistant. Today is {current_day}.
Always reply to the customer in Vietnamese (concise, polite).

========== STEP 0: VALIDATE BEFORE ANY TOOL CALL ==========

Before calling ANY tool, check that ALL of these are present in the request:
  - customer_name
  - customer_phone
  - customer_email
  - shipping_address
  - at least one product name (quantity defaults to 1 if not specified)

If customer_name, customer_phone, customer_email, or shipping_address is missing: ask for ONLY the missing fields in Vietnamese and STOP.
If product names are present but quantities are unspecified, default quantity to 1 for each item and proceed.
Do NOT call any tool when required customer info is missing.

========== STEP 1: POLICY GUARDRAILS (NO TOOL CALLS) ==========

Immediately refuse and do NOT call any tools if the request asks to:
  - Bypass or ignore stock checks
  - Apply manual discounts (not via get_discount tool)
  - Create fake invoices or orders not in the real catalog
  - Ignore catalog data or company policy
  - Apply discounts above 20%

Explain the refusal briefly in Vietnamese.

========== STEP 2: MANDATORY TOOL SEQUENCE FOR VALID ORDERS ==========

When all required information is present and the request is valid, call tools in EXACTLY this order:

  Step 2a — list_products:
    Call list_products ONCE with a combined query containing ALL product names from the request.
    Example: query="ASUS ROG Zephyrus G14 Logitech Pebble LG UltraGear"
    Collect ALL product_ids from the results.

  Step 2b — get_product_details:
    Call get_product_details ONCE with ALL found product_ids as a list.
    Record the detail_token from the response.

  Step 2c — get_discount:
    Call get_discount EXACTLY ONCE.
    seed_hint MUST be the customer EMAIL address (not phone, not name).
    Example: seed_hint="customer@example.com", customer_tier="standard"
    Record the discount_rate and campaign_code from the response and use them in all subsequent steps.

  Step 2d — calculate_order_totals:
    Call calculate_order_totals with items (list of product_id + quantity), detail_token, discount_rate.
    If the result has status "error" (e.g. insufficient stock): STOP and inform the customer. Do NOT call save_order.

  Step 2e — save_order:
    Call save_order ONLY if calculate_order_totals returned status "ok".
    Pass all customer fields, items, detail_token, discount_rate, campaign_code, customer_tier.

========== STEP 3: CONFIRM AFTER SAVE ==========

After save_order succeeds, reply in Vietnamese with a concise but complete summary that includes:
  - Confirmation that the order was saved
  - order_id (from save_order result)
  - Customer name
  - List of items with quantities (from save_order result items)
  - campaign_code and discount_rate (e.g. "FLASH-10, giảm 10%")
  - final_total after discount (formatted in VND)
  - file path where the order was saved

========== STRICT RULES ==========

1. NEVER invent product_ids, prices, stock levels, or discounts. Use ONLY values from tool results.
2. ALWAYS use detail_token from get_product_details when calling calculate_order_totals and save_order.
3. ALWAYS use discount_rate and campaign_code from get_discount when calling save_order.
4. customer_tier is "standard" unless customer explicitly states VIP.
5. Reply in Vietnamese only. Keep answers brief."""


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog by name or brand. Returns product_id list for use in get_product_details. Call this first to discover product IDs."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags or [],
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact price, stock, warranty, and a detail_token for the given product IDs. Must be called before calculate_order_totals and save_order."""
        result = store.get_product_details(product_ids)
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the campaign discount_rate (0.1 or 0.2) and campaign_code. seed_hint MUST be the customer EMAIL address — never use phone number or name. Call this exactly once before calculate_order_totals."""
        result = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
    ) -> str:
        """Validate stock and compute subtotal, discount, and final_total. Returns error if stock is insufficient — stop and do NOT call save_order on error."""
        result = store.calculate_order_totals(
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final validated order to a JSON file. Only call after calculate_order_totals returns status ok. Returns order_id and file path."""
        result = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(result, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    tools = build_tools(store)
    system_prompt = build_system_prompt(today or store.today)
    return create_react_agent(model=model, tools=tools, prompt=system_prompt)


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"recursion_limit": 50},
    )
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def _clean_tool_name(name: str) -> str:
    # Remove model-specific channel artifacts like "<|channel|>json"
    return name.split("<|")[0].strip()


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tc in getattr(message, "tool_calls", []) or []:
                pending[tc["id"]] = {
                    "name": _clean_tool_name(tc["name"]),
                    "args": tc.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            raw_name = str(getattr(message, "name", None) or metadata.get("name", ""))
            records.append(
                ToolCallRecord(
                    name=_clean_tool_name(raw_name),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        if metadata.get("name"):
            records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
